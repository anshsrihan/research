import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta

class SourceWeightingdataset(torch.utils.data.Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class SourceWeightModel(nn.Module):
    """
    Learns to reconstruct returns based on source sentiments.
    The input is (Batch, Seq_Len, Num_Sources).
    We learn a weight for each source to aggregate them into a single signal,
    then use a GRU to predict returns.
    """
    def __init__(self, num_sources, hidden_size=16):
        super(SourceWeightModel, self).__init__()
        # Learnable weights for sources: parameters w_i
        # We use a Softmax to ensure they sum to 1 and are positive
        self.source_weights_logits = nn.Parameter(torch.randn(num_sources))
        
        self.gru = nn.GRU(input_size=1, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
        
    def forward(self, x):
        # x shape: (Batch, Seq_Len, Num_Sources)
        
        # 1. Compute normalized weights
        weights = torch.softmax(self.source_weights_logits, dim=0)
        
        # 2. Weighted average of sentiment -> Single signal
        # weighted_sentiment shape: (Batch, Seq_Len, 1)
        # Sum across the last dimension (Num_Sources)
        weighted_sentiment = torch.sum(x * weights, dim=-1, keepdim=True)
        
        # 3. Pass through GRU
        out, _ = self.gru(weighted_sentiment)
        
        # 4. Predict next return (using last hidden state)
        # out shape: (Batch, Seq_Len, Hidden)
        last_out = out[:, -1, :]
        return self.fc(last_out), weights

def align_data(stock_df, news_df, sentiment_scores):
    """
    Aligns daily stock returns with aggregated daily sentiment per source.
    """
    # 1. Calculate Returns
    # Handle MultiIndex if present, usually stock_df has (Ticker, OHLCV)
    # Just take Close price.
    
    aligned_data = {}
    
    tickers = stock_df.columns.get_level_values(0).unique()
    
    # News DF should have: date, ticker, source, score
    news_df['score'] = sentiment_scores
    
    for ticker in tickers:
        # Get Price Data
        prices = stock_df[ticker]['Close']
        returns = prices.pct_change().dropna()
        
        # Aggregate Sentiment: Pivot table (Date x Source)
        ticker_news = news_df[news_df['ticker'] == ticker]
        if ticker_news.empty:
            continue
            
        # Group by date and source, mean sentiment
        daily_sentiment = ticker_news.groupby(['date', 'source'])['score'].mean().unstack(fill_value=0)
        
        # Reindex to match returns dates
        combined = pd.concat([returns, daily_sentiment], axis=1, join='inner')
        combined.rename(columns={'Close': 'Return'}, inplace=True)
        
        aligned_data[ticker] = combined
        
    return aligned_data

def prepare_sequences(data, history_size=5):
    """
    Prepare sequences for LSTM/GRU.
    X: (Batch, History_Size, Num_Sources)
    y: (Batch, 1) -> Return target
    """
    X, y = [], []
    # Columns: Return, Source1, Source2, ...
    # We want X to be Sources, y to be Return
    
    # Assume col 0 is Return
    values = data.values
    source_data = values[:, 1:] # Sources
    target_data = values[:, 0]  # Return
    
    for i in range(len(values) - history_size):
        X.append(source_data[i : i + history_size])
        y.append(target_data[i + history_size])
        
    return np.array(X), np.array(y)

def run_stage1(tickers, stock_loader, news_loader, sentiment_extractor):
    print("Running Stage 1: Source Relevance Estimation...")
    
    # 1. Fetch Data
    # Use ample history
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
    
    stock_data = stock_loader.fetch_history(tickers, start_date, end_date)
    news_data = news_loader.fetch_news(tickers, start_date, end_date)
    
    # 2. Extract Sentiment
    print("Extracting sentiment...")
    scores = sentiment_extractor.extract(news_data['headline'].tolist())
    
    # 3. Align Data
    print("Aligning data...")
    aligned_datasets = align_data(stock_data, news_data, scores)
    
    # 4. Train Model per Ticker (or Global? Prompt implies learning source relevance.
    # Source relevance could be global or per ticker. 
    # Let's do Global for all sources found across tickers for robustness.)
    
    # Combine all data to train a single weight vector for sources?
    # Or strict requirement: "normalized relevance weights per source."
    # If "Bloomberg" is good for AAPL, is it good for MSFT? Likely yes.
    # We will concatenate all snippets.
    
    all_X = []
    all_y = []
    
    # Identify all unique sources across dataset
    all_sources = sorted(news_data['source'].unique())
    source_map = {s: i for i, s in enumerate(all_sources)}
    
    for ticker, df in aligned_datasets.items():
        # Ensure all sources columns exist, fill 0
        for src in all_sources:
            if src not in df.columns:
                df[src] = 0.0
                
        # Reorder columns to match source_map
        # df has Return + Sources
        # Get sources part
        sources_df = df[all_sources]
        returns_s = df['Return']
        
        # Re-merge to ensure order (Return, Src1, Src2...)
        clean_df = pd.concat([returns_s, sources_df], axis=1)
        
        X, y = prepare_sequences(clean_df)
        if len(X) > 0:
            all_X.append(X)
            all_y.append(y)
            
    if not all_X:
        print("Not enough aligned data to train (RSS feeds may provide limited history).")
        print("Falling back to Equal Weights for all sources.")
        # Create equal weights
        num_sources = len(all_sources)
        if num_sources == 0:
            print("No sources found at all. Exiting.")
            return None
            
        weight_dict = {src: 1.0/num_sources for src in all_sources}
        # Save Weights
        weight_df = pd.DataFrame(list(weight_dict.items()), columns=['Source', 'Weight'])
        os.makedirs("results", exist_ok=True)
        weight_df.to_csv("results/source_weights.csv", index=False)
        return weight_dict
        
    X_train = np.concatenate(all_X, axis=0)
    y_train = np.concatenate(all_y, axis=0)
    
    # 5. Training
    dataset = SourceWeightingdataset(X_train, y_train)
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
    
    model = SourceWeightModel(num_sources=len(all_sources))
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()
    
    print("Training Weight Estimation Model...")
    for epoch in range(20): # Train for 20 epochs
        total_loss = 0
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            pred, weights = model(X_batch)
            loss = criterion(pred.squeeze(), y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch+1) % 5 == 0:
            print(f"Epoch {epoch+1}, Loss: {total_loss/len(loader):.6f}")
            
    # 6. Extract Weights
    final_weights = torch.softmax(model.source_weights_logits, dim=0).detach().numpy()
    weight_dict = {src: w for src, w in zip(all_sources, final_weights)}
    
    # Save Weights
    weight_df = pd.DataFrame(list(weight_dict.items()), columns=['Source', 'Weight'])
    os.makedirs("results", exist_ok=True)
    weight_df.to_csv("results/source_weights.csv", index=False)
    
    print("Stage 1 Complete. Weights saved.")
    return weight_dict

if __name__ == "__main__":
    # Test Import
    from data_loader import StockLoader, MockNewsLoader
    from sentiment_extraction import SentimentExtractor
    from datetime import datetime, timedelta
    
    sl = StockLoader()
    nl = MockNewsLoader()
    se = SentimentExtractor()
    
    run_stage1(["AAPL", "MSFT"], sl, nl, se)
