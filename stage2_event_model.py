import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader

# Define Constants
LABEL_NORMAL = 0
LABEL_UP = 1
LABEL_DOWN = 2

class EventModel(nn.Module):
    """
    LSTM Classifier for Market Events.
    Input: [r_{t-1}, r_{t-2}, S*_t]
    Output: Softmax(Normal, Abnormal_Up, Abnormal_Down)
    """
    def __init__(self, input_size=3, hidden_size=32, num_classes=3):
        super(EventModel, self).__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        # x: (Batch, Seq_Len, Features)
        out, _ = self.lstm(x)
        last_out = out[:, -1, :] # Take last step
        logits = self.fc(last_out)
        return logits

def load_source_weights(filepath="results/source_weights.csv"):
    if not os.path.exists(filepath):
        raise FileNotFoundError("Source weights not found. Run Stage 1 first.")
    df = pd.read_csv(filepath)
    return dict(zip(df['Source'], df['Weight']))

def compute_weighted_sentiment(news_df, sentiment_scores, weight_dict):
    """
    S*_t = Sum(w_i * s_{i,t})
    """
    # Assign scores
    news_df = news_df.copy()
    news_df['score'] = sentiment_scores
    
    # Map weights
    news_df['weight'] = news_df['source'].map(weight_dict).fillna(0)
    
    # Calculate weighted contribution per article
    # Wait, the formula is Aggregate per source then weight? 
    # Or weight each article?
    # Stage 1 aggregated per source per day.
    # Logic: S*_t = Sum_i ( w_i * s_{i,t} )
    # So we group by date and source to get s_{i,t}, then multiply w_i, then sum over i.
    
    daily_source_sentiment = news_df.groupby(['date', 'source'])['score'].mean().reset_index()
    daily_source_sentiment['weight'] = daily_source_sentiment['source'].map(weight_dict).fillna(0)
    
    daily_source_sentiment['weighted_score'] = daily_source_sentiment['score'] * daily_source_sentiment['weight']
    
    # Sum over sources for each date -> S*_t
    daily_weighted = daily_source_sentiment.groupby('date')['weighted_score'].sum()
    
    return daily_weighted

def prepare_stage2_data(stock_df, weighted_sentiment, lookback=2):
    """
    Construct features: [r_{t-1}, r_{t-2}, S*_t]
    Label: r_t vs Thresholds
    """
    datasets = []
    
    tickers = stock_df.columns.get_level_values(0).unique()
    
    for ticker in tickers:
        prices = stock_df[ticker]['Close']
        returns = prices.pct_change().dropna()
        
        # Calculate thresholds (Rolling or Static?)
        # Prompt: "Abnormal behavior: |r_t| > mu + 1.5 sigma"
        # We'll use a rolling window for robustness or static stats over history?
        # "Estimate probability... emphasizing probabilistic inference."
        # Use simple global stats for the training set.
        
        mu = returns.mean()
        sigma = returns.std()
        
        thresh_up = mu + 1.5 * sigma
        thresh_down = mu - 1.5 * sigma
        
        # DataFrame for alignment
        df = pd.DataFrame({'return': returns})
        df['sentiment'] = weighted_sentiment
        # Fill missing sentiment with 0 (neutral)
        df['sentiment'] = df['sentiment'].fillna(0)
        
        df = df.dropna()
        
        # Create Labels
        conditions = [
            (df['return'] > thresh_up),
            (df['return'] < thresh_down)
        ]
        choices = [LABEL_UP, LABEL_DOWN]
        df['label'] = np.select(conditions, choices, default=LABEL_NORMAL)
        
        # Create Features: r_{t-1}, r_{t-2}, S*_t
        # Current row is t. We want to predict label at t using:
        # returns at t-1, t-2...? 
        # Wait, if we use S*_t (sentiment at t), are we "predicting" t?
        # "Use weighted sentiment + price features to estimate probabilities of abnormal behavior"
        # Usually sentiment today affects price today or tomorrow?
        # "Align daily sentiment with daily stock returns"
        # Prompt: "Final input vector: [r_{t-1}, r_{t-2}, S*_t]"
        # So we use sentiment of TODAY to predict regime of TODAY? Or tomorrow?
        # "Estimate probability of abnormal market behavior" (at t).
        # We will follow the prompt strictly: inputs for prediction at t are r_{t-1}, r_{t-2}, S*_t.
        
        df['r_lag1'] = df['return'].shift(1)
        df['r_lag2'] = df['return'].shift(2)
        
        # Drop NaNs from shifting
        df = df.dropna()
        
        # Final columns
        # X: r_lag1, r_lag2, sentiment (S*_t)
        # y: label (from return t)
        
        X_t = df[['r_lag1', 'r_lag2', 'sentiment']].values
        y_t = df['label'].values
        
        if len(X_t) > lookback:
            datasets.append((X_t, y_t))
            
    return datasets

def create_sequences(datasets, seq_len=5):
    # LSTM needs sequences.
    # Input X: (Batch, Seq_Len, Features=3)
    # Output Y: (Batch, Class)
    
    all_X, all_y = [], []
    
    for X_data, y_data in datasets:
        for i in range(len(X_data) - seq_len):
            # Sequence of features
            seq = X_data[i : i+seq_len]
            # Target: Label at the END of the sequence? 
            # Ideally we predict the event for the last step in sequence.
            label = y_data[i + seq_len - 1] 
            
            all_X.append(seq)
            all_y.append(label)
            
    return np.array(all_X), np.array(all_y)

def run_stage2(tickers, stock_loader, news_loader, sentiment_extractor):
    print("Running Stage 2: Event Probability Modeling...")
    
    # 0. Load Weights
    try:
        weights = load_source_weights()
    except FileNotFoundError:
        print("Weights file not found. Skipping Stage 2 train.")
        return

    # 1. Fetch Data (Same as Stage 1 or new?)
    # ideally we cache, but for now re-fetch for simplicity
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
    
    stock_data = stock_loader.fetch_history(tickers, start_date, end_date)
    news_data = news_loader.fetch_news(tickers, start_date, end_date)
    scores = sentiment_extractor.extract(news_data['headline'].tolist())
    
    # 2. Compute Weighted Sentiment
    weighted_sentiment = compute_weighted_sentiment(news_data, scores, weights)
    
    # Save weighted sentiment
    weighted_sentiment.to_csv("results/daily_weighted_sentiment.csv")
    
    # 3. Prepare Data
    datasets = prepare_stage2_data(stock_data, weighted_sentiment)
    X, y = create_sequences(datasets)
    
    if len(X) == 0:
        print("Not enough data for Stage 2.")
        return

    # Split Train/Test
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    # Convert to Tensor
    train_data = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
    test_data = TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test))
    
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    
    # 4. Train Model
    model = EventModel()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss() # Multi-class
    
    print("Training Event Model...")
    for epoch in range(15):
        total_loss = 0
        model.train()
        for X_b, y_b in train_loader:
            optimizer.zero_grad()
            logits = model(X_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")
        
    # 5. Evaluate & Save Probabilities for Test Set
    model.eval()
    with torch.no_grad():
        test_logits = model(torch.FloatTensor(X_test))
        probs = torch.softmax(test_logits, dim=1).numpy()
        
    # Save Results
    prob_df = pd.DataFrame(probs, columns=['P_Normal', 'P_Abnormal_Up', 'P_Abnormal_Down'])
    prob_df['True_Label'] = y_test
    prob_df.to_csv("results/event_probabilities.csv", index=False)
    print("Stage 2 Complete. Probabilities saved.")
    
    # Save Model
    torch.save(model.state_dict(), "models/event_model.pt")

if __name__ == "__main__":
    from data_loader import StockLoader, MockNewsLoader
    from sentiment_extraction import SentimentExtractor
    
    sl = StockLoader()
    nl = MockNewsLoader()
    se = SentimentExtractor()
    run_stage2(["AAPL", "MSFT"], sl, nl, se)
