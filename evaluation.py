import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import os
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from torch.utils.data import TensorDataset, DataLoader

# Import Main Model components
from stage2_event_model import EventModel, prepare_stage2_data, create_sequences, compute_weighted_sentiment, LABEL_NORMAL, LABEL_UP, LABEL_DOWN

def train_baseline_model(X_train, y_train, input_size, epochs=10):
    train_data = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    
    model = EventModel(input_size=input_size)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(epochs):
        model.train()
        for X_b, y_b in train_loader:
            optimizer.zero_grad()
            logits = model(X_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
            
    model.eval()
    return model

def evaluate_model(model, X_test, y_test):
    with torch.no_grad():
        logits = model(torch.FloatTensor(X_test))
        preds = torch.argmax(logits, dim=1).numpy()
    
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average='weighted')
    return acc, f1, preds

def run_evaluation(tickers, stock_loader, news_loader, sentiment_extractor):
    print("Running Evaluation & Baselines...")
    
    # Re-fetch data (consistent with other stages)
    # Ideally reuse loaded data
    from datetime import datetime, timedelta
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
    
    stock_data = stock_loader.fetch_history(tickers, start_date, end_date)
    news_data = news_loader.fetch_news(tickers, start_date, end_date)
    scores = sentiment_extractor.extract(news_data['headline'].tolist())
    
    # --- Prepare Main Model Data (Source Weighted) ---
    weights_df = pd.read_csv("results/source_weights.csv")
    source_weights = dict(zip(weights_df['Source'], weights_df['Weight']))
    
    weighted_sentiment_main = compute_weighted_sentiment(news_data, scores, source_weights)
    datasets_main = prepare_stage2_data(stock_data, weighted_sentiment_main)
    X_main, y_main = create_sequences(datasets_main)
    
    # Split
    split = int(0.8 * len(X_main))
    X_train_main, X_test_main = X_main[:split], X_main[split:]
    y_train_main, y_test_main = y_main[:split], y_main[split:]
    
    # Load Pretrained Main Model
    # We assume stage2 run saved it? Or we can retrain here.
    # Stage 2 saves it.
    main_model = EventModel(input_size=3)
    try:
        main_model.load_state_dict(torch.load("models/event_model.pt"))
    except:
        print("Main model not found, retraining for eval...")
        main_model = train_baseline_model(X_train_main, y_train_main, input_size=3)
    
    # Evaluate Main
    acc_main, f1_main, preds_main = evaluate_model(main_model, X_test_main, y_test_main)
    
    # --- Baseline 1: Price Only ---
    # Input: r_t-1, r_t-2. (Drop sentiment)
    # X_main has shape (N, Seq, 3). Indices 0,1 are returns. Index 2 is sentiment.
    X_price = X_main[:, :, :2] 
    
    X_train_price, X_test_price = X_price[:split], X_price[split:]
    
    print("Training Baseline 1: Price Only...")
    model_price = train_baseline_model(X_train_price, y_train_main, input_size=2)
    acc_price, f1_price, preds_price = evaluate_model(model_price, X_test_price, y_test_main)
    
    # --- Baseline 2: Equal Weight Sentiment ---
    # Construct Equal Weights
    sources = news_data['source'].unique()
    equal_weights = {s: 1.0/len(sources) for s in sources}
    
    weighted_sentiment_eq = compute_weighted_sentiment(news_data, scores, equal_weights)
    datasets_eq = prepare_stage2_data(stock_data, weighted_sentiment_eq)
    X_eq, y_eq = create_sequences(datasets_eq)
    # Ensure alignment is same as main... it should be if data deterministic
    # Check length
    if len(X_eq) != len(X_main):
        print("Warning: Equal weight dataset length mismatch. Using separate split.")
        split_eq = int(0.8 * len(X_eq))
        X_train_eq, X_test_eq = X_eq[:split_eq], X_eq[split_eq:]
        y_train_eq, y_test_eq = y_eq[:split_eq], y_eq[split_eq:]
    else:
        X_train_eq, X_test_eq = X_eq[:split], X_eq[split:]
        y_train_eq, y_test_eq = y_eq[:split], y_eq[split:]
        
    print("Training Baseline 2: Equal Weight...")
    model_eq = train_baseline_model(X_train_eq, y_train_eq, input_size=3)
    acc_eq, f1_eq, preds_eq = evaluate_model(model_eq, X_test_eq, y_test_eq)
    
    # --- Reporting ---
    report = f"""
    Evaluation Results:
    -------------------
    1. Main Model (Source-Weighted): Accuracy={acc_main:.4f}, F1={f1_main:.4f}
    2. Baseline (Price-Only):        Accuracy={acc_price:.4f}, F1={f1_price:.4f}
    3. Baseline (Equal-Weight):      Accuracy={acc_eq:.4f},    F1={f1_eq:.4f}
    """
    print(report)
    
    with open("results/evaluation_metrics.txt", "w") as f:
        f.write(report)
        f.write("\n\nConfusion Matrix (Main Model):\n")
        cm = confusion_matrix(y_test_main, preds_main)
        f.write(str(cm))
        
    # --- Plotting ---
    os.makedirs("results/plots", exist_ok=True)
    
    # 1. Source Weights
    plt.figure(figsize=(10, 6))
    weights_series = pd.Series(source_weights).sort_values()
    weights_series.plot(kind='barh')
    plt.title("Source Relevance Weights")
    plt.tight_layout()
    plt.savefig("results/plots/source_weights.png")
    plt.close()
    
    # 2. Sentiment vs Price Divergence
    # Plot normalized price vs normalized weighted sentiment for one ticker
    ticker = tickers[0]
    # Re-get the specific df for plotting
    # We'll use the last 100 days
    subset_slice = -100
    if ticker in stock_data.columns.get_level_values(0): # if multi-index
        price = stock_data[ticker]['Close'].iloc[subset_slice:]
    else: # single index logic if our loader logic was weird, but let's assume standard
        # Actually our fix ensures multiindex or failure
        try:
             price = stock_data[ticker]['Close'].iloc[subset_slice:]
        except:
             # Fallback if structure differs
             price = stock_data['Close'].iloc[subset_slice:]
             
    sent = weighted_sentiment_main.iloc[subset_slice:]
    
    # Align dates
    common_dates = price.index.intersection(sent.index)
    price = price.loc[common_dates]
    sent = sent.loc[common_dates]
    
    # Identify divergence: where sentiment and return signs differ?
    # Or just plot them overlayed. z-score them.
    price_z = (price - price.mean()) / price.std()
    sent_z = (sent - sent.mean()) / sent.std()
    
    plt.figure(figsize=(12, 6))
    plt.plot(price_z.index, price_z, label='Price (Z-Score)', alpha=0.7)
    plt.plot(sent_z.index, sent_z, label='Weighted Sentiment (Z-Score)', alpha=0.7, linestyle='--')
    plt.title(f"Sentiment-Price Divergence ({ticker})")
    plt.legend()
    plt.savefig("results/plots/sentiment_price_divergence.png")
    plt.close()
    
    # 3. Event Probability Timeline (Test Set)
    # Plot predicted probabilities for test set
    plt.figure(figsize=(12, 6))
    probs = torch.softmax(main_model(torch.FloatTensor(X_test_main)), dim=1).detach().numpy()
    # Limit to reasonable display
    display_len = min(100, len(probs))
    plt.stackplot(range(display_len), probs[:display_len].T, labels=['Normal', 'Up', 'Down'], alpha=0.6)
    plt.title("Event Probability Timeline (Test Set)")
    plt.legend(loc='upper left')
    plt.savefig("results/plots/event_probabilities.png")
    plt.close()
    
    print("Evaluation and Plots saved.")

if __name__ == "__main__":
    from data_loader import StockLoader, MockNewsLoader
    from sentiment_extraction import SentimentExtractor
    
    sl = StockLoader()
    nl = MockNewsLoader()
    se = SentimentExtractor()
    run_evaluation(["AAPL"], sl, nl, se)
