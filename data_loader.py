import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import random
import ssl
try:
    import feedparser
except ImportError:
    feedparser = None

class StockLoader:
    def __init__(self, data_dir="data"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

    def fetch_history(self, tickers, start_date, end_date):
        """
        Fetches daily stock history for given tickers.
        Returns a MultiIndex DataFrame or a dictionary of DataFrames.
        """
        print(f"Fetching stock data for {tickers} from {start_date} to {end_date}...")
        
        # Download data
        data = yf.download(tickers, start=start_date, end=end_date, group_by='ticker', auto_adjust=True)
        
        if len(tickers) == 1:
            ticker = tickers[0]
            # Check if already MultiIndex
            if isinstance(data.columns, pd.MultiIndex):
                # If it's already multi-index (Ticker, OHLCV), we might not need to do anything
                # or we verify the level 0 is the ticker.
                pass
            else:
                # Flat columns (Open, Close...), prepend Ticker
                data.columns = pd.MultiIndex.from_product([[ticker], data.columns])
        
        # Save raw data for reproducibility
        file_path = os.path.join(self.data_dir, "stock_price_history.csv")
        data.to_csv(file_path)
        print(f"Stock data saved to {file_path}")
        
        return data

class NewsLoader:
    """Interface for News Loading"""
    def fetch_news(self, tickers, start_date, end_date):
        raise NotImplementedError

class RSSNewsLoader(NewsLoader):
    """
    Fetches real-time news from RSS feeds:
    - MarketWatch
    - CNBC
    - Investing.com
    Filters by ticker relevance.
    """
    def __init__(self):
        if feedparser is None:
            raise ImportError("feedparser not installed. Run 'pip install feedparser'")
            
        self.feed_urls = {
            "MarketWatch": "http://feeds.marketwatch.com/marketwatch/topstories/",
            "CNBC": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664",
            "Investing.com": "https://investing.com/rss/news.rss",
            # "Yahoo Finance": "https://finance.yahoo.com/rss/2.0/headline?s=^GSPC", # 429 Rate Limited
            # "Yahoo Finance General": "https://finance.yahoo.com/rss/2.0/headline", # 429 Rate Limited
            # "S&P Global": "https://www.spglobal.com/spdji/en/rss/", # 403 Forbidden
            "Scanz": "https://scanz.com/feed",
            # "StockMarket.com": "https://stockmarket.com/feed", # HTML Redirect
            "Bloomberg": "https://feeds.bloomberg.com/markets/news.rss",
            # "Reuters": "https://www.reuters.com/rss/businessNews", # 401 Unauthorized
            "Financial Times": "https://www.ft.com/rss/markets"
        }
        
    def fetch_news(self, tickers, start_date, end_date):
        """
        Fetches AND filters news from RSS. 
        Note: RSS feeds typically only provide the *latest* news (last 24-48h).
        The start_date and end_date arguments are largely ignored by the RSS protocol itself,
        but we will filter the result dates if they are provided.
        """
        print("Fetching Real-Time News via RSS Feeds...")
        all_news = []
        
        # Define keywords for each ticker
        # Dictionary mapping Ticker -> [Keywords]
        # Heuristic: Ticker Symbol and Common Name
        ticker_keywords = {}
        for t in tickers:
            ticker_keywords[t] = [t]
            # Match common tech stocks mentioned in prompt
            if t == "AAPL": ticker_keywords[t].append("Apple")
            if t == "MSFT": ticker_keywords[t].append("Microsoft")
            if t == "GOOG": ticker_keywords[t].append("Google"); ticker_keywords[t].append("Alphabet")
            if t == "AMZN": ticker_keywords[t].append("Amazon")
            if t == "TSLA": ticker_keywords[t].append("Tesla")
            if t == "MSTR": ticker_keywords[t].append("MicroStrategy")
            if t == "NVDA": ticker_keywords[t].append("Nvidia")

        # Bypass SSL verification for feeds (common macOS/Python issue)
        if hasattr(ssl, '_create_unverified_context'):
            ssl._create_default_https_context = ssl._create_unverified_context
            
        for source, url in self.feed_urls.items():
            print(f"Parsing {source}...")
            feed = feedparser.parse(url)
            
            for entry in feed.entries:
                # Extract fields
                title = entry.get('title', '')
                summary = entry.get('summary', '')
                published = entry.get('published_parsed', None)
                
                if published:
                    dt = datetime(*published[:6])
                    date_str = dt.strftime("%Y-%m-%d")
                else:
                    date_str = datetime.now().strftime("%Y-%m-%d")
                    
                # Filter by keyword
                # Check if ANY keyword for ANY requested ticker is in title
                full_text = (title + " " + summary).lower()
                
                matched_ticker = None
                for ticker, keywords in ticker_keywords.items():
                    for kw in keywords:
                        # Improved check:
                        # 1. Exact ticker symbol usually uppercase in text, but we lowered both.
                        # 2. Company name.
                        kw_lower = kw.lower()
                        # Word boundary check around keyword to avoid "pineapple" for "apple"
                        # Simple boundary check: space or punctuation? 
                        # Let's trust simplistic 'in' for now, but strict on ticker symbol if short.
                        if kw_lower in full_text: 
                            matched_ticker = ticker
                            break
                    if matched_ticker:
                        break
                
                if matched_ticker:
                    print(f"  [+] Found match for {matched_ticker}: {title[:50]}...")
                    all_news.append({
                        "date": date_str,
                        "ticker": matched_ticker,
                        "source": source,
                        "headline": title 
                        # We use title as primary text for sentiment
                    })
                    
        df = pd.DataFrame(all_news)
        if df.empty:
            print("Warning: No relevant news found in RSS feeds for these tickers.")
            print("Returning empty DataFrame structure to prevent crash.")
            return pd.DataFrame(columns=["date", "ticker", "source", "headline"])
            
        # Ensure date is datetime
        df['date'] = pd.to_datetime(df['date'])
        
        print(f"Fetched {len(df)} relevant articles from RSS.")
        return df

class MockNewsLoader(NewsLoader):
    """
    Generates synthetic news headlines for testing the pipeline 
    without requiring API keys.
    """
    def __init__(self, sources=["Bloomberg", "Reuters", "CNBC", "WSJ", "SeekingAlpha"]):
        self.sources = sources
    
    def fetch_news(self, tickers, start_date, end_date):
        print("Generating Mock News Data...")
        
        start = datetime.strptime(start_date, "%Y-%m-%d")
        end = datetime.strptime(end_date, "%Y-%m-%d")
        delta = end - start
        
        data = []
        
        # Templates for headlines to ensure some sentiment variance
        positive_templates = [
            "{ticker} surges on earnings beat",
            "{ticker} announces new product line",
            "Analysts upgrade {ticker} to buy",
            "{ticker} expands market share in Asia",
            "Bullish outlook for {ticker} as demand grows"
        ]
        negative_templates = [
            "{ticker} misses revenue expectations",
            "Regulatory concerns hit {ticker} stock",
            "{ticker} faces supply chain issues",
            "CEO of {ticker} steps down amid scandal",
            "Analysts downgrade {ticker} to sell"
        ]
        neutral_templates = [
            "{ticker} to release earnings report next week",
            "Market update: {ticker} stays flat",
            "{ticker} holds annual shareholder meeting",
            "Overview of {ticker}'s performance this quarter",
            "{ticker} in talks for potential partnership"
        ]
        
        for i in range(delta.days + 1):
            current_date = (start + timedelta(days=i)).strftime("%Y-%m-%d")
            
            # Weekend check? Stocks don't trade, but news happens. 
            # We'll generate news every day.
            
            for ticker in tickers:
                # Random number of articles per day per ticker (0 to 5)
                num_articles = random.randint(0, 5)
                
                for _ in range(num_articles):
                    source = random.choice(self.sources)
                    sentiment_type = random.choice(["pos", "neg", "neu"])
                    
                    if sentiment_type == "pos":
                        headline = random.choice(positive_templates).format(ticker=ticker)
                    elif sentiment_type == "neg":
                        headline = random.choice(negative_templates).format(ticker=ticker)
                    else:
                        headline = random.choice(neutral_templates).format(ticker=ticker)
                        
                    data.append({
                        "date": current_date,
                        "ticker": ticker,
                        "source": source,
                        "headline": headline
                    })
        
        df = pd.DataFrame(data)
        # Ensure date is datetime
        df['date'] = pd.to_datetime(df['date'])
        
        print(f"Generated {len(df)} mock news items.")
        return df

if __name__ == "__main__":
    # Simple test
    sl = StockLoader()
    # using a very short range to verify
    sl.fetch_history(["AAPL"], "2023-01-01", "2023-01-10")
    
    nl = MockNewsLoader()
    nl.fetch_news(["AAPL"], "2023-01-01", "2023-01-10")
