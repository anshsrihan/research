import argparse
import sys
from data_loader import StockLoader, MockNewsLoader, RSSNewsLoader
from sentiment_extraction import SentimentExtractor
from stage1_source_weighting import run_stage1
from stage2_event_model import run_stage2
from evaluation import run_evaluation

def main():
    parser = argparse.ArgumentParser(description="Two-Stage Source-Weighted Sentiment Analysis Framework")
    parser.add_argument("--tickers", nargs="+", default=["AAPL", "MSFT", "GOOG", "AMZN"], help="List of stock tickers")
    parser.add_argument("--use_mock_news", action="store_true", help="Use mock news data")
    parser.add_argument("--use_rss", action="store_true", help="Use real-time RSS feeds")
    # Add key argument for future extension
    parser.add_argument("--news_api_key", type=str, default=None, help="API Key for News Source (if implementing real fetcher)")
    
    args = parser.parse_args()
    
    print("="*50)
    print(" STARTING RESEARCH PIPELINE ")
    print("="*50)
    print(f"Tickers: {args.tickers}")
    
    # Logic for loader selection
    if args.use_rss:
        print("Mode: Real-Time RSS Feeds")
        nl = RSSNewsLoader()
    elif args.use_mock_news:
        print("Mode: Mock Data")
        nl = MockNewsLoader()
    else:
        # Default fallback
        print("Mode: Mock Data (Default)")
        nl = MockNewsLoader()
    
    # 1. Initialize Components
    sl = StockLoader()
        
    se = SentimentExtractor()
    
    # 2. Run Stage 1
    print("\n--- STAGE 1: Source Relevance Estimation ---")
    weights = run_stage1(args.tickers, sl, nl, se)
    if weights is None:
        print("Stage 1 failed to produce weights. Exiting.")
        return

    # 3. Run Stage 2
    print("\n--- STAGE 2: Event Probability Modeling ---")
    run_stage2(args.tickers, sl, nl, se)
    
    # 4. Evaluation
    print("\n--- EVALUATION & BASELINES ---")
    run_evaluation(args.tickers, sl, nl, se)
    
    print("\n" + "="*50)
    print(" PIPELINE COMPLETED SUCCESSFULLY ")
    print(" Checks results/ directory for outputs.")
    print("="*50)

if __name__ == "__main__":
    main()
