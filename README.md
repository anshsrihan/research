# Two-Stage Source-Weighted Sentiment-Aware Stock Market Analysis Framework

> **scientific-framing**
> This system performs probabilistic inference of market behavior under uncertainty and does not attempt price prediction or trading. It is a research tool for analyzing the alignment between information sources and market regimes.

## Overview
This project implements a repeatable research pipeline that:
1.  **Stage 1:** Estimates the historical relevance of news sources by measuring their alignment with stock returns using a lightweight GRU.
2.  **Stage 2:** Uses these weighted sentiment signals combined with price history to estimate the probability of abnormal market events (Volatility Surges).

## Project Structure
- `data/`: Stores raw stock/news data and processed datasets.
- `models/`: Checkpoints for the Source Weighting and Event Probability models.
- `results/`: CSV outputs of weights, probabilities, and evaluation metrics.
- `results/plots/`: Visualizations of model insights.
- `main.py`: Entry point for the entire pipeline.

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the pipeline:
   ```bash
   python main.py --tickers AAPL MSFT --use_mock_news
   ```

## Disclaimer
This software is for educational and research purposes only. It is not financial advice.
