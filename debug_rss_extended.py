import feedparser
import requests
import ssl

# Bypass SSL
if hasattr(ssl, '_create_unverified_context'):
    ssl._create_default_https_context = ssl._create_unverified_context

feeds = {
    "MarketWatch": "http://feeds.marketwatch.com/marketwatch/topstories/",
    "CNBC": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664",
    "Investing.com": "https://investing.com/rss/news.rss",
    "Yahoo Finance": "https://finance.yahoo.com/rss/2.0/headline?s=^GSPC",
    "Yahoo Finance General": "https://finance.yahoo.com/rss/2.0/headline",
    "S&P Global": "https://www.spglobal.com/spdji/en/rss/",
    "Scanz": "https://scanz.com/feed",
    "StockMarket.com": "https://stockmarket.com/feed",
    "Bloomberg": "https://feeds.bloomberg.com/markets/news.rss",
    "Reuters": "https://www.reuters.com/rss/businessNews",
    "Financial Times": "https://www.ft.com/rss/markets"
}

headers = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'application/rss+xml, application/xml, text/xml, */*'
}

print("Debugging RSS Feed Connectivity...")
print("="*60)

for name, url in feeds.items():
    print(f"\nChecking: {name}")
    print(f"URL: {url}")
    
    # 1. Try requests first to check status code
    try:
        resp = requests.get(url, headers=headers, timeout=10)
        print(f"HTTP Status: {resp.status_code}")
        
        if resp.status_code != 200:
            print("  [!] Failed to connect.")
            continue
            
        # 2. Parse content
        d = feedparser.parse(resp.content)
        
        if d.bozo:
            print(f"  [!] Feedparser Bozo Exception: {d.bozo_exception}")
        
        print(f"  Entries: {len(d.entries)}")
        if len(d.entries) > 0:
            print(f"  Example Title: {d.entries[0].title}")
        else:
            print("  [?] Parsed successfully but 0 entries found. (Empty feed or parse error)")
            # Print first 200 chars of content to see if it's HTML instead of XML
            print(f"  Raw Start: {resp.text[:200]}...")
            
    except Exception as e:
        print(f"  [!] Error: {e}")
