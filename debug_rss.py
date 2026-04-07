import feedparser

feeds = {
    "MarketWatch": "http://feeds.marketwatch.com/marketwatch/topstories/",
    "CNBC": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664",
    "Investing.com": "https://investing.com/rss/news.rss"
}

print("Debugging RSS Feeds...")
for name, url in feeds.items():
    print(f"\n--- {name} ---")
    try:
        d = feedparser.parse(url)
        print(f"Status: {d.get('status', 'Unknown')}")
        print(f"Entries found: {len(d.entries)}")
        if d.entries:
            print("First 5 titles:")
            for e in d.entries[:5]:
                print(f" - {e.title}")
        else:
            if 'bozo_exception' in d:
                print(f"Exception: {d.bozo_exception}")
    except Exception as e:
        print(f"Error: {e}")
