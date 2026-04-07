import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pandas as pd
import numpy as np
from tqdm import tqdm

class SentimentExtractor:
    def __init__(self, model_name="ProsusAI/finbert", device=None):
        self.model_name = model_name
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading FinBERT model ({self.model_name}) on {self.device}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        
    def extract(self, texts, batch_size=32):
        """
        Extracts sentiment scores for a list of headlines.
        Returns a numpy array of sentiment scores [-1, 1].
        
        Logic: 
        FinBERT outputs 3 classes: Positive, Negative, Neutral.
        We can reduce this to a single scalar:
        Score = Probability(Positive) - Probability(Negative)
        Weighted by confidence? Or just straight difference.
        
        Let's stick to a standard interpretation:
        P(pos) * 1 + P(neg) * (-1) + P(neu) * 0
        """
        all_scores = []
        
        # Batch processing
        for i in tqdm(range(0, len(texts), batch_size), desc="Extracting Sentiment"):
            batch_texts = texts[i:i+batch_size]
            
            inputs = self.tokenizer(
                batch_texts, 
                return_tensors="pt", 
                padding=True, 
                truncation=True, 
                max_length=64
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
                # Class mapping for FinBERT: 0: positive, 1: negative, 2: neutral 
                # START CHECK: FinBERT config usually: 0: positive, 1: negative, 2: neutral OR 0: neutral...
                # We need to verify the config. 
                # ProsusAI/finbert config id2label: {0: 'positive', 1: 'negative', 2: 'neutral'}
                # Let's verify this assumption is correct or handle it dynamically.
                
                # Dynamic check from config
                id2label = self.model.config.id2label
                # Create a weight vector [w_0, w_1, w_2] based on labels
                weights = torch.zeros(3).to(self.device)
                
                for idx, label in id2label.items():
                    if label.lower() == 'positive':
                        weights[int(idx)] = 1.0
                    elif label.lower() == 'negative':
                        weights[int(idx)] = -1.0
                    else:
                        weights[int(idx)] = 0.0
                
                # Scalar score = dot product of probs and weights
                scores = torch.sum(probs * weights, dim=1)
                all_scores.extend(scores.cpu().numpy())
                
        return np.array(all_scores)

if __name__ == "__main__":
    # Test
    extractor = SentimentExtractor()
    headlines = [
        "Apple reports record earnings, stock soars",
        "Tesla recalls thousands of vehicles, shares dip",
        "Fed keeps interest rates unchanged in policy meeting"
    ]
    scores = extractor.extract(headlines)
    for h, s in zip(headlines, scores):
        print(f"Headline: {h} | Score: {s:.4f}")
