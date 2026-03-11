"""
Sentiment Analysis Module — FinBERT
====================================
Performs sentiment analysis using FinBERT (ProsusAI/finbert),
a transformer-based deep learning model fine-tuned on financial text.

Each article gets:
- FinBERT: positive, negative, neutral probabilities
- Final sentiment label: Positive / Negative / Neutral

GPU Acceleration:
- Apple MPS (Metal Performance Shaders) on M-series Macs
- CUDA on NVIDIA GPUs
- Falls back to CPU if neither available
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# Device selection: MPS (Apple Silicon GPU) > CUDA > CPU
def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

DEVICE = get_device()


def load_finbert():
    """
    Load the FinBERT model and tokenizer.
    Downloads the model on first run (~420MB).
    Uses MPS (Apple M2 GPU) if available.
    
    Returns
    -------
    tuple
        (tokenizer, model)
    """
    model_name = "ProsusAI/finbert"
    print(f"  Loading FinBERT model ({model_name})...")
    print(f"  Using device: {DEVICE}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model = model.to(DEVICE)
    model.eval()
    print(f"  ✅ FinBERT loaded on {DEVICE}")
    return tokenizer, model


def analyze_single(text, tokenizer, model, max_length=512):
    """
    Analyze sentiment of a single text using FinBERT.
    
    Parameters
    ----------
    text : str
        Text to analyze
    tokenizer : AutoTokenizer
    model : AutoModelForSequenceClassification
    max_length : int
        Max token length (FinBERT supports up to 512)
    
    Returns
    -------
    dict
        FinBERT scores and label
    """
    inputs = tokenizer(text, return_tensors="pt", truncation=True,
                       max_length=max_length, padding=True)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
    
    probs = probabilities[0].cpu().tolist()
    
    # FinBERT labels: ['positive', 'negative', 'neutral']
    labels = ['Positive', 'Negative', 'Neutral']
    predicted_label = labels[probs.index(max(probs))]
    
    return {
        'finbert_positive': round(probs[0], 4),
        'finbert_negative': round(probs[1], 4),
        'finbert_neutral': round(probs[2], 4),
        'sentiment_label': predicted_label
    }


def analyze_articles(articles):
    """
    Perform FinBERT sentiment analysis on all articles.
    
    Parameters
    ----------
    articles : list of dict
        Articles with 'full_text' field
    
    Returns
    -------
    list of dict
        Same articles with sentiment fields added
    """
    tokenizer, model = load_finbert()
    total = len(articles)
    
    for i, article in enumerate(articles):
        scores = analyze_single(article['full_text'], tokenizer, model)
        article.update(scores)
        
        if (i + 1) % 500 == 0 or (i + 1) == total:
            print(f"  Analyzed {i + 1}/{total} articles")
    
    return articles


if __name__ == '__main__':
    import os
    from data_loader import load_dataset
    
    base = os.path.join(os.path.dirname(__file__), '..', 'reuters', 'reuters')
    articles = load_dataset(base)
    articles = analyze_articles(articles[:5])
    
    for a in articles:
        print(f"\n--- {a['title'][:60]} ---")
        print(f"  FinBERT: pos={a['finbert_positive']}, neg={a['finbert_negative']}, "
              f"neu={a['finbert_neutral']}")
        print(f"  Label: {a['sentiment_label']}")
