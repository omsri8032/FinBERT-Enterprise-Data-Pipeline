"""
Text Preprocessing Module
=========================
Cleans and normalizes raw article text for sentiment analysis.
- Lowercase conversion
- Special character / number removal
- Tokenization (NLTK)
- Stopword removal (using provided stopwords file)
- Lemmatization (WordNet)
"""

import os
import re
import nltk

# Download required NLTK data (only once)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


def load_stopwords(stopwords_path):
    """Load stopwords from the provided stopwords file."""
    stopwords = set()
    with open(stopwords_path, 'r', encoding='utf-8') as f:
        for line in f:
            word = line.strip().lower()
            if word:
                stopwords.add(word)
    return stopwords


def clean_text(text):
    """
    Basic text cleaning:
    - Convert to lowercase
    - Remove special characters, punctuation, and numbers
    - Normalize whitespace
    """
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def preprocess_text(text, stopwords, lemmatizer):
    """
    Full preprocessing pipeline for a single text string.
    
    Parameters
    ----------
    text : str
        Raw article text
    stopwords : set
        Set of stopwords to remove
    lemmatizer : WordNetLemmatizer
        NLTK lemmatizer instance
    
    Returns
    -------
    str
        Cleaned, tokenized, lemmatized text as a single string
    """
    # Step 1: Basic cleaning
    cleaned = clean_text(text)
    
    # Step 2: Tokenization
    tokens = word_tokenize(cleaned)
    
    # Step 3: Remove stopwords and short tokens
    tokens = [t for t in tokens if t not in stopwords and len(t) > 2]
    
    # Step 4: Lemmatization
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    
    return ' '.join(tokens)


def preprocess_articles(articles, stopwords_path):
    """
    Preprocess all articles in the dataset.
    
    Parameters
    ----------
    articles : list of dict
        Articles from data_loader.load_dataset()
    stopwords_path : str
        Path to the stopwords file
    
    Returns
    -------
    list of dict
        Same articles with 'cleaned_text' field added
    """
    stopwords = load_stopwords(stopwords_path)
    lemmatizer = WordNetLemmatizer()
    
    total = len(articles)
    for i, article in enumerate(articles):
        article['cleaned_text'] = preprocess_text(
            article['full_text'], stopwords, lemmatizer
        )
        
        if (i + 1) % 1000 == 0 or (i + 1) == total:
            print(f"  Preprocessed {i + 1}/{total} articles")
    
    return articles


if __name__ == '__main__':
    from data_loader import load_dataset
    
    base = os.path.join(os.path.dirname(__file__), '..', 'reuters', 'reuters')
    stopwords_file = os.path.join(base, 'stopwords')
    
    articles = load_dataset(base)
    articles = preprocess_articles(articles[:5], stopwords_file)
    
    for a in articles[:3]:
        print(f"\n--- {a['title'][:60]} ---")
        print(f"Original ({len(a['full_text'])} chars): {a['full_text'][:100]}...")
        print(f"Cleaned  ({len(a['cleaned_text'])} chars): {a['cleaned_text'][:100]}...")
