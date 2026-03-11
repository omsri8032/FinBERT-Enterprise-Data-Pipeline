"""
News Sentiment Analysis Pipeline
=================================
Main orchestrator that runs the full ETL + Analysis pipeline:

  1. DATA INGESTION    → Load Reuters-21578 articles + category labels
  2. PREPROCESSING     → Clean, tokenize, lemmatize text
  3. SENTIMENT ANALYSIS → FinBERT (GPU-accelerated deep learning)
  4. DATABASE STORAGE   → Persist results in MySQL
  5. VISUALIZATION      → Generate analytical charts

Usage:
    python src/pipeline.py

Author: Data & Analytics Intern Project
Dataset: Reuters-21578 ApteMod Corpus
"""

import os
import sys
import time

# Add src directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import load_dataset
from preprocessing import preprocess_articles
from sentiment_analyzer import analyze_articles
from db_manager import create_database, insert_articles, get_stats, query_all_as_dataframe
from visualizer import generate_all_charts


def print_banner():
    """Print a nice banner for the pipeline."""
    print("=" * 65)
    print("  📰 NEWS SENTIMENT ANALYSIS PIPELINE")
    print("  Dataset: Reuters-21578 ApteMod Corpus")
    print("  Model: FinBERT (ProsusAI/finbert) | GPU Accelerated")
    print("=" * 65)


def run_pipeline():
    """Execute the full pipeline end-to-end."""
    
    start_time = time.time()
    print_banner()
    
    # ── Paths ──────────────────────────────────────────────────────
    project_dir = os.path.join(os.path.dirname(__file__), '..')
    data_dir = os.path.join(project_dir, 'reuters', 'reuters')
    stopwords_path = os.path.join(data_dir, 'stopwords')
    charts_dir = os.path.join(project_dir, 'output', 'charts')
    
    # ── STAGE 1: Data Ingestion ────────────────────────────────────
    print(f"\n{'─' * 50}")
    print("📥 STAGE 1: DATA INGESTION")
    print(f"{'─' * 50}")
    t1 = time.time()
    
    articles = load_dataset(data_dir)
    print(f"  ✅ Loaded {len(articles)} articles ({time.time() - t1:.2f}s)")
    
    # Show quick stats
    train_count = sum(1 for a in articles if a['split'] == 'training')
    test_count = sum(1 for a in articles if a['split'] == 'test')
    print(f"  Training: {train_count} | Test: {test_count}")
    
    # ── STAGE 2: Text Preprocessing ────────────────────────────────
    print(f"\n{'─' * 50}")
    print("🧹 STAGE 2: TEXT PREPROCESSING")
    print(f"{'─' * 50}")
    t2 = time.time()
    
    articles = preprocess_articles(articles, stopwords_path)
    print(f"  ✅ Preprocessing complete ({time.time() - t2:.2f}s)")
    
    # ── STAGE 3: Sentiment Analysis ────────────────────────────────
    print(f"\n{'─' * 50}")
    print("🤖 STAGE 3: SENTIMENT ANALYSIS (FinBERT)")
    print(f"{'─' * 50}")
    t3 = time.time()
    
    articles = analyze_articles(articles)
    print(f"  ✅ Sentiment analysis complete ({time.time() - t3:.2f}s)")
    
    # Quick sentiment summary
    pos = sum(1 for a in articles if a['sentiment_label'] == 'Positive')
    neg = sum(1 for a in articles if a['sentiment_label'] == 'Negative')
    neu = sum(1 for a in articles if a['sentiment_label'] == 'Neutral')
    print(f"  Positive: {pos} | Negative: {neg} | Neutral: {neu}")
    
    # ── STAGE 4: Database Storage ──────────────────────────────────
    print(f"\n{'─' * 50}")
    print("💾 STAGE 4: DATABASE STORAGE (MySQL)")
    print(f"{'─' * 50}")
    t4 = time.time()
    
    conn = create_database()
    insert_articles(conn, articles)
    get_stats(conn)
    print(f"  ✅ Database storage complete ({time.time() - t4:.2f}s)")
    
    # ── STAGE 5: Visualization ─────────────────────────────────────
    print(f"\n{'─' * 50}")
    print("📊 STAGE 5: VISUALIZATION")
    print(f"{'─' * 50}")
    t5 = time.time()
    
    df = query_all_as_dataframe(conn)
    generate_all_charts(df, charts_dir)
    print(f"  ✅ Visualization complete ({time.time() - t5:.2f}s)")
    
    conn.close()
    
    # ── Summary ────────────────────────────────────────────────────
    total_time = time.time() - start_time
    print(f"\n{'=' * 65}")
    print(f"  🎉 PIPELINE COMPLETE!")
    print(f"  Total time: {total_time:.2f} seconds")
    print(f"  Database: MySQL → reuters_sentiment")
    print(f"  Charts:   {os.path.abspath(charts_dir)}")
    print(f"{'=' * 65}")


if __name__ == '__main__':
    run_pipeline()
