"""
Database Manager Module
=======================
Handles MySQL database operations:
- Schema creation
- Batch insertion of processed articles
- Query helpers for analysis and reporting

MySQL Configuration:
    Host: localhost
    User: root
    Password: root
    Database: reuters_sentiment
"""

import mysql.connector
from mysql.connector import Error


import os
from dotenv import load_dotenv

# Load environment variables securely from .env file
load_dotenv()

# ── MySQL Connection Config ────────────────────────────────────────
DB_CONFIG = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'user': os.getenv('DB_USER', 'root'),
    'password': os.getenv('DB_PASSWORD', 'root'),
    'database': os.getenv('DB_NAME', 'reuters_sentiment')
}

DB_SCHEMA_DROP = "DROP TABLE IF EXISTS articles"

DB_SCHEMA_CREATE = """
CREATE TABLE articles (
    id INT PRIMARY KEY,
    title TEXT,
    body LONGTEXT,
    cleaned_text LONGTEXT,
    primary_category VARCHAR(100),
    all_categories VARCHAR(500),
    split VARCHAR(20),
    finbert_positive FLOAT,
    finbert_negative FLOAT,
    finbert_neutral FLOAT,
    sentiment_label VARCHAR(20),
    INDEX idx_category (primary_category),
    INDEX idx_sentiment (sentiment_label),
    INDEX idx_split (split)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
"""


def get_connection():
    """
    Create and return a MySQL connection.

    Returns
    -------
    mysql.connector.connection.MySQLConnection
    """
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        return conn
    except Error as e:
        print(f"  [ERROR] MySQL connection failed: {e}")
        raise


def create_database():
    """
    Create the MySQL database and articles table.

    Returns
    -------
    mysql.connector.connection.MySQLConnection
    """
    # First, create the database if it doesn't exist
    init_conn = mysql.connector.connect(
        host=DB_CONFIG['host'],
        user=DB_CONFIG['user'],
        password=DB_CONFIG['password']
    )
    cursor = init_conn.cursor()
    cursor.execute("CREATE DATABASE IF NOT EXISTS reuters_sentiment")
    cursor.close()
    init_conn.close()

    # Now connect to the database and create the table
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(DB_SCHEMA_DROP)
    conn.commit()
    cursor.execute(DB_SCHEMA_CREATE)
    conn.commit()
    cursor.close()
    print(f"  Database 'reuters_sentiment' ready (MySQL)")
    return conn


def insert_articles(conn, articles, batch_size=500):
    """
    Batch insert processed articles into MySQL.

    Parameters
    ----------
    conn : mysql.connector.connection.MySQLConnection
    articles : list of dict
        Fully processed articles with sentiment scores
    batch_size : int
        Number of records per batch insert
    """
    cursor = conn.cursor()

    # Clear existing data to allow re-runs
    cursor.execute("DELETE FROM articles")
    conn.commit()

    insert_sql = """
    INSERT INTO articles
        (id, title, body, cleaned_text, primary_category, all_categories,
         split, finbert_positive, finbert_negative, finbert_neutral,
         sentiment_label)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """

    total = len(articles)
    for i in range(0, total, batch_size):
        batch = articles[i:i + batch_size]
        rows = []
        for a in batch:
            rows.append((
                a['id'],
                a['title'],
                a['body'],
                a.get('cleaned_text', ''),
                a.get('primary_category', 'unknown'),
                ', '.join(a.get('categories', [])),
                a.get('split', ''),
                a.get('finbert_positive', 0.0),
                a.get('finbert_negative', 0.0),
                a.get('finbert_neutral', 0.0),
                a.get('sentiment_label', 'Unknown')
            ))
        cursor.executemany(insert_sql, rows)
        conn.commit()
        print(f"  Inserted {min(i + batch_size, total)}/{total} records")

    cursor.close()


def query_sentiment_distribution(conn):
    """Get count of articles by sentiment label."""
    cursor = conn.cursor()
    cursor.execute("""
        SELECT sentiment_label, COUNT(*) as count
        FROM articles
        GROUP BY sentiment_label
        ORDER BY count DESC
    """)
    results = cursor.fetchall()
    cursor.close()
    return results


def query_category_sentiment(conn, top_n=10):
    """Get average sentiment scores by top N categories."""
    cursor = conn.cursor()
    cursor.execute(f"""
        SELECT
            primary_category,
            COUNT(*) as article_count,
            ROUND(AVG(finbert_positive), 4) as avg_positive,
            ROUND(AVG(finbert_negative), 4) as avg_negative,
            ROUND(AVG(finbert_neutral), 4) as avg_neutral
        FROM articles
        GROUP BY primary_category
        ORDER BY article_count DESC
        LIMIT {top_n}
    """)
    results = cursor.fetchall()
    cursor.close()
    return results


def query_all_as_dataframe(conn):
    """Load all articles into a pandas DataFrame."""
    import pandas as pd
    return pd.read_sql("SELECT * FROM articles", conn)


def get_stats(conn):
    """Print summary statistics about the database."""
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM articles")
    total = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM articles WHERE split='training'")
    train = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM articles WHERE split='test'")
    test = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(DISTINCT primary_category) FROM articles")
    cats = cursor.fetchone()[0]

    print(f"\n  === Database Statistics ===")
    print(f"  Total articles: {total}")
    print(f"  Training: {train} | Test: {test}")
    print(f"  Unique categories: {cats}")

    print(f"\n  Sentiment Distribution:")
    for label, count in query_sentiment_distribution(conn):
        pct = (count / total) * 100
        print(f"    {label}: {count} ({pct:.1f}%)")

    cursor.close()


if __name__ == '__main__':
    conn = create_database()
    print("Database schema created successfully!")
    conn.close()
