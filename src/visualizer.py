"""
Visualization Module
====================
Generates 4 analytical charts from the FinBERT sentiment analysis results:
1. Sentiment Distribution (bar chart)
2. Sentiment by Category (stacked bar chart, top 10)
3. FinBERT Confidence Distribution (histogram)
4. Word Cloud (positive vs negative articles)
"""

import os
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving files

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from wordcloud import WordCloud


# Style configuration
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    'figure.figsize': (12, 7),
    'font.size': 12,
    'axes.titlesize': 16,
    'axes.titleweight': 'bold'
})

COLORS = {
    'Positive': '#2ecc71',
    'Negative': '#e74c3c',
    'Neutral': '#3498db'
}


def ensure_output_dir(charts_dir):
    """Create output directory if it doesn't exist."""
    os.makedirs(charts_dir, exist_ok=True)


def plot_sentiment_distribution(df, charts_dir):
    """
    Chart 1: Bar chart showing count of Positive/Negative/Neutral articles.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    counts = df['sentiment_label'].value_counts()
    colors = [COLORS.get(label, '#95a5a6') for label in counts.index]
    
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor='white', linewidth=1.5)
    
    # Add count labels on bars
    for bar, count in zip(bars, counts.values):
        pct = (count / len(df)) * 100
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                f'{count}\n({pct:.1f}%)', ha='center', va='bottom', fontweight='bold')
    
    ax.set_title('Sentiment Distribution of Reuters News Articles (FinBERT)')
    ax.set_xlabel('Sentiment')
    ax.set_ylabel('Number of Articles')
    ax.set_ylim(0, counts.max() * 1.15)
    
    plt.tight_layout()
    path = os.path.join(charts_dir, '1_sentiment_distribution.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_sentiment_by_category(df, charts_dir, top_n=10):
    """
    Chart 2: Grouped bar chart showing sentiment breakdown by top N categories.
    """
    fig, ax = plt.subplots(figsize=(14, 7))
    
    # Get top categories by count
    top_cats = df['primary_category'].value_counts().head(top_n).index.tolist()
    top_df = df[df['primary_category'].isin(top_cats)]
    
    # Calculate sentiment breakdown per category
    pivot = top_df.groupby(['primary_category', 'sentiment_label']).size().unstack(fill_value=0)
    pivot = pivot.reindex(columns=['Positive', 'Neutral', 'Negative'], fill_value=0)
    
    # Sort by total count
    pivot['total'] = pivot.sum(axis=1)
    pivot = pivot.sort_values('total', ascending=True).drop('total', axis=1)
    
    pivot.plot(kind='barh', stacked=True, ax=ax,
               color=[COLORS['Positive'], COLORS['Neutral'], COLORS['Negative']],
               edgecolor='white', linewidth=0.5)
    
    ax.set_title(f'Sentiment Breakdown by Top {top_n} Categories (FinBERT)')
    ax.set_xlabel('Number of Articles')
    ax.set_ylabel('Category')
    ax.legend(title='Sentiment', loc='lower right')
    
    plt.tight_layout()
    path = os.path.join(charts_dir, '2_sentiment_by_category.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_finbert_confidence(df, charts_dir):
    """
    Chart 3: Histogram showing FinBERT confidence distribution.
    Shows the max probability (confidence) of the predicted label.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Calculate confidence as max of the 3 probabilities
    df_conf = df.copy()
    df_conf['confidence'] = df_conf[['finbert_positive', 'finbert_negative', 'finbert_neutral']].max(axis=1)
    
    for label, color in COLORS.items():
        mask = df_conf['sentiment_label'] == label
        ax.hist(df_conf.loc[mask, 'confidence'], bins=30, alpha=0.6,
                color=color, label=label, edgecolor='white', linewidth=0.5)
    
    ax.set_title('FinBERT Prediction Confidence Distribution')
    ax.set_xlabel('Confidence (Max Probability)')
    ax.set_ylabel('Frequency')
    ax.legend(title='Sentiment')
    
    # Add stats
    mean_conf = df_conf['confidence'].mean()
    ax.annotate(f'Mean confidence: {mean_conf:.3f}',
                xy=(0.02, 0.95), xycoords='axes fraction',
                fontsize=11, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.8),
                verticalalignment='top')
    
    plt.tight_layout()
    path = os.path.join(charts_dir, '3_finbert_confidence.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_wordclouds(df, charts_dir):
    """
    Chart 4: Side-by-side word clouds for positive and negative articles.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    
    # Positive articles word cloud
    pos_text = ' '.join(df[df['sentiment_label'] == 'Positive']['cleaned_text'].dropna())
    if pos_text.strip():
        wc_pos = WordCloud(width=800, height=400, background_color='white',
                          colormap='Greens', max_words=100, max_font_size=80).generate(pos_text)
        ax1.imshow(wc_pos, interpolation='bilinear')
    ax1.set_title('Most Frequent Words — Positive Articles', fontsize=14, color='#2ecc71')
    ax1.axis('off')
    
    # Negative articles word cloud
    neg_text = ' '.join(df[df['sentiment_label'] == 'Negative']['cleaned_text'].dropna())
    if neg_text.strip():
        wc_neg = WordCloud(width=800, height=400, background_color='white',
                          colormap='Reds', max_words=100, max_font_size=80).generate(neg_text)
        ax2.imshow(wc_neg, interpolation='bilinear')
    ax2.set_title('Most Frequent Words — Negative Articles', fontsize=14, color='#e74c3c')
    ax2.axis('off')
    
    plt.suptitle('Word Clouds: Positive vs Negative Sentiment', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    path = os.path.join(charts_dir, '4_wordclouds_pos_vs_neg.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def generate_all_charts(df, charts_dir):
    """
    Generate all 4 visualization charts.
    
    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame from db_manager.query_all_as_dataframe()
    charts_dir : str
        Output directory for chart PNGs
    """
    ensure_output_dir(charts_dir)
    
    print("\n  Generating visualizations...")
    plot_sentiment_distribution(df, charts_dir)
    plot_sentiment_by_category(df, charts_dir)
    plot_finbert_confidence(df, charts_dir)
    plot_wordclouds(df, charts_dir)
    
    print(f"\n  ✅ All 4 charts saved to: {charts_dir}")


if __name__ == '__main__':
    from db_manager import get_connection
    
    charts_dir = os.path.join(os.path.dirname(__file__), '..', 'output', 'charts')
    
    conn = get_connection()
    df = pd.read_sql("SELECT * FROM articles", conn)
    conn.close()
    
    if not df.empty:
        generate_all_charts(df, charts_dir)
    else:
        print("No data found in database. Run pipeline.py first.")
