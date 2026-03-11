# 📰 FinBERT Enterprise Data Pipeline

A complete **end-to-end data pipeline** that ingests Reuters financial news articles, preprocesses text data, performs AI-driven sentiment analysis using **FinBERT (Deep Learning)**, stores results in MySQL, and generates insightful visualizations.

**Dataset:** Reuters-21578 ApteMod Corpus (10,788 financial news articles, 90 categories)

---

## 🏗️ Architecture

```mermaid
graph TD;
    A[Raw XML/SGML Data] --> B[Data Loader];
    B --> C[Preprocessing Engine];
    C --> D[FinBERT Sentiment Analysis];
    D --> E[(MySQL Database)];
    E --> F[Tableau Interactive Dashboard];
```

## 📁 Project Structure

```
Project-1/
├── reuters/                    # Reuters-21578 dataset
├── src/
│   ├── data_loader.py          # Data ingestion & parsing
│   ├── preprocessing.py        # Text cleaning & tokenization
│   ├── sentiment_analyzer.py   # FinBERT NLP Scoring (MPS GPU)
│   ├── db_manager.py           # MySQL database operations
│   ├── visualizer.py           # Python Chart generation (fallback)
│   └── pipeline.py             # Main orchestrator
├── reuters_sentiment_data.csv  # Flat-file export for BI BI staging
├── reuters_sentiment_dashboard.twb # Enterprise Tableau Dashboard
├── output/                     # Generated PNG visualizations
└── requirements.txt
```

## 🚀 Setup & Run

### Prerequisites
- Python 3.8+
- MySQL Server (running locally)
- Tableau Desktop / Tableau Public

### Installation

```bash
cd Project-1
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Run the Pipeline

```bash
source venv/bin/activate
python src/pipeline.py
```

The pipeline executes 5 primary stages:
1. 📥 **Data Ingestion** — Load 10,788 articles + category mappings
2. 🧹 **Preprocessing** — Clean, tokenize, remove stopwords, lemmatize
3. 🤖 **Sentiment Analysis** — Score with FinBERT (MPS GPU)
4. 💾 **Database Storage** — Persist to MySQL (`reuters_sentiment` database)
5. 📊 **Business Intelligence** — Serve interactive Tableau reporting

## 🛠️ Tech Stack

| Tool           | Purpose                                      |
|----------------|----------------------------------------------|
| **Python**     | Core data engineering & application logic    |
| **FinBERT**    | Deep learning sentiment model (financial NLP)|
| **PyTorch**    | Deep learning framework (MPS GPU support)    |
| **NLTK**       | Text preprocessing, tokenization             |
| **MySQL**      | Relational database storage                  |
| **Pandas**     | Data manipulation & analysis                 |
| **Tableau**    | Interactive Business Intelligence Dashboards |

## 📊 Tableau BI Dashboard

The project includes an interactive 4-chart Tableau dashboard (`reuters_sentiment_dashboard.twb`) directly querying the AI-processed output.

![Tableau Dashboard](output/Tableau_ss/Dashboard.png)

1. **Total Sentiment Distribution:** An aggregate KPI view of Positive vs Negative financial news.
2. **Category Sentiment Breakdown:** Stacked bar chart isolating the most positive corporate topics.
3. **FinBERT Confidence Analyzer:** Histogram showing the statistical certainty of the AI predictions.
4. **Sentiment Proportion Overview:** Interactive donut chart functioning as a dynamic global filter.

## 🎯 Skills Demonstrated

| JD Responsibility | Module |
|-------------------|--------|
| **Data Engineering** | `data_loader.py` — ETL pipeline from raw files |
| **AI & Machine Learning** | `sentiment_analyzer.py` — FinBERT Deep Learning |
| **Reporting & Visualization** | `Tableau` — Interactive stakeholder dashboards |
| **Data Quality & Validation** | `preprocessing.py` — Text cleaning pipeline |
| **Database & Storage** | `db_manager.py` — MySQL schema design, SQL queries |

## ⚡ GPU Acceleration

The pipeline automatically detects and uses **Apple MPS (Metal Performance Shaders)** on M-series Macs, or **CUDA** on NVIDIA GPUs. Falls back to CPU if neither is available.

---

*Built as a portfolio project for Thomson Reuters — Data & Analytics Intern role.*
