# 🏦 AI Bank Statement Analyzer

A full-stack AI-powered bank statement analyzer built with **Streamlit**, **scikit-learn**, and **Plotly**.

---

## 🚀 Features

| Feature | Technology |
|---|---|
| Auto transaction categorization | NLP + TF-IDF + Random Forest |
| Anomaly detection | Isolation Forest (unsupervised ML) |
| Spending forecast | Linear Regression with feature engineering |
| Spending clusters | K-Means clustering |
| Interactive visualizations | Plotly |
| Multi-format support | CSV, XLSX, XLS |
| Sample data | Built-in realistic generator |

---

## 📦 Installation

```bash
# 1. Clone or unzip the project
cd bank_analyzer

# 2. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

The app will open at **http://localhost:8501**

---

## 🌐 Deploy on Streamlit Cloud (Free)

1. Push this folder to a **GitHub repository**
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New App** → select your repo → set `app.py` as the entry point
4. Click **Deploy** — your app will be live in minutes!

---

## 📂 Project Structure

```
bank_analyzer/
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── README.md
├── .streamlit/
│   └── config.toml             # Theme & server settings
└── utils/
    ├── __init__.py
    ├── parser.py               # Bank statement file parser
    ├── analyzer.py             # Financial analysis & insights
    ├── ml_model.py             # ML models (classifier, anomaly, forecast)
    └── sample_generator.py     # Realistic sample data generator
```

---

## 📊 Supported File Formats

Your CSV/Excel bank statement should have columns like:

| Column | Accepted Names |
|---|---|
| Date | date, transaction date, txn date, value date |
| Description | description, narration, particulars, details |
| Amount | amount, debit/credit (separate columns OK) |
| Balance | balance, closing balance |

**Example CSV format:**
```
Date,Description,Amount,Balance
2024-01-01,Salary Credit,65000,85000
2024-01-02,Swiggy Order,-450,84550
2024-01-03,Amazon Purchase,-1200,83350
```

---

## 🤖 ML Models

### 1. Transaction Classifier
- **Algorithm:** TF-IDF Vectorizer + Random Forest
- **Purpose:** Auto-categorize transactions into Food, Shopping, Transport, Bills, etc.
- **Fallback:** Rule-based keyword matching

### 2. Anomaly Detector
- **Algorithm:** Isolation Forest (unsupervised)
- **Purpose:** Flag unusual transactions (large amounts, odd timing)
- **Tunable:** Sensitivity slider in sidebar

### 3. Spending Forecaster
- **Algorithm:** Linear Regression with rolling features
- **Purpose:** Predict daily spending for next N days
- **Output:** Forecast with confidence intervals

### 4. Spending Clusters
- **Algorithm:** K-Means Clustering
- **Purpose:** Group spending patterns by day/amount/time

---

## 🛠️ Deploy on Other Platforms

### Heroku
```bash
# Add Procfile
echo "web: streamlit run app.py --server.port $PORT" > Procfile
heroku create your-app-name
git push heroku main
```

### Railway / Render
- Connect GitHub repo
- Set start command: `streamlit run app.py`
- Set port: `8501`

---

## 📝 License
MIT License - Free to use and modify.
