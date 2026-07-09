# 🚨 Temporal Graph-Based Fraud Ring Detection using Network Centrality and Machine Learning

## 📌 Overview

This project presents an advanced Fraud Ring Detection System that combines Graph Analytics, Network Centrality Measures, Community Detection, and Machine Learning to identify suspicious accounts and potential money laundering activities within financial transaction networks.

Traditional fraud detection approaches often analyze transactions individually. In contrast, this project models financial transactions as a graph, enabling the discovery of hidden relationships, coordinated fraud rings, and suspicious account communities.

## 🌐 Live Demo

🚀 Streamlit Application

https://graph-based-fraud-ring-detection.streamlit.app/

---

## 🎯 Objectives

- Detect suspicious financial transactions.
- Identify hidden fraud rings using graph analytics.
- Analyze account influence using network centrality metrics.
- Discover suspicious communities through community detection.
- Predict fraudulent activities using Machine Learning.
- Provide explainable insights using SHAP.

---

## 📂 Dataset

### IBM Transactions for Anti-Money Laundering (AML)

The project uses the IBM AML transaction dataset containing millions of synthetic banking transactions designed for Anti-Money Laundering research.

### Dataset Link

https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml

### Dataset Statistics

| Metric | Value |
|----------|----------|
| Transactions | ~5 Million |
| Accounts | ~500,000+ |
| Laundering Transactions | ~5,000 |
| Target Variable | Is Laundering |
| Domain | Financial Fraud Detection |

---

## 🏗️ Project Architecture

```text
Raw Transactions
        │
        ▼
Graph Construction
        │
        ▼
Network Analysis
(In-Degree, Out-Degree,
Degree Centrality, PageRank)
        │
        ▼
Community Detection
(Louvain Algorithm)
        │
        ▼
Feature Engineering
        │
        ▼
CatBoost Classifier
        │
        ▼
Fraud Prediction
        │
        ▼
SHAP Explainability
        │
        ▼
Streamlit Dashboard
```

---

## 🔍 Graph Features Used

### Network Centrality Features

- In-Degree
- Out-Degree
- Degree Centrality
- PageRank Score

### Community Features

- Community ID
- Community Size

These features help capture account influence, transaction behavior, and suspicious network structures.

---

## 🤖 Machine Learning Model

### CatBoost Classifier

The CatBoost model was trained using graph-based features to classify suspicious activities.

### Model Capabilities

- Fraud Detection
- Risk Scoring
- Account Classification
- Community Risk Assessment

---

## 🔬 Explainable AI

The project integrates SHAP (SHapley Additive Explanations) to explain model predictions.

### Benefits

- Feature Importance Analysis
- Prediction Transparency
- Regulatory Compliance Support
- Improved Investigation Efficiency

---

## 🖥️ Dashboard Features

### 🏠 Home Dashboard
- Dataset Overview
- Key Metrics
- Fraud Statistics

### 🕸️ Network Analytics
- Graph Analysis
- Centrality Insights
- Community Metrics

### 🔺 Fraud Ring Explorer
- Community Investigation
- Fraud Ring Detection
- High-Risk Community Analysis

### 🔍 Suspicious Account Explorer
- Account Search
- Account Risk Analysis
- Transaction Investigation

### 🎯 Fraud Prediction
- Risk Score Prediction
- Fraud Probability Estimation
- Interactive Risk Gauge

### 🔬 SHAP Explainability
- Feature Importance
- Prediction Interpretation

### 📊 Model Performance
- Classification Metrics
- Confusion Matrix
- Performance Evaluation

---

## 🛠️ Technologies Used

### Programming
- Python

### Data Processing
- Pandas
- NumPy

### Graph Analytics
- NetworkX
- Louvain Community Detection

### Machine Learning
- CatBoost
- Scikit-Learn

### Explainable AI
- SHAP

### Visualization
- Plotly
- Matplotlib

### Web Application
- Streamlit

---

## 📁 Project Structure

```text
project/
│
├── app.py
├── data/
├── models/
├── outputs/
├── requirements.txt
└── README.md
```

---

## 🚀 Installation

```bash
git clone <your-repository-url>

cd fraud-ring-detection

pip install -r requirements.txt

streamlit run app.py
```

---

## 📊 Key Highlights

✅ Graph-Based Fraud Detection

✅ Network Centrality Analysis

✅ Community Detection

✅ CatBoost Classification

✅ SHAP Explainability

✅ Interactive Streamlit Dashboard

✅ Fraud Ring Investigation

✅ Anti-Money Laundering (AML) Analytics

---

## 👨‍💻 Author

**Yogeshwaran S**

Data Scientist | AI & ML Engineer | Data Engineer

GitHub:
https://github.com/Yogesh-DataScientist

LinkedIn:
https://www.linkedin.com/in/yogeshwaran-s-bb0b8b314/

---

⭐ If you found this project useful, please consider giving it a star on GitHub!
