# 💳 Credit Card Fraud Detection & Business Intelligence Dashboard

A full end-to-end **Data Analytics + Machine Learning + Business Intelligence** project that detects fraudulent transactions and presents actionable insights through an interactive Power BI dashboard.

---

## 🚀 Project Overview

This project analyzes credit card transactions to identify fraudulent activity using machine learning models and visualizes insights through a professional BI dashboard.

It covers the complete data pipeline:

* Data preprocessing & imbalance handling
* Machine learning modeling & evaluation
* SQL-based business intelligence analysis
* Interactive dashboard reporting

---

## 📊 Power BI Dashboard

![Dashboard](pbi_dashboard.png)

📁 **Download the interactive dashboard:**
[Download Dashboard.pbix](Dashboard.pbix)

---

## ⚙️ End-to-End Pipeline

```mermaid
flowchart LR
A[Raw Dataset] --> B[Data Preprocessing]
B --> C[Feature Engineering]
C --> D[Model Training]
D --> E[Model Evaluation]
E --> F[Predictions Export]
F --> G[SQL Analysis]
G --> H[Power BI Dashboard]
```

---

## 📂 Dataset

* Source: Kaggle Credit Card Fraud Dataset
* Link: [https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
* Transactions: 284,807
* Fraud Cases: 492 (~0.17%)

---

## 🔍 Exploratory Data Analysis

![EDA](eda_plots.png)

**Key observations:**

* Severe class imbalance (fraud is extremely rare)
* Most transactions are low-value
* Fraud transactions show distinct behavioral patterns over time

---

## 🤖 Machine Learning Models

**Models implemented:**

* Logistic Regression
* Random Forest
* XGBoost

**Techniques Used:**

* Standardization of features
* SMOTE for class imbalance
* Stratified train-test split

---

## 📈 Model Evaluation

![Model Evaluation](model_evaluation.png)

**Performance highlights:**

* ROC-AUC Score: ~0.97 – 0.98
* High precision-recall performance
* Strong fraud detection capability with minimal false negatives

---

## 📊 Feature Importance (Random Forest)

![Feature Importance](feature_importance.png)

**Top contributing features:**

* V14, V10, V4, V17
* PCA-transformed variables show strong predictive power

---

## 🧠 SQL Business Intelligence Analysis

![SQL Insights](sql_insights.png)

**Insights generated using SQLite:**

* Fraud rate by transaction amount category
* Time-based fraud distribution
* Financial impact analysis
* Risk-level segmentation

---

## 💡 Key Insights

* Fraud transactions account for less than **0.2%** of total data
* High-value transactions have higher fraud probability
* Fraud patterns vary across time periods
* Model successfully captures high-risk transactions with strong accuracy

---

## 📁 Project Structure

```
├── Dashboard.pbix
├── eda_plots.png
├── model_evaluation.png
├── feature_importance.png
├── sql_insights.png
├── fraud_predictions.xlsx
├── model_summary.xlsx
├── sql_analysis_results.xlsx
├── fraud_detection.py
├── sql_analysis.py
├── requirements.txt
├── README.md
```

---

## 🛠️ Tech Stack

**Languages & Libraries:**

* Python (Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib, Seaborn)
* SQL (SQLite)

**Tools:**

* Power BI
* Jupyter Notebook / Python Scripts

---

## 📌 How to Run the Project

1. Clone the repository:

```bash
git clone https://github.com/Argu333/Credit-Card-Fraud-Detection-System-with-BI-Dashboard.git
cd Credit-Card-Fraud-Detection-System-with-BI-Dashboard
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Download the dataset:

* Go to: [https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
* Download `creditcard.csv`
* Place it in the **root project folder** (same directory as `fraud_detection.py`)

4. Run the ML pipeline:

```bash
python fraud_detection.py
```

5. Run SQL analysis:

```bash
python sql_analysis.py
```

6. Open Power BI:

* Load `fraud_predictions.xlsx` or `sql_analysis_results.xlsx`
* Open `Dashboard.pbix`

---

## 📬 Contact

* GitHub: [https://github.com/Argu333](https://github.com/Argu333)

---

## ⭐ Acknowledgements

* Kaggle dataset by ULB Machine Learning Group
* Open-source ML and visualization libraries

---

## 📢 Final Note

This project demonstrates the integration of:

✔ Machine Learning
✔ Data Engineering
✔ SQL Analytics
✔ Business Intelligence

— delivering a complete, industry-relevant fraud detection solution.
