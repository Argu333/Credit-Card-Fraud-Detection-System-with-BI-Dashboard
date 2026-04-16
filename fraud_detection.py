# ============================================================
#  Credit Card Fraud Detection — CSE_4060 (Data Mining)
#  Tool: Python | Dataset: Kaggle Credit Card Fraud
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, precision_recall_curve,
                             average_precision_score)
from imblearn.over_sampling import SMOTE

# ── Optional: XGBoost (comment out if not installed) ──────
try:
    from xgboost import XGBClassifier
    USE_XGB = True
except ImportError:
    USE_XGB = False
    print("XGBoost not found — skipping XGB model.")

print("=" * 60)
print("  CREDIT CARD FRAUD DETECTION SYSTEM")
print("=" * 60)


# ─────────────────────────────────────────────────────────────
# STEP 1: LOAD DATA
# ─────────────────────────────────────────────────────────────
print("\n[1/6] Loading dataset...")
df = pd.read_csv("creditcard.csv")

print(f"  Total transactions : {len(df):,}")
print(f"  Fraudulent         : {df['Class'].sum():,} ({df['Class'].mean()*100:.2f}%)")
print(f"  Legitimate         : {(df['Class']==0).sum():,}")
print(f"  Features           : {df.shape[1]}")


# ─────────────────────────────────────────────────────────────
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────────────────────
print("\n[2/6] Running EDA and saving plots...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Exploratory Data Analysis", fontsize=16, fontweight='bold')

# 2a. Class imbalance
class_counts = df['Class'].value_counts()
axes[0].bar(['Legitimate', 'Fraudulent'], class_counts.values,
            color=['steelblue', 'crimson'], edgecolor='black')
axes[0].set_title('Class Distribution')
axes[0].set_ylabel('Number of Transactions')
for i, v in enumerate(class_counts.values):
    axes[0].text(i, v + 500, f'{v:,}', ha='center', fontweight='bold')

# 2b. Transaction amount distribution
axes[1].hist(df[df['Class'] == 0]['Amount'], bins=50, alpha=0.6,
             label='Legitimate', color='steelblue')
axes[1].hist(df[df['Class'] == 1]['Amount'], bins=50, alpha=0.8,
             label='Fraudulent', color='crimson')
axes[1].set_title('Transaction Amount Distribution')
axes[1].set_xlabel('Amount (€)')
axes[1].set_ylabel('Frequency')
axes[1].legend()
axes[1].set_xlim(0, 2500)

# 2c. Fraud over time
axes[2].scatter(df[df['Class'] == 0]['Time'] / 3600,
                df[df['Class'] == 0]['Amount'],
                alpha=0.1, s=1, label='Legitimate', color='steelblue')
axes[2].scatter(df[df['Class'] == 1]['Time'] / 3600,
                df[df['Class'] == 1]['Amount'],
                alpha=0.6, s=10, label='Fraudulent', color='crimson')
axes[2].set_title('Fraud Distribution Over Time')
axes[2].set_xlabel('Time (hours)')
axes[2].set_ylabel('Amount (€)')
axes[2].legend()

plt.tight_layout()
plt.savefig("eda_plots.png", dpi=150)
plt.close()
print("  Saved: eda_plots.png")


# ─────────────────────────────────────────────────────────────
# STEP 3: PREPROCESSING
# ─────────────────────────────────────────────────────────────
print("\n[3/6] Preprocessing data...")

# Scale Amount and Time (V1-V28 are already PCA-scaled)
scaler = StandardScaler()
df['Amount_Scaled'] = scaler.fit_transform(df[['Amount']])
df['Time_Scaled'] = scaler.fit_transform(df[['Time']])

# Feature matrix and target
feature_cols = [f'V{i}' for i in range(1, 29)] + ['Amount_Scaled', 'Time_Scaled']
X = df[feature_cols]
y = df['Class']

# Train/test split (stratified to preserve fraud ratio)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"  Training samples : {len(X_train):,}")
print(f"  Testing samples  : {len(X_test):,}")

# Apply SMOTE to balance training data
print("  Applying SMOTE to balance training data...")
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
print(f"  After SMOTE — Fraud: {y_train_sm.sum():,} | Legit: {(y_train_sm==0).sum():,}")


# ─────────────────────────────────────────────────────────────
# STEP 4: TRAIN MODELS
# ─────────────────────────────────────────────────────────────
print("\n[4/6] Training models...")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
}
if USE_XGB:
    models["XGBoost"] = XGBClassifier(n_estimators=100, random_state=42,
                                       eval_metric='logloss', n_jobs=-1)

results = {}
for name, model in models.items():
    print(f"  Training {name}...")
    model.fit(X_train_sm, y_train_sm)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    results[name] = {
        "model":  model,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "roc_auc": roc_auc_score(y_test, y_prob),
        "avg_precision": average_precision_score(y_test, y_prob),
    }
    print(f"    ROC-AUC: {results[name]['roc_auc']:.4f} | "
          f"Avg Precision: {results[name]['avg_precision']:.4f}")


# ─────────────────────────────────────────────────────────────
# STEP 5: EVALUATE BEST MODEL
# ─────────────────────────────────────────────────────────────
print("\n[5/6] Evaluating models and saving results...")

best_name = max(results, key=lambda k: results[k]['roc_auc'])
best = results[best_name]
print(f"\n  ★ Best Model: {best_name} (ROC-AUC: {best['roc_auc']:.4f})")

print(f"\n  Classification Report — {best_name}:")
print(classification_report(y_test, best['y_pred'],
                             target_names=['Legitimate', 'Fraudulent']))

# Plots: Confusion Matrix + ROC Curve + PR Curve
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle(f"Model Evaluation — {best_name}", fontsize=16, fontweight='bold')

# Confusion matrix
cm = confusion_matrix(y_test, best['y_pred'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Legit', 'Fraud'],
            yticklabels=['Legit', 'Fraud'])
axes[0].set_title('Confusion Matrix')
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Actual')

# ROC curves (all models)
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    axes[1].plot(fpr, tpr, label=f"{name} (AUC={res['roc_auc']:.3f})")
axes[1].plot([0, 1], [0, 1], 'k--', label='Random')
axes[1].set_title('ROC Curve Comparison')
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].legend(fontsize=8)

# Precision-Recall curve
prec, rec, _ = precision_recall_curve(y_test, best['y_prob'])
axes[2].plot(rec, prec, color='darkorange')
axes[2].set_title(f'Precision-Recall Curve\n(AP={best["avg_precision"]:.3f})')
axes[2].set_xlabel('Recall')
axes[2].set_ylabel('Precision')
axes[2].fill_between(rec, prec, alpha=0.2, color='darkorange')

plt.tight_layout()
plt.savefig("model_evaluation.png", dpi=150)
plt.close()
print("  Saved: model_evaluation.png")

# Feature importance (Random Forest)
if "Random Forest" in results:
    rf_model = results["Random Forest"]["model"]
    importances = pd.Series(rf_model.feature_importances_, index=feature_cols)
    top15 = importances.nlargest(15)

    plt.figure(figsize=(10, 6))
    top15.sort_values().plot(kind='barh', color='steelblue', edgecolor='black')
    plt.title("Top 15 Feature Importances — Random Forest", fontweight='bold')
    plt.xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.close()
    print("  Saved: feature_importance.png")


# ─────────────────────────────────────────────────────────────
# STEP 6: EXPORT PREDICTIONS FOR BI DASHBOARD
# ─────────────────────────────────────────────────────────────
print("\n[6/6] Exporting predictions for BI dashboard...")

test_indices = X_test.index
export_df = df.loc[test_indices, ['Time', 'Amount', 'Class']].copy()
export_df['Time_Hours'] = (export_df['Time'] / 3600).round(2)
export_df['Predicted_Class'] = best['y_pred']
export_df['Fraud_Probability'] = best['y_prob'].round(4)
export_df['Transaction_Status'] = export_df['Predicted_Class'].map(
    {0: 'Legitimate', 1: 'Fraudulent'})
export_df['Actual_Status'] = export_df['Class'].map(
    {0: 'Legitimate', 1: 'Fraudulent'})
export_df['Correct_Prediction'] = (
    export_df['Predicted_Class'] == export_df['Class'])

# Save to Excel for Power BI / Tableau
export_df.to_excel("fraud_predictions.xlsx", index=False)
print("  Saved: fraud_predictions.xlsx")

# Summary stats export
summary = {
    "Total Transactions Tested": len(export_df),
    "Actual Frauds": int(export_df['Class'].sum()),
    "Predicted Frauds": int(export_df['Predicted_Class'].sum()),
    "True Positives": int(cm[1][1]),
    "False Positives": int(cm[0][1]),
    "False Negatives": int(cm[1][0]),
    "True Negatives": int(cm[0][0]),
    "ROC-AUC Score": round(best['roc_auc'], 4),
    "Best Model": best_name,
}
summary_df = pd.DataFrame(list(summary.items()), columns=["Metric", "Value"])
summary_df.to_excel("model_summary.xlsx", index=False)
print("  Saved: model_summary.xlsx")

print("\n" + "=" * 60)
print("  ✅ ALL DONE! Files generated:")
print("     📊 eda_plots.png          → EDA visualizations")
print("     📊 model_evaluation.png   → ROC, CM, PR curves")
print("     📊 feature_importance.png → Top features")
print("     📁 fraud_predictions.xlsx → For Power BI / Tableau")
print("     📁 model_summary.xlsx     → Summary metrics")
print("=" * 60)