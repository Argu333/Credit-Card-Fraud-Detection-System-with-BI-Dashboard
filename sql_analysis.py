# ============================================================
#  Credit Card Fraud Detection — SQL Analysis
#  CSE_4018 (Business Intelligence) — Phase 3
#  Tool: Python + SQLite
# ============================================================

import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("  SQL ANALYSIS — FRAUD DETECTION BI LAYER")
print("=" * 60)


# ─────────────────────────────────────────────────────────────
# STEP 1: LOAD EXCEL INTO SQLITE DATABASE
# ─────────────────────────────────────────────────────────────
print("\n[1/4] Loading predictions into SQLite database...")

df = pd.read_excel("fraud_predictions.xlsx")

# Add derived columns for richer SQL analysis
df['Amount_Category'] = pd.cut(df['Amount'],
    bins=[0, 10, 50, 200, 500, 999999],
    labels=['Micro (<€10)', 'Small (€10-50)',
            'Medium (€50-200)', 'Large (€200-500)', 'Very Large (>€500)'])

df['Time_Period'] = pd.cut(df['Time_Hours'],
    bins=[0, 6, 12, 18, 24, 48],
    labels=['Night (0-6h)', 'Morning (6-12h)',
            'Afternoon (12-18h)', 'Evening (18-24h)', 'Day 2 (24-48h)'])

df['Risk_Level'] = pd.cut(df['Fraud_Probability'],
    bins=[0, 0.3, 0.6, 0.85, 1.0],
    labels=['Low Risk', 'Medium Risk', 'High Risk', 'Critical Risk'])

# Write to SQLite
conn = sqlite3.connect("fraud_analysis.db")
df.to_sql("transactions", conn, if_exists="replace", index=False)
print(f"  ✅ Loaded {len(df):,} transactions into fraud_analysis.db")
print(f"  Columns: {', '.join(df.columns.tolist())}")


# ─────────────────────────────────────────────────────────────
# STEP 2: RUN SQL QUERIES
# ─────────────────────────────────────────────────────────────
print("\n[2/4] Running SQL queries...")

def run_query(title, sql):
    print(f"\n  ── {title} ──")
    result = pd.read_sql_query(sql, conn)
    print(result.to_string(index=False))
    return result


# Q1: Overall fraud summary
q1 = run_query("Q1: Overall Detection Summary", """
    SELECT
        Transaction_Status                        AS Status,
        COUNT(*)                                  AS Total_Transactions,
        ROUND(AVG(Amount), 2)                     AS Avg_Amount_EUR,
        ROUND(SUM(Amount), 2)                     AS Total_Amount_EUR,
        ROUND(AVG(Fraud_Probability) * 100, 2)    AS Avg_Fraud_Prob_Pct
    FROM transactions
    GROUP BY Transaction_Status
    ORDER BY Transaction_Status DESC
""")

# Q2: Model performance
q2 = run_query("Q2: Model Prediction Performance", """
    SELECT
        Actual_Status,
        Predicted_Class,
        Transaction_Status    AS Predicted_Status,
        COUNT(*)              AS Count,
        CASE
            WHEN Actual_Status = Transaction_Status THEN 'Correct'
            ELSE 'Incorrect'
        END                   AS Prediction_Result
    FROM transactions
    WHERE Actual_Status = 'Fraudulent'
    GROUP BY Actual_Status, Predicted_Class, Transaction_Status
""")

# Q3: Fraud by amount category
q3 = run_query("Q3: Fraud Rate by Transaction Amount Category", """
    SELECT
        Amount_Category,
        COUNT(*)                                              AS Total,
        SUM(CASE WHEN Class = 1 THEN 1 ELSE 0 END)           AS Actual_Frauds,
        SUM(CASE WHEN Predicted_Class = 1 THEN 1 ELSE 0 END) AS Predicted_Frauds,
        ROUND(AVG(Amount), 2)                                 AS Avg_Amount,
        ROUND(SUM(CASE WHEN Class=1 THEN 1.0 ELSE 0 END)
              / COUNT(*) * 100, 3)                            AS Fraud_Rate_Pct
    FROM transactions
    GROUP BY Amount_Category
    ORDER BY Avg_Amount
""")

# Q4: Fraud by time period
q4 = run_query("Q4: Fraud Distribution by Time of Day", """
    SELECT
        Time_Period,
        COUNT(*)                                              AS Total_Transactions,
        SUM(CASE WHEN Class = 1 THEN 1 ELSE 0 END)           AS Actual_Frauds,
        ROUND(SUM(CASE WHEN Class=1 THEN 1.0 ELSE 0 END)
              / COUNT(*) * 100, 3)                            AS Fraud_Rate_Pct,
        ROUND(AVG(Amount), 2)                                 AS Avg_Transaction_Amount
    FROM transactions
    GROUP BY Time_Period
    ORDER BY Time_Period
""")

# Q5: High risk transactions
q5 = run_query("Q5: High & Critical Risk Transactions (Top 10 by Amount)", """
    SELECT
        ROUND(Time_Hours, 1)      AS Time_Hours,
        ROUND(Amount, 2)          AS Amount_EUR,
        Risk_Level,
        ROUND(Fraud_Probability * 100, 1) AS Fraud_Prob_Pct,
        Actual_Status,
        Transaction_Status        AS Predicted_Status,
        Correct_Prediction
    FROM transactions
    WHERE Risk_Level IN ('High Risk', 'Critical Risk')
    ORDER BY Fraud_Probability DESC
    LIMIT 10
""")

# Q6: Financial impact
q6 = run_query("Q6: Financial Impact Analysis", """
    SELECT
        'Total Amount at Risk (Actual Fraud)'      AS Metric,
        ROUND(SUM(CASE WHEN Class=1 THEN Amount ELSE 0 END), 2) AS Value_EUR
    FROM transactions
    UNION ALL
    SELECT
        'Amount Caught by Model (True Positives)',
        ROUND(SUM(CASE WHEN Class=1 AND Predicted_Class=1
                  THEN Amount ELSE 0 END), 2)
    FROM transactions
    UNION ALL
    SELECT
        'Amount Missed by Model (False Negatives)',
        ROUND(SUM(CASE WHEN Class=1 AND Predicted_Class=0
                  THEN Amount ELSE 0 END), 2)
    FROM transactions
    UNION ALL
    SELECT
        'False Alarm Amount (False Positives)',
        ROUND(SUM(CASE WHEN Class=0 AND Predicted_Class=1
                  THEN Amount ELSE 0 END), 2)
    FROM transactions
""")

# Q7: Risk level breakdown
q7 = run_query("Q7: Risk Level Breakdown", """
    SELECT
        Risk_Level,
        COUNT(*)                                              AS Transactions,
        SUM(CASE WHEN Class = 1 THEN 1 ELSE 0 END)           AS Actual_Frauds,
        ROUND(SUM(Amount), 2)                                 AS Total_Amount_EUR,
        ROUND(AVG(Fraud_Probability)*100, 2)                  AS Avg_Prob_Pct
    FROM transactions
    GROUP BY Risk_Level
    ORDER BY Avg_Prob_Pct DESC
""")


# ─────────────────────────────────────────────────────────────
# STEP 3: EXPORT ALL QUERY RESULTS TO EXCEL (for Power BI)
# ─────────────────────────────────────────────────────────────
print("\n[3/4] Exporting SQL results to Excel...")

with pd.ExcelWriter("sql_analysis_results.xlsx", engine='openpyxl') as writer:
    q1.to_excel(writer, sheet_name="Overall_Summary",        index=False)
    q2.to_excel(writer, sheet_name="Model_Performance",      index=False)
    q3.to_excel(writer, sheet_name="Fraud_by_Amount",        index=False)
    q4.to_excel(writer, sheet_name="Fraud_by_Time",          index=False)
    q5.to_excel(writer, sheet_name="High_Risk_Transactions", index=False)
    q6.to_excel(writer, sheet_name="Financial_Impact",       index=False)
    q7.to_excel(writer, sheet_name="Risk_Level_Breakdown",   index=False)
    df.to_excel(writer, sheet_name="All_Predictions",        index=False)

print("  ✅ Saved: sql_analysis_results.xlsx (8 sheets)")


# ─────────────────────────────────────────────────────────────
# STEP 4: VISUALIZATION OF SQL INSIGHTS
# ─────────────────────────────────────────────────────────────
print("\n[4/4] Generating SQL insight charts...")

fig = plt.figure(figsize=(18, 12))
fig.suptitle("SQL Business Intelligence Analysis — Fraud Detection",
             fontsize=18, fontweight='bold', y=1.01)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# Chart 1: Fraud rate by amount category
ax1 = fig.add_subplot(gs[0, 0])
q3_clean = q3.dropna(subset=['Amount_Category'])
colors = ['#2ecc71' if r < 0.1 else '#e67e22' if r < 0.5 else '#e74c3c'
          for r in q3_clean['Fraud_Rate_Pct']]
bars = ax1.bar(range(len(q3_clean)), q3_clean['Fraud_Rate_Pct'],
               color=colors, edgecolor='black')
ax1.set_xticks(range(len(q3_clean)))
ax1.set_xticklabels(q3_clean['Amount_Category'], rotation=30, ha='right', fontsize=8)
ax1.set_title('Fraud Rate by Amount Category', fontweight='bold')
ax1.set_ylabel('Fraud Rate (%)')
for bar, val in zip(bars, q3_clean['Fraud_Rate_Pct']):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
             f'{val:.3f}%', ha='center', va='bottom', fontsize=7)

# Chart 2: Fraud by time period
ax2 = fig.add_subplot(gs[0, 1])
q4_clean = q4.dropna(subset=['Time_Period'])
ax2.bar(q4_clean['Time_Period'], q4_clean['Actual_Frauds'],
        color='#e74c3c', edgecolor='black')
ax2.set_title('Actual Frauds by Time Period', fontweight='bold')
ax2.set_ylabel('Number of Fraudulent Transactions')
ax2.tick_params(axis='x', rotation=20)

# Chart 3: Financial impact
ax3 = fig.add_subplot(gs[0, 2])
q6_plot = q6.copy()
bars3 = ax3.barh(q6_plot['Metric'], q6_plot['Value_EUR'],
                  color=['#e74c3c', '#2ecc71', '#e67e22', '#3498db'],
                  edgecolor='black')
ax3.set_title('Financial Impact (€)', fontweight='bold')
ax3.set_xlabel('Amount (€)')
for bar, val in zip(bars3, q6_plot['Value_EUR']):
    ax3.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
             f'€{val:,.2f}', va='center', fontsize=8)
ax3.set_yticklabels([m[:28] for m in q6_plot['Metric']], fontsize=7)

# Chart 4: Risk level pie
ax4 = fig.add_subplot(gs[1, 0])
q7_clean = q7.dropna(subset=['Risk_Level'])
pie_colors = ['#2ecc71', '#f39c12', '#e67e22', '#e74c3c'][:len(q7_clean)]
ax4.pie(q7_clean['Transactions'], labels=q7_clean['Risk_Level'],
        autopct='%1.1f%%', colors=pie_colors, startangle=90)
ax4.set_title('Transaction Risk Level Distribution', fontweight='bold')

# Chart 5: Fraud probability histogram
ax5 = fig.add_subplot(gs[1, 1])
fraud_probs = df[df['Class'] == 1]['Fraud_Probability']
legit_probs = df[df['Class'] == 0]['Fraud_Probability']
ax5.hist(legit_probs, bins=40, alpha=0.6, label='Legitimate', color='steelblue')
ax5.hist(fraud_probs, bins=40, alpha=0.8, label='Fraudulent', color='crimson')
ax5.set_title('Fraud Probability Distribution', fontweight='bold')
ax5.set_xlabel('Predicted Fraud Probability')
ax5.set_ylabel('Count')
ax5.legend()
ax5.set_yscale('log')

# Chart 6: Amount vs probability scatter
ax6 = fig.add_subplot(gs[1, 2])
sample = df.sample(min(5000, len(df)), random_state=42)
scatter = ax6.scatter(sample['Amount'], sample['Fraud_Probability'],
                      c=sample['Class'], cmap='RdYlGn_r',
                      alpha=0.4, s=10)
ax6.set_title('Amount vs Fraud Probability', fontweight='bold')
ax6.set_xlabel('Transaction Amount (€)')
ax6.set_ylabel('Fraud Probability')
plt.colorbar(scatter, ax=ax6, label='Actual Class')

plt.tight_layout()
plt.savefig("sql_insights.png", dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ Saved: sql_insights.png")

conn.close()

print("\n" + "=" * 60)
print("  ✅ PHASE 3 COMPLETE! Files generated:")
print("     🗄️  fraud_analysis.db          → SQLite database")
print("     📁  sql_analysis_results.xlsx  → 8 sheets for Power BI")
print("     📊  sql_insights.png           → BI insight charts")
print("=" * 60)
print("\n  👉 NEXT: Open sql_analysis_results.xlsx in Power BI")