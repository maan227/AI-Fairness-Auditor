import sys
sys.path.append('..')  # Add parent directory to path
from src.bias_detector import BiasDetector
```

---

## ✅ **CORRECT FINAL STRUCTURE**
```
ai-fairness-auditor/
├── src/                          ← CREATE THIS
│   ├── bias_detector.py          ← MOVE HERE
│   └── report_generator.py       ← MOVE HERE
├── data/                         ← Keep lowercase
│   └── sample_hiring_data.csv
├── images/                       ← Keep lowercase
│   └── fairness_dashboard.png
├── notebooks/                    ← Keep lowercase
│   └── analysis.py
├── reports/                      ← Keep lowercase (empty is OK)
├── .gitignore                    ✅
├── LICENSE                       ✅
├── README.md                     ✅
├── requirements.txt              ✅
└── test_project.py               ✅



# AI Fairness & Ethical Risk Auditor
# Interactive Analysis Notebook
# Author: Usman Mansha

# ============================================
# CELL 1: Import Libraries
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Set style for visualisations
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

print("✅ Libraries imported successfully!")

# ============================================
# CELL 2: Load Dataset
# ============================================

# Load the sample hiring dataset
df = pd.read_csv('data/sample_hiring_data.csv')

# Display basic info
print(f"Dataset Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"\nFirst 5 rows:")
df.head()

# ============================================
# CELL 3: Data Overview
# ============================================

# Check data types and missing values
print("Data Types & Missing Values:")
print("-" * 40)
for col in df.columns:
    missing = df[col].isnull().sum()
    dtype = df[col].dtype
    print(f"{col}: {dtype} | Missing: {missing}")

# ============================================
# CELL 4: Gender Distribution Analysis
# ============================================

# Analyse gender distribution
gender_counts = df['gender'].value_counts()
gender_pct = df['gender'].value_counts(normalize=True)

print("Gender Distribution:")
print("-" * 40)
for gender, count in gender_counts.items():
    pct = gender_pct[gender] * 100
    print(f"{gender}: {count} ({pct:.1f}%)")

# Calculate balance ratio
balance_ratio = gender_pct.min() / gender_pct.max()
print(f"\nBalance Ratio: {balance_ratio:.2f}")
print(f"Status: {'✅ Fair' if balance_ratio >= 0.8 else '⚠️ Warning'}")

# Visualise
fig, ax = plt.subplots(figsize=(8, 5))
colors = ['#3498db', '#e74c3c']
bars = ax.bar(gender_counts.index, gender_counts.values, color=colors)
ax.set_title('Gender Distribution in Dataset', fontsize=14, fontweight='bold')
ax.set_ylabel('Count')
for bar, pct in zip(bars, gender_pct.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
            f'{pct:.1%}', ha='center', fontsize=11)
plt.tight_layout()
plt.show()

# ============================================
# CELL 5: Hiring Rate by Gender
# ============================================

# Calculate hiring rates by gender
hiring_by_gender = df.groupby('gender')['hired'].agg(['sum', 'count', 'mean'])
hiring_by_gender.columns = ['Hired', 'Total', 'Hire Rate']
hiring_by_gender['Hire Rate'] = hiring_by_gender['Hire Rate'] * 100

print("Hiring Rates by Gender:")
print("-" * 40)
print(hiring_by_gender)

# Calculate Disparate Impact
male_rate = df[df['gender'] == 'Male']['hired'].mean()
female_rate = df[df['gender'] == 'Female']['hired'].mean()
disparate_impact = female_rate / male_rate

print(f"\n📊 Disparate Impact Analysis:")
print(f"Male Hiring Rate: {male_rate:.1%}")
print(f"Female Hiring Rate: {female_rate:.1%}")
print(f"Disparate Impact Ratio: {disparate_impact:.2f}")
print(f"Status: {'✅ Fair (≥0.80)' if disparate_impact >= 0.8 else '⚠️ Potential Bias (<0.80)'}")

# Visualise
fig, ax = plt.subplots(figsize=(8, 5))
rates = [male_rate * 100, female_rate * 100]
bars = ax.bar(['Male', 'Female'], rates, color=['#3498db', '#e74c3c'])
ax.axhline(y=male_rate * 100 * 0.8, color='orange', linestyle='--', 
           label='80% Threshold', linewidth=2)
ax.set_title('Hiring Rate by Gender (Disparate Impact Analysis)', fontsize=14, fontweight='bold')
ax.set_ylabel('Hiring Rate (%)')
ax.legend()
for bar, rate in zip(bars, rates):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
            f'{rate:.1f}%', ha='center', fontsize=11)
plt.tight_layout()
plt.show()

# ============================================
# CELL 6: Age Distribution Analysis
# ============================================

# Create age groups
df['age_group'] = pd.cut(df['age'], bins=[18, 25, 35, 45, 55, 100], 
                         labels=['18-25', '26-35', '36-45', '46-55', '55+'])

# Age group distribution
age_dist = df['age_group'].value_counts().sort_index()

print("Age Group Distribution:")
print("-" * 40)
print(age_dist)

# Visualise
fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(age_dist.index, age_dist.values, color='#2ecc71')
ax.set_title('Age Group Distribution', fontsize=14, fontweight='bold')
ax.set_xlabel('Age Group')
ax.set_ylabel('Count')
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, 
            int(bar.get_height()), ha='center', fontsize=10)
plt.tight_layout()
plt.show()

# ============================================
# CELL 7: Hiring Rate by Age Group
# ============================================

hiring_by_age = df.groupby('age_group')['hired'].mean() * 100

print("Hiring Rate by Age Group:")
print("-" * 40)
for age, rate in hiring_by_age.items():
    print(f"{age}: {rate:.1f}%")

# Visualise
fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(hiring_by_age.index, hiring_by_age.values, color='#9b59b6')
ax.set_title('Hiring Rate by Age Group', fontsize=14, fontweight='bold')
ax.set_xlabel('Age Group')
ax.set_ylabel('Hiring Rate (%)')
ax.axhline(y=hiring_by_age.mean(), color='red', linestyle='--', label='Average')
ax.legend()
plt.tight_layout()
plt.show()

# ============================================
# CELL 8: Calculate Overall Ethics Score
# ============================================

def calculate_ethics_score():
    score = 100
    issues = []
    
    # Gender balance check
    if balance_ratio < 0.8:
        score -= 15
        issues.append("Gender imbalance detected")
    
    # Disparate impact check
    if disparate_impact < 0.8:
        score -= 25
        issues.append("Disparate impact below threshold")
    
    # Age bias check (if any group has very low hiring rate)
    if hiring_by_age.min() < 40:
        score -= 10
        issues.append("Age group bias detected")
    
    return score, issues

ethics_score, issues = calculate_ethics_score()

print("=" * 50)
print("🎯 OVERALL ETHICS SCORE")
print("=" * 50)
print(f"\nScore: {ethics_score}/100")

if ethics_score >= 80:
    risk_level = "Low Risk ✅"
elif ethics_score >= 60:
    risk_level = "Moderate Risk ⚠️"
else:
    risk_level = "High Risk ❌"

print(f"Risk Level: {risk_level}")

if issues:
    print(f"\nIssues Found:")
    for issue in issues:
        print(f"  • {issue}")

# ============================================
# CELL 9: Summary Dashboard
# ============================================

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('AI Fairness Audit Dashboard', fontsize=16, fontweight='bold')

# 1. Gender Distribution
axes[0,0].bar(gender_counts.index, gender_counts.values, color=['#3498db', '#e74c3c'])
axes[0,0].set_title('Gender Distribution')
axes[0,0].set_ylabel('Count')

# 2. Hiring Rate by Gender
axes[0,1].bar(['Male', 'Female'], [male_rate*100, female_rate*100], color=['#3498db', '#e74c3c'])
axes[0,1].axhline(y=male_rate*100*0.8, color='orange', linestyle='--', label='80% Rule')
axes[0,1].set_title('Hiring Rate by Gender')
axes[0,1].set_ylabel('Rate (%)')
axes[0,1].legend()

# 3. Age Distribution
axes[1,0].bar(age_dist.index, age_dist.values, color='#2ecc71')
axes[1,0].set_title('Age Distribution')
axes[1,0].tick_params(axis='x', rotation=45)

# 4. Ethics Score Gauge
score_color = '#2ecc71' if ethics_score >= 80 else '#f39c12' if ethics_score >= 60 else '#e74c3c'
axes[1,1].barh(['Ethics Score'], [ethics_score], color=score_color, height=0.5)
axes[1,1].set_xlim(0, 100)
axes[1,1].set_title(f'Ethics Score: {ethics_score}/100 ({risk_level})')
axes[1,1].axvline(x=80, color='green', linestyle='--', alpha=0.5)
axes[1,1].axvline(x=60, color='orange', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('images/fairness_dashboard.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n✅ Dashboard saved to images/fairness_dashboard.png")

# ============================================
# CELL 10: Export Results
# ============================================

results_summary = {
    'Analysis Date': datetime.now().strftime('%Y-%m-%d %H:%M'),
    'Dataset Size': len(df),
    'Gender Balance Ratio': round(balance_ratio, 2),
    'Disparate Impact Ratio': round(disparate_impact, 2),
    'Ethics Score': ethics_score,
    'Risk Level': risk_level.replace('✅', '').replace('⚠️', '').replace('❌', '').strip()
}

print("📋 Results Summary:")
print("-" * 40)
for key, value in results_summary.items():
    print(f"{key}: {value}")

print("\n✅ Analysis Complete!")