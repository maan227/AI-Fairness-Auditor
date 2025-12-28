"""
AI Fairness & Ethical Risk Auditor
Author: Usman Mansha
Description: A tool to detect bias and measure fairness in datasets
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

class BiasDetector:
    """Main class for detecting bias in datasets"""
    
    def __init__(self, filepath):
        """Load dataset from CSV file"""
        self.df = pd.read_csv(filepath)
        self.results = {}
        print(f"✅ Loaded dataset with {len(self.df)} rows and {len(self.df.columns)} columns")
    
    def check_gender_balance(self, gender_col='gender'):
        """Check if gender distribution is balanced"""
        if gender_col not in self.df.columns:
            return None
        counts = self.df[gender_col].value_counts(normalize=True)
        balance_ratio = counts.min() / counts.max()
        self.results['gender_balance'] = {
            'ratio': round(balance_ratio, 2),
            'distribution': counts.to_dict(),
            'status': 'Fair' if balance_ratio >= 0.8 else 'Warning'
        }
        return self.results['gender_balance']
    
    def check_age_distribution(self, age_col='age'):
        """Analyse age distribution for bias"""
        if age_col not in self.df.columns:
            return None
        age_groups = pd.cut(self.df[age_col], bins=[18,25,35,45,55,65,100], 
                          labels=['18-25','26-35','36-45','46-55','56-65','65+'])
        counts = age_groups.value_counts(normalize=True)
        std_dev = counts.std()
        self.results['age_distribution'] = {
            'groups': counts.to_dict(),
            'std_dev': round(std_dev, 3),
            'status': 'Fair' if std_dev < 0.1 else 'Warning'
        }
        return self.results['age_distribution']
    
    def calculate_disparate_impact(self, protected_col='gender', outcome_col='hired', 
                                   protected_value='Female', reference_value='Male'):
        """Calculate Disparate Impact ratio (80% rule)"""
        if protected_col not in self.df.columns or outcome_col not in self.df.columns:
            return None
        protected = self.df[self.df[protected_col] == protected_value][outcome_col].mean()
        reference = self.df[self.df[protected_col] == reference_value][outcome_col].mean()
        if reference == 0:
            return None
        di_ratio = protected / reference
        self.results['disparate_impact'] = {
            'ratio': round(di_ratio, 2),
            'protected_rate': round(protected, 2),
            'reference_rate': round(reference, 2),
            'status': 'Fair' if di_ratio >= 0.8 else 'Potential Bias'
        }
        return self.results['disparate_impact']
    
    def calculate_statistical_parity(self, protected_col='gender', outcome_col='hired'):
        """Calculate Statistical Parity Difference"""
        if protected_col not in self.df.columns or outcome_col not in self.df.columns:
            return None
        group_rates = self.df.groupby(protected_col)[outcome_col].mean()
        sp_diff = group_rates.max() - group_rates.min()
        self.results['statistical_parity'] = {
            'difference': round(sp_diff, 3),
            'group_rates': group_rates.to_dict(),
            'status': 'Fair' if sp_diff < 0.1 else 'Warning'
        }
        return self.results['statistical_parity']
    
    def calculate_ethics_score(self):
        """Calculate overall ethical risk score (0-100)"""
        score = 100
        if 'gender_balance' in self.results:
            if self.results['gender_balance']['status'] == 'Warning':
                score -= 15
        if 'age_distribution' in self.results:
            if self.results['age_distribution']['status'] == 'Warning':
                score -= 10
        if 'disparate_impact' in self.results:
            if self.results['disparate_impact']['status'] == 'Potential Bias':
                score -= 25
        if 'statistical_parity' in self.results:
            if self.results['statistical_parity']['status'] == 'Warning':
                score -= 15
        
        if score >= 80:
            risk_level = 'Low Risk'
        elif score >= 60:
            risk_level = 'Moderate Risk'
        else:
            risk_level = 'High Risk'
        
        self.results['ethics_score'] = {
            'score': score,
            'risk_level': risk_level
        }
        return self.results['ethics_score']
    
    def run_full_analysis(self, gender_col='gender', age_col='age', 
                         outcome_col='hired'):
        """Run complete bias analysis"""
        print("\n" + "="*50)
        print("🔍 AI FAIRNESS & ETHICAL RISK AUDIT")
        print("="*50)
        
        print("\n📊 Checking Gender Balance...")
        self.check_gender_balance(gender_col)
        
        print("📊 Analysing Age Distribution...")
        self.check_age_distribution(age_col)
        
        print("📊 Calculating Disparate Impact...")
        self.calculate_disparate_impact(gender_col, outcome_col)
        
        print("📊 Calculating Statistical Parity...")
        self.calculate_statistical_parity(gender_col, outcome_col)
        
        print("📊 Computing Ethics Score...")
        self.calculate_ethics_score()
        
        self.print_report()
        return self.results
    
    def print_report(self):
        """Print formatted analysis report"""
        print("\n" + "="*50)
        print("📋 FAIRNESS AUDIT REPORT")
        print("="*50)
        print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        print(f"Dataset Size: {len(self.df)} records")
        print("-"*50)
        
        for metric, data in self.results.items():
            print(f"\n▶ {metric.upper().replace('_', ' ')}")
            if isinstance(data, dict):
                for key, value in data.items():
                    print(f"  • {key}: {value}")
        
        print("\n" + "="*50)
        if 'ethics_score' in self.results:
            score = self.results['ethics_score']['score']
            risk = self.results['ethics_score']['risk_level']
            print(f"🎯 OVERALL ETHICS SCORE: {score}/100 ({risk})")
        print("="*50)
    
    def create_visualisations(self, save_path='images/'):
        """Generate and save visualisation charts"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('AI Fairness Audit - Visual Report', fontsize=14, fontweight='bold')
        
        # Gender Distribution
        if 'gender_balance' in self.results:
            data = self.results['gender_balance']['distribution']
            axes[0,0].bar(data.keys(), data.values(), color=['#3498db', '#e74c3c'])
            axes[0,0].set_title('Gender Distribution')
            axes[0,0].set_ylabel('Proportion')
        
        # Age Distribution
        if 'age_distribution' in self.results:
            data = self.results['age_distribution']['groups']
            axes[0,1].bar(data.keys(), data.values(), color='#2ecc71')
            axes[0,1].set_title('Age Group Distribution')
            axes[0,1].tick_params(axis='x', rotation=45)
        
        # Disparate Impact
        if 'disparate_impact' in self.results:
            di = self.results['disparate_impact']
            bars = axes[1,0].bar(['Protected Group', 'Reference Group'], 
                                [di['protected_rate'], di['reference_rate']],
                                color=['#9b59b6', '#34495e'])
            axes[1,0].axhline(y=0.8*di['reference_rate'], color='r', linestyle='--', label='80% Threshold')
            axes[1,0].set_title('Disparate Impact Analysis')
            axes[1,0].legend()
        
        # Ethics Score Gauge
        if 'ethics_score' in self.results:
            score = self.results['ethics_score']['score']
            colors = ['#e74c3c' if score < 60 else '#f39c12' if score < 80 else '#2ecc71']
            axes[1,1].barh(['Ethics Score'], [score], color=colors)
            axes[1,1].set_xlim(0, 100)
            axes[1,1].set_title(f'Overall Ethics Score: {score}/100')
        
        plt.tight_layout()
        plt.savefig(f'{save_path}fairness_dashboard.png', dpi=150, bbox_inches='tight')
        print(f"\n✅ Visualisations saved to {save_path}fairness_dashboard.png")
        plt.show()


# Example Usage
if __name__ == "__main__":
    # Run analysis on sample data
    detector = BiasDetector('data/sample_hiring_data.csv')
    results = detector.run_full_analysis()
    detector.create_visualisations()
    # Example Usage
if __name__ == "__main__":
    # Run analysis on sample data
    detector = BiasDetector('../data/sample_hiring_data.csv')  # ← Add ../
    results = detector.run_full_analysis()
    detector.create_visualisations(save_path='../images/')  # ← Add ../