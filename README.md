# AI Fairness & Ethical Risk Auditor

A Python-based tool that analyses datasets and machine learning models for bias, fairness issues, and ethical risks. Designed to help organisations ensure responsible AI deployment.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Active-success.svg)

---

## Problem Statement

Modern AI systems often exhibit bias due to flawed or unbalanced datasets. These biases can lead to unfair outcomes in critical areas such as hiring, lending, and healthcare. This project provides a tool to identify and measure biases before AI models are deployed in production.

---

## Objectives

- Detect demographic bias in datasets
- Calculate fairness metrics (Disparate Impact, Statistical Parity)
- Identify underrepresented groups
- Generate an ethical risk score
- Produce a transparency report for stakeholders

---

## Tools & Technologies

| Tool | Purpose |
|------|---------|
| Python 3.8+ | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computations |
| Matplotlib | Data visualisation |
| Seaborn | Statistical graphics |
| Scikit-learn | ML metrics & analysis |

---

## Project Structure

```
ai-fairness-auditor/
├── data/
│   └── sample_hiring_data.csv
├── src/
│   ├── bias_detector.py
│   └── report_generator.py
├── notebooks/
│   └── analysis.ipynb
├── reports/
│   └── fairness_report.pdf
├── images/
│   └── dashboard_screenshot.png
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/ai-fairness-auditor.git

# Navigate to project folder
cd ai-fairness-auditor

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

```python
from src.bias_detector import BiasDetector

# Load your dataset
detector = BiasDetector('data/sample_hiring_data.csv')

# Run bias analysis
results = detector.run_full_analysis()

# Generate visualisations
detector.create_visualisations()
```

---

## Sample Output

| Metric | Value | Status |
|--------|-------|--------|
| Gender Balance | 0.65 | Warning |
| Age Distribution | 0.82 | Fair |
| Disparate Impact | 0.73 | Review |
| Overall Ethics Score | 72/100 | Moderate Risk |

---

## Author

**Usman Mansha**

- BSc Business & Information Technology – Virtual University of Pakistan (Expected March 2026)
- Google Data Analytics Professional Certificate
- Google Project Management Professional Certificate
- Google Digital Garage Certificate
- CCNA: Introduction to Networks

---

## License

This project is licensed under the MIT License.

---

*This project was developed as part of my portfolio for MSc applications in Data Science / AI / Cyber Security.*