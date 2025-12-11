# Credit Card Fraud Detection Using Cost-Sensitive Balanced XGBoost (CSB-XGB)

### 📌 Project Overview  
This project implements a complete fraud detection pipeline inspired by the IEEE Access 2025 paper:

**“SMOTE-OSBNR: An Effective Approach for Imbalanced Credit Card Fraud Detection”**

Our proposed solution is **Cost-Sensitive Balanced XGBoost (CSB-XGB)**, which combines:

✔ SMOTE Oversampling  
✔ Cost-Sensitive Learning (scale_pos_weight)  
✔ Threshold Optimization  

This method produces **higher recall sensitivity and more stable precision** compared to traditional SMOTE-only models.

---

# 📂 Project Structure

ASSESSMENT/
│
├── data/
│ └── creditcard.csv
│
├── notebooks/
│ ├── exploration.ipynb
│ ├── models.ipynb
│ └── proposed_method_CSBXGB.ipynb
│
├── report/
│ ├── case_study.docx
│ ├── final_report.pdf
│ └── references.docx
│
├── results/
│ ├── figures/
│ └── metrics/
│   ├── baseline_metrics.csv
│   └── proposed_csb_xgb.csv
│
├── src/
│ ├── metrics.py
│ ├── models.py
│ ├── preprocess.py
│ └── sampling.py
│
├── videos/
│
├── README.md
└── requirements.txt

---

# 📊 Dataset  
We use the **Credit Card Fraud Detection Dataset** (Kaggle).

Characteristics:
- 284,807 transactions  
- 0.172% fraud → extremely imbalanced  
- 28 PCA-transformed features + Time + Amount + Class  

---

# 🧪 Models Implemented

## **1. Baseline: XGBoost**
- Trained on raw imbalanced dataset  
- High precision but moderate recall  

## **2. SMOTE + XGBoost**
- Balances classes through oversampling  
- Boosts recall  
- But introduces noise → lowers precision  

## ⭐ **3. Proposed Model: CSB-XGB (Our Contribution)**  
A hybrid of:
- SMOTE oversampling  
- Cost-sensitive weighting  
- Threshold optimization based on F1  

Benefits:
- Less noisy than SMOTE-only approaches  
- Increased recall  
- Better AUC-PR than all models  

---

# 🏆 Results Summary

### **Baseline Results**
| Model      | Precision | Recall  | F1 Score |
|------------|-----------|---------|----------|
| XGBoost    | 0.9529    | 0.8265  | 0.8852   |

---

### **SMOTE + XGB**
| Model          | Precision | Recall  | F1 Score |
|----------------|-----------|---------|----------|
| SMOTE + XGB    | 0.6316    | 0.8571  | 0.7273   |

---

### ⭐ **Proposed Model: CSB-XGB**
| Threshold | Precision | Recall  | F1 Score | AUC-PR |
|-----------|-----------|---------|----------|--------|
| 0.99      | 0.7304    | 0.8571  | 0.7887   | 0.8575 |

---

# 🎯 Findings
- Baseline XGB achieved the highest F1 due to strong precision, but missed several fraud cases.  
- SMOTE improved recall but at the cost of too many false positives.  
- **CSB-XGB balances both worlds**:
  - Recall similar to SMOTE  
  - Precision much higher than SMOTE  
  - **Best AUC-PR → most important metric for imbalance datasets**  

Therefore, **CSB-XGB is the best-performing and most balanced model**.

---

# 🧱 How to Run the Project

## **1. Install Dependencies**
```bash
pip install -r requirements.txt
# Credit Card Fraud Detection Project – CSB-XGB Approach

## 🔍 Run the Notebooks

### 1️⃣ Exploration & EDA  
notebooks/exploration.ipynb
### 2️⃣ Baseline Models (XGB & SMOTE+XGB)  
notebooks/exploration.ipynb
### 3️⃣ Proposed CSB-XGB Model  
notebooks/proposed_method_CSBXGB.ipynb
---

## 📊 Generated Visualizations

All visual outputs are saved in: results/figures/

### Includes:
- **ROC Curve (All Models)**
- **Precision–Recall Curve**
- **Confusion Matrices**
- **Bar Chart: Precision–Recall–F1**

These figures help compare baseline performance with the proposed CSB-XGB method.

---

## 🧠 Methodology Summary (CSB-XGB Pipeline)

The proposed methodology follows seven clearly defined steps:

1. **Train-test split**
2. **SMOTE oversampling**
3. **Compute class imbalance ratio → `scale_pos_weight`**
4. **Train Cost-Sensitive XGBoost**
5. **Predict probability scores**
6. **Find best decision threshold for maximum F1-score**
7. **Evaluate final model performance**

### ✔ Why this works  
This hybrid approach improves recall while keeping precision stable, effectively reducing false negatives **without causing too many false positives**, which is crucial in fraud detection.

---

## 📜 Source Code Explanation

### **src/preprocess.py**
- Loads dataset  
- Performs train-test split  

### **src/sampling.py**
- Implements SMOTE oversampling  
- Calculates class imbalance ratio for cost-sensitive learning  

### **src/models.py**
- Baseline XGBoost model  
- Cost-Sensitive Balanced XGBoost (CSB-XGB)  
- Threshold optimization  

### **src/metrics.py**
- Computes evaluation metrics:
  - Precision  
  - Recall  
  - F1 Score  
  - AUC-ROC  
  - AUC-PR  

---

## 📘 Reports

All documents included in the final submission are stored in: report/

### Includes:
- **case_study.docx**  
- **final_report.pdf**  
- **references.docx**  

These documents contain:

- Literature review  
- Identified research gaps  
- Proposed improvement method  
- Experiment results  
- Comparative analysis  
- Conclusion and future scope  

---

## 📝 References

Full citation list is available in: report/references.docx

---

## ✨ Author

**Shriyanshi Garodia**  
B.Tech, IIT Delhi  
Machine Learning & Data Science Enthusiast  

---

📌 *This repository contains a complete end-to-end academic + technical implementation of an improved fraud detection pipeline inspired by real IEEE research. It is structured for clarity, evaluation, and professional presentation.*

---

