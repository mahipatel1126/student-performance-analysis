# Student Performance Analysis & Prediction

![Python](https://img.shields.io/badge/Python-3.8+-blue) ![Pandas](https://img.shields.io/badge/Pandas-✓-green) ![Scikit--learn](https://img.shields.io/badge/Scikit--learn-✓-orange) ![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

A complete data science project that analyses student academic performance and predicts final grades using machine learning.

---

## Project Overview

This project collects, cleans, and analyses a dataset of 1,000+ student records to uncover the factors that most influence academic performance. Two classification models are built and evaluated — Logistic Regression and Random Forest — to predict student grade categories (Fail / Pass / Merit / Distinction).

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.8+ | Core language |
| Pandas | Data loading, cleaning, preprocessing |
| NumPy | Numerical operations |
| Matplotlib / Seaborn | EDA visualizations & charts |
| Scikit-learn | ML models, cross-validation, metrics |
| Jupyter Notebook | Interactive analysis |

---

## Dataset Features

| Feature | Description |
|---|---|
| `study_hours` | Daily study hours (0–12) |
| `attendance_pct` | Attendance percentage (30–100%) |
| `previous_score` | Previous exam score (0–100) |
| `gender` | Student gender |
| `part_time_job` | Whether student has a part-time job |
| `extracurricular` | Participation in extracurricular activities |
| `grade` | Target: Fail / Pass / Merit / Distinction |

---

## Steps Performed

1. **Data Generation & Collection** — Realistic dataset of 1,000 records with 3% missing values
2. **Data Cleaning** — Median imputation for missing values, outlier handling
3. **Exploratory Data Analysis (EDA)** — Grade distribution, boxplots, correlation heatmap, gender analysis
4. **Feature Engineering** — Label encoding for categorical variables
5. **Model Building** — Logistic Regression and Random Forest classifier
6. **Evaluation** — Accuracy, 5-fold Cross-Validation, Confusion Matrix, Classification Report

---

## Results

| Model | Test Accuracy | CV Score (5-fold) |
|---|---|---|
| Logistic Regression | ~72% | ~71% |
| Random Forest | ~85% | ~84% |

**Key Finding:** Study hours and previous score are the strongest predictors of academic performance.

---

## How to Run

```bash
# Clone the repo
git clone https://github.com/mahipatel1126/student-performance-analysis.git
cd student-performance-analysis

# Install dependencies
pip install -r requirements.txt

# Run the Python script
python student_performance_analysis.py

# Or open the Jupyter Notebook
jupyter notebook Student_Performance_Analysis.ipynb
```

---

## Output Files

- `student_data.csv` — Generated dataset
- `eda_visualizations.png` — EDA charts
- `model_results.png` — Feature importance + confusion matrix

---

## Author

**Mahi Patel**
B.Tech Computer Engineering, CHARUSAT
GitHub: [mahipatel1126](https://github.com/mahipatel1126)
