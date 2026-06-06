# =============================================================
# Student Performance Analysis & Prediction
# Author: Mahi Patel
# Tools: Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn
# =============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ── 1. GENERATE DATASET ──────────────────────────────────────
def generate_dataset(n=1000):
    study_hours   = np.random.normal(5, 2, n).clip(0, 12)
    attendance    = np.random.normal(75, 15, n).clip(30, 100)
    prev_score    = np.random.normal(65, 15, n).clip(20, 100)
    gender        = np.random.choice(['Male', 'Female'], n)
    part_time_job = np.random.choice([0, 1], n, p=[0.7, 0.3])
    extracurricular = np.random.choice([0, 1], n, p=[0.5, 0.5])

    score = (
        study_hours * 3.5 +
        attendance  * 0.3 +
        prev_score  * 0.4 +
        np.random.normal(0, 5, n) -
        part_time_job * 5
    )
    grade = pd.cut(score, bins=[-np.inf, 50, 65, 80, np.inf],
                   labels=['Fail', 'Pass', 'Merit', 'Distinction'])

    df = pd.DataFrame({
        'study_hours': study_hours.round(1),
        'attendance_pct': attendance.round(1),
        'previous_score': prev_score.round(1),
        'gender': gender,
        'part_time_job': part_time_job,
        'extracurricular': extracurricular,
        'grade': grade
    })
    # Introduce 3% missing values for realism
    for col in ['study_hours', 'attendance_pct', 'previous_score']:
        df.loc[df.sample(frac=0.03).index, col] = np.nan
    return df

df = generate_dataset()
df.to_csv('student_data.csv', index=False)
print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

# ── 2. DATA CLEANING ─────────────────────────────────────────
print("\n--- Missing Values ---")
print(df.isnull().sum())

df['study_hours'].fillna(df['study_hours'].median(), inplace=True)
df['attendance_pct'].fillna(df['attendance_pct'].median(), inplace=True)
df['previous_score'].fillna(df['previous_score'].median(), inplace=True)
df.dropna(subset=['grade'], inplace=True)

print("\nAfter cleaning — missing values:", df.isnull().sum().sum())

# ── 3. EDA ───────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Student Performance — Exploratory Data Analysis', fontsize=16, fontweight='bold')

# Grade distribution
grade_counts = df['grade'].value_counts()
axes[0,0].bar(grade_counts.index, grade_counts.values, color=['#e74c3c','#f39c12','#3498db','#2ecc71'])
axes[0,0].set_title('Grade Distribution')
axes[0,0].set_xlabel('Grade')
axes[0,0].set_ylabel('Count')

# Study hours vs grade
df.boxplot(column='study_hours', by='grade', ax=axes[0,1])
axes[0,1].set_title('Study Hours by Grade')
axes[0,1].set_xlabel('Grade')
axes[0,1].set_ylabel('Study Hours / Day')
plt.sca(axes[0,1])
plt.title('Study Hours by Grade')

# Attendance vs grade
df.boxplot(column='attendance_pct', by='grade', ax=axes[0,2])
axes[0,2].set_title('Attendance % by Grade')
axes[0,2].set_xlabel('Grade')
plt.sca(axes[0,2])
plt.title('Attendance % by Grade')

# Correlation heatmap
numeric_cols = ['study_hours', 'attendance_pct', 'previous_score', 'part_time_job', 'extracurricular']
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=axes[1,0])
axes[1,0].set_title('Feature Correlation Heatmap')

# Study hours distribution
axes[1,1].hist(df['study_hours'], bins=25, color='#3498db', edgecolor='white')
axes[1,1].set_title('Study Hours Distribution')
axes[1,1].set_xlabel('Hours / Day')
axes[1,1].set_ylabel('Frequency')

# Gender vs grade
gender_grade = df.groupby(['gender','grade']).size().unstack(fill_value=0)
gender_grade.plot(kind='bar', ax=axes[1,2], colormap='Set2')
axes[1,2].set_title('Grade by Gender')
axes[1,2].set_xlabel('Gender')
axes[1,2].tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.savefig('eda_visualizations.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nEDA chart saved: eda_visualizations.png")

# ── 4. MODEL BUILDING ────────────────────────────────────────
le = LabelEncoder()
df['gender_enc'] = le.fit_transform(df['gender'])
df['grade_enc']  = LabelEncoder().fit_transform(df['grade'])

# Final safety: drop any remaining NaNs before model
df.dropna(subset=['study_hours','attendance_pct','previous_score'], inplace=True)

features = ['study_hours', 'attendance_pct', 'previous_score',
            'gender_enc', 'part_time_job', 'extracurricular']
X = df[features]
y = df['grade_enc']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Logistic Regression
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_acc  = accuracy_score(y_test, lr_pred)
lr_cv   = cross_val_score(lr, X, y, cv=5).mean()

# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_acc  = accuracy_score(y_test, rf_pred)
rf_cv   = cross_val_score(rf, X, y, cv=5).mean()

print("\n=== MODEL RESULTS ===")
print(f"Logistic Regression — Accuracy: {lr_acc:.2%}  |  CV Score: {lr_cv:.2%}")
print(f"Random Forest       — Accuracy: {rf_acc:.2%}  |  CV Score: {rf_cv:.2%}")
print("\nRandom Forest Classification Report:")
print(classification_report(y_test, rf_pred, target_names=['Distinction','Fail','Merit','Pass']))

# Feature importance
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
importances = pd.Series(rf.feature_importances_, index=features).sort_values()
importances.plot(kind='barh', ax=axes[0], color='#2ecc71')
axes[0].set_title('Random Forest — Feature Importance')

cm = confusion_matrix(y_test, rf_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
            xticklabels=['Distinction','Fail','Merit','Pass'],
            yticklabels=['Distinction','Fail','Merit','Pass'])
axes[1].set_title('Confusion Matrix — Random Forest')
axes[1].set_xlabel('Predicted')
axes[1].set_ylabel('Actual')

plt.tight_layout()
plt.savefig('model_results.png', dpi=150, bbox_inches='tight')
plt.close()
print("Model results chart saved: model_results.png")
print("\nDone! Run the Jupyter notebook for interactive exploration.")
