# Decision Tree Learning Guide

Notes on how decision trees work, using the two examples in this repo. The scores of the actual models are in the [README](README.md). Small tables and numbers below marked as examples are made up to explain an idea.

## Table of Contents
1. [Theory & Concepts](#theory--concepts)
2. [Mathematical Foundation](#mathematical-foundation)
3. [Technical Implementation](#technical-implementation)
4. [Code Structure Breakdown](#code-structure-breakdown)
5. [Step-by-Step Walkthrough](#step-by-step-walkthrough)
6. [What the Two Examples Show](#what-the-two-examples-show)
7. [Advanced Topics](#advanced-topics)
8. [Troubleshooting Guide](#troubleshooting-guide)

---

## Theory & Concepts

### What is a Decision Tree?

A decision tree is like a **flowchart that makes decisions** by asking yes/no questions. Think of it like a doctor diagnosing a patient:

```
Patient has fever?
├─ YES → Check temperature
│   ├─ > 102°F → Serious condition
│   └─ ≤ 102°F → Monitor condition
└─ NO → Check other symptoms
```

### How Does It Work in Machine Learning?

**The Goal:** Learn patterns from historical data to predict future outcomes.

**The Process:**
1. **Look at past examples** (training data)
2. **Find the best questions** to split data
3. **Create rules** that separate different outcomes
4. **Use rules** to predict new cases

### A Trap: the Fraud Example

**The label is a rule:** if income is 30,000 or less the person is "Risky", else "Good".

**Example data (made up):**
| Person | Income | Work experience | Risk |
|--------|--------|-----------------|------|
| A      | 25,000 | 5               | Risky|
| B      | 45,000 | 12              | Good |
| C      | 15,000 | 1               | Risky|
| D      | 80,000 | 20              | Good |

A tree that is given income learns only this:
```
Income <= 30,000?
├─ YES → RISKY
└─ NO → GOOD
```

It scores close to 100%, but it has learned nothing. It has copied the rule that made the label. This is called **target leakage**. An earlier version of this project reported 99.4% for that reason.

The fix is to leave income out and ask whether the other columns predict the label. In this data they do not: the tree does no better than guessing.

---

## Mathematical Foundation

### 1. Entropy - Measuring "Messiness"

**Entropy** tells us how mixed up our data is:
- **Entropy = 0**: All data points belong to the same class (perfect)
- **Entropy = 1**: Data is completely mixed (messy)

**Formula:**
```
Entropy(S) = -Σ p(i) × log₂(p(i))
```

**Example:**
- 4 Risky, 4 Good people → Entropy = 1.0 (very messy)
- 8 Risky, 0 Good people → Entropy = 0.0 (perfect)
- 6 Risky, 2 Good people → Entropy = 0.81 (somewhat messy)

### 2. Information Gain - Finding the Best Split

**Information Gain** measures how much a question improves our prediction:

**Formula:**
```
Information Gain = Original Entropy - Weighted Average of Split Entropies
```

**Example:**
```
Original data: 4 Risky, 4 Good → Entropy = 1.0

After asking "Income ≤ $30K?":
- Left branch: 4 Risky, 0 Good → Entropy = 0.0
- Right branch: 0 Risky, 4 Good → Entropy = 0.0

Information Gain = 1.0 - (4/8 × 0.0 + 4/8 × 0.0) = 1.0 (Perfect split!)
```

### 3. Algorithm Steps

```
1. Start with all data at root
2. For each possible question:
   a. Split data based on question
   b. Calculate Information Gain
3. Pick question with highest Information Gain
4. Create branches for each answer
5. Repeat for each branch until stopping criteria:
   - All samples have same class
   - Maximum depth reached
   - Minimum samples per node reached
```

---

## Technical Implementation

### Code Architecture

Each model is a class with one method per step:

```python
class FraudDetectionModel:
    def __init__(self):                    # Initialize
    def load_and_preprocess_data(self):    # Load & clean data
    def exploratory_data_analysis(self):   # Understand data
    def prepare_features(self):            # Prepare for ML
    def build_model(self):                 # Train the tree
    def evaluate_model(self):              # Test performance
    def save_model(self):                  # Save for later use
```

### Libraries Used

| Library | Purpose | Example Usage |
|---------|---------|---------------|
| **pandas** | Data manipulation | `pd.read_csv()`, data filtering |
| **numpy** | Numerical operations | Array operations, math functions |
| **scikit-learn** | Machine learning | `DecisionTreeClassifier()` |
| **matplotlib** | Static visualizations | Bar charts, histograms |
| **seaborn** | Statistical plots | Correlation heatmaps, box plots |
| **plotly** | Interactive charts | 3D plots, dashboards |
| **streamlit** | Web applications | User interfaces, deployment |

---

## Code Structure Breakdown

### 1. Data Preprocessing

**Problem:** Raw data isn't ready for machine learning.

**Solution:** Clean and transform the data.

```python
# Step 1: Load data
df = pd.read_csv('Fraud_check.csv')

# Step 2: Create target variable
df['Risk_Flag'] = df['Taxable.Income'].apply(
    lambda x: 'Risky' if x <= 30000 else 'Good'
)

# Before: [25000, 45000, 15000, 80000]
# After:  ['Risky', 'Good', 'Risky', 'Good']
```

### 2. Feature Engineering

**Problem:** Machine learning only understands numbers, not text.

**Solution:** Give each category a number. When the categories have an order, such as shelf position, the numbers follow it.

```python
category_codes = {
    'ShelveLoc': {'Bad': 0, 'Medium': 1, 'Good': 2},   # has an order
    'Urban': {'No': 0, 'Yes': 1},
}
for col, codes in category_codes.items():
    X[col] = X[col].map(codes)
```

The codes are saved with the model, so new rows are encoded the same way.

### 3. Train/Test Split

**Why Split Data?**
- **Training Set (70%)**: Model learns from this
- **Test Set (30%)**: Model has never seen this

One split can be lucky or unlucky. `evaluate.py` also uses cross-validation, which repeats the split 15 times and averages the scores.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.3,      # 30% for testing
    random_state=42,    # Same split every time
    stratify=y          # Keep same ratio of classes
)
```

**Visual Representation:**
```
Original Data: [██████████] 100%
               ↓
Training: [███████] 70%    Testing: [███] 30%
```

### 4. Hyperparameter Tuning

**What are Hyperparameters?**
Settings that control how the model learns (like knobs on a machine).

```python
param_grid = {
    'criterion': ['entropy', 'gini'],           # How to measure splits
    'max_depth': [3, 5, 7, 10, None],         # How deep the tree
    'min_samples_split': [2, 5, 10],          # Min samples to split
    'min_samples_leaf': [1, 2, 4]             # Min samples in leaf
}
```

**Grid Search Process:**
1. Try **all combinations** of parameters
2. Use **cross-validation** to test each
3. Pick the **best performing** combination

### 5. Model Evaluation

**Key Metrics:**

| Metric | What It Means | Formula |
|--------|---------------|---------|
| **Accuracy** | % of correct predictions | (Correct Predictions) / (Total Predictions) |
| **Precision** | Of predicted "Risky", how many were actually risky? | True Positives / (True + False Positives) |
| **Recall** | Of actual risky people, how many did we catch? | True Positives / (True Positives + False Negatives) |
| **F1-Score** | Balance between precision and recall | 2 × (Precision × Recall) / (Precision + Recall) |

**Always compare with a baseline.** In the fraud data 79% of people are Good, so always answering Good is already 79% accurate.

**Confusion Matrix Example (made-up numbers):**
```
                Predicted
              Good  Risky
Actual Good    85    10     ← 85 correctly identified as Good
       Risky    5    90     ← 90 correctly identified as Risky
```

**Accuracy = (85 + 90) / (85 + 10 + 5 + 90) = 92.1%**

---

## Step-by-Step Walkthrough

### Phase 1: Data Understanding
```python
# 1. Load data
fraud_model = FraudDetectionModel()
df = fraud_model.load_and_preprocess_data()

# 2. Explore data
fraud_model.exploratory_data_analysis()
```

**What happens:**
- Data loaded from CSV
- Target variable created (Risk_Flag)
- Statistical summaries generated
- Visualizations created to understand patterns

### Phase 2: Feature Preparation
```python
# 3. Prepare features
X, y = fraud_model.prepare_features()
```

**What happens:**
- Categorical variables encoded to numbers
- Features selected for training
- Data cleaned and validated

### Phase 3: Model Training
```python
# 4. Train model
model = fraud_model.build_model(X, y)
```

**What happens:**
- Data split into train/test sets
- Grid search tries different parameter combinations
- Best model selected based on cross-validation
- Final model trained on full training set

### Phase 4: Evaluation & Deployment
```python
# 5. Evaluate performance
accuracy, predictions = fraud_model.evaluate_model()

# 6. Save for deployment
fraud_model.save_model()
```

**What happens:**
- Model tested on unseen data
- Performance metrics calculated
- Visualizations created
- Model saved for the web app

---

## What the Two Examples Show

### Sales

Shuffling one column in stores the model has not seen shows how much it relies on that column. For the tree, averaged over 15 folds:

| Column | Accuracy lost when shuffled |
|--------|-----------------------------|
| Shelf position | 0.130 |
| Price | 0.095 |
| Competitor price | 0.035 |
| Advertising | 0.034 |
| Age | 0.017 |

A linear model predicts these stores much better, and for it price comes first. So shelf position and price are the top two, but their order depends on the model. The stores are simulated, and a link is not proof of cause.

### Fraud

Without income the tree is no better than guessing. A real fraud model would need a label that comes from real outcomes, such as loans that were not repaid.

---

## Advanced Topics

### 1. Preventing Overfitting

**Problem:** Model memorizes training data but fails on new data.

**Solutions:**
```python
# Limit tree depth
max_depth=5

# Require minimum samples to split
min_samples_split=10

# Require minimum samples in each leaf
min_samples_leaf=5

# Use cross-validation
cv_scores = cross_val_score(model, X, y, cv=5)
```

**What it looks like (example numbers):**
```
Training Accuracy: 98%  ← Too high (memorizing)
Test Accuracy: 75%     ← Much lower (overfitting)
```

### 2. Feature Importance Analysis

**Understanding What Matters:**
```python
from sklearn.inspection import permutation_importance
result = permutation_importance(model, X_test, y_test, n_repeats=200)
# result.importances_mean: accuracy lost when each column is shuffled
```

The built-in `feature_importances_` is measured on the training rows and can favour columns with many different values, so this project reports the shuffled version on held-out rows.

### 3. Ensemble Methods (Next Level)

**Random Forest:** Multiple trees voting together
```python
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(n_estimators=100)
```

**Benefits:**
- Often more accurate than a single tree
- More robust to overfitting
- Better generalization

---

## Troubleshooting Guide

### Common Issues & Solutions

**1. Low Accuracy (<70%)**
```
Possible Causes:
- Insufficient data
- Poor feature selection
- Wrong algorithm choice
- Data quality issues

Solutions:
- Collect more data
- Engineer better features
- Try ensemble methods
- Clean data more thoroughly
```

**2. Overfitting (Train >> Test accuracy)**
```
Solutions:
- Reduce max_depth
- Increase min_samples_split
- Use cross-validation
- Collect more data
```

**3. Underfitting (Both accuracies low)**
```
Solutions:
- Increase max_depth
- Reduce min_samples_split
- Add more features
- Try different algorithm
```

**4. Imbalanced Classes**
```
Problem: 95% Good, 5% Risky
Solution: 
- Use class_weight='balanced'
- Collect more minority examples
- Use SMOTE for synthetic samples
```

### Deployment Issues

**1. Model File Not Found**
```python
# Check file exists
import os
if os.path.exists('fraud_detection_model.pkl'):
    print("Model found!")
else:
    print("Train model first!")
```

**2. Encoding Errors**
```python
# Ensure same encodings
for col, codes in category_codes.items():
    new_data[col] = new_data[col].map(codes)
```

**3. Streamlit Performance**
```python
# Use caching for expensive operations
@st.cache_resource
def load_model():
    return pickle.load(open('model.pkl', 'rb'))
```

---

## Quick Reference

### Key Formulas
```
Entropy = -Σ p(i) × log₂(p(i))
Information Gain = Original_Entropy - Weighted_Average_Entropy
Accuracy = Correct_Predictions / Total_Predictions
Precision = True_Positives / (True_Positives + False_Positives)
Recall = True_Positives / (True_Positives + False_Negatives)
```

### Essential Commands
```bash
# Install dependencies
pip install -r requirements.txt

# Run analysis
python run_analysis.py

# Launch web app
streamlit run streamlit_deployment.py
```

### Key Parameters
```python
DecisionTreeClassifier(
    criterion='entropy',        # or 'gini'
    max_depth=5,               # Prevent overfitting
    min_samples_split=10,      # Min samples to split
    min_samples_leaf=5,        # Min samples in leaf
    random_state=42            # Reproducible results
)
```

---

## Next Steps for Learning

### Beginner Level
1. **Practice with simple datasets** (Iris, Titanic)
2. **Master pandas basics** (filtering, grouping, merging)
3. **Understand evaluation metrics** (accuracy, precision, recall)
4. **Learn data visualization** (matplotlib, seaborn)

### Intermediate Level  
1. **Feature engineering** techniques
2. **Cross-validation** strategies  
3. **Ensemble methods** (Random Forest, XGBoost)
4. **Model interpretation** (SHAP, LIME)

### Advanced Level
1. **Deep learning** with neural networks
2. **Time series** forecasting
3. **Natural language processing**
4. **Computer vision** applications

### Business Skills
1. **Problem definition** (translating business to ML)
2. **Communication** (explaining to non-technical audience)
3. **A/B testing** and experimentation
4. **MLOps** and production deployment
