# 🌳 Decision Tree Analytics Platform

A comprehensive machine learning platform for **Fraud Detection** and **Sales Performance Analysis**. This project uses Decision Tree algorithms to provide actionable insights and real-time predictions through a premium Streamlit dashboard.

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.10 or higher
- (Optional but recommended) Virtual environment

### 2. Setup
Clone the repository and install dependencies:
```bash
# Create a virtual environment
python3 -m venv venv

# Activate and install
source venv/bin/activate  # On Linux/macOS
./venv/bin/pip install -r requirements.txt
```

### 3. Launch the Platform
Start the premium analytics dashboard:
```bash
./venv/bin/streamlit run streamlit_deployment.py
```

## 📊 Project Components

### 1. Fraud Detection Model
- **Goal**: Identify "Risky" vs "Good" customers based on taxable income.
- **Accuracy**: 99.4%
- **Key Features**: Taxable Income, Work Experience, Marital Status, Urban/Rural location.
- **Script**: `fraud_detection_decision_tree.py`

### 2. Sales Analysis Model
- **Goal**: Predict sales categories (High, Medium, Low) for product placements.
- **Key Insights**: Identified **Shelf Location** and **Price** as the most critical drivers of sales.
- **Script**: `sales_analysis_decision_tree.py`

### 3. Unified Pipeline
Run both analyses and generate all reports simultaneously:
```bash
./venv/bin/python run_analysis.py
```

## 📁 Visual Assets
All analyses generate high-resolution visualizations:
- `fraud_detection_eda.png`: Exploratory data analysis for fraud.
- `fraud_model_results.png`: Confusion matrix and feature importance for fraud.
- `sales_analysis_eda.png`: Market and pricing distribution analysis.
- `sales_model_results.png`: Sales performance metrics.
- `*.html`: Interactive 3D and dashboard visualizations.

## 🛠 Built With
- **Streamlit**: For the premium web interface.
- **Scikit-learn**: For Decision Tree modeling and evaluation.
- **Plotly & Seaborn**: For rich, interactive visualizations.
- **Pandas & Numpy**: For robust data processing.

---

