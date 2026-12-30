"""
Streamlit Deployment for Decision Tree Models
Author: Kiro AI Assistant
Description: Web app for fraud detection and sales analysis prediction
"""

import json
import pickle
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

HERE = Path(__file__).resolve().parent

# Set page config
st.set_page_config(
    page_title="Decision Tree Analytics Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        background-color: #f8f9fa;
    }
    
    .main-header {
        font-size: 3.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #1f77b4 0%, #00d2ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 3rem;
        letter-spacing: -1px;
    }
    
    .sub-header {
        font-size: 1.8rem;
        font-weight: 600;
        color: #2d3436;
        margin: 2rem 0 1rem 0;
        border-bottom: 2px solid #e9ecef;
        padding-bottom: 10px;
    }
    
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 1rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border: 1px solid #e9ecef;
        transition: transform 0.2s ease-in-out, box-shadow 0.2s ease-in-out;
        margin-bottom: 1rem;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 15px rgba(0,0,0,0.1);
    }
    
    .metric-card h3 {
        color: #636e72;
        font-size: 0.9rem;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }
    
    .metric-card h2 {
        color: #2d3436;
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
    }
    
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #1f77b4 0%, #00d2ff 100%);
        color: white;
        font-weight: 600;
        border: none;
        padding: 0.75rem;
        border-radius: 0.5rem;
        transition: opacity 0.2s;
    }
    
    .stButton>button:hover {
        opacity: 0.9;
        color: white;
    }
    
    .sidebar .sidebar-content {
        background-color: #2d3436;
    }
    
    .prediction-container {
        padding: 2rem;
        background: white;
        border-radius: 1rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_fraud_model():
    """Load the fraud detection model"""
    try:
        with open(HERE / 'fraud_detection_model.pkl', 'rb') as f:
            model_data = pickle.load(f)
        return model_data
    except FileNotFoundError:
        st.error("Fraud detection model not found. Run: python run_analysis.py")
        return None

@st.cache_resource
def load_sales_model():
    """Load the sales analysis model"""
    try:
        with open(HERE / 'sales_analysis_model.pkl', 'rb') as f:
            model_data = pickle.load(f)
        return model_data
    except FileNotFoundError:
        st.error("Sales analysis model not found. Run: python run_analysis.py")
        return None

@st.cache_data
def load_data():
    """Load the datasets"""
    try:
        fraud_data = pd.read_csv(HERE / 'Fraud_check.csv')
        sales_data = pd.read_csv(HERE / 'Company_Data.csv')
        return fraud_data, sales_data
    except FileNotFoundError:
        st.error("Data files not found. Please ensure CSV files are in the same directory.")
        return None, None

@st.cache_data
def load_metrics():
    """Load the scores written by evaluate.py"""
    return json.loads((HERE / 'results' / 'metrics.json').read_text())

def percent(value):
    return f"{value * 100:.1f}%"

def fraud_prediction_page():
    """Fraud Detection Prediction Page"""
    st.markdown('<h2 class="sub-header">Fraud Detection Prediction</h2>', unsafe_allow_html=True)
    
    st.warning("Example only. Risky means a taxable income of 30,000 or less, and these "
               "other answers do not predict it: on unseen rows the tree does no better "
               "than guessing. Do not use it to judge anyone.")
    
    # Load model
    fraud_model_data = load_fraud_model()
    if fraud_model_data is None:
        st.stop()
    
    model = fraud_model_data['model']
    category_codes = fraud_model_data['category_codes']
    feature_names = fraud_model_data['feature_names']
    
    # Create input form
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Personal Information")
        undergrad = st.selectbox("Education Level", ["NO", "YES"], 
                                help="Is the person an undergraduate?")
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
        urban = st.selectbox("Urban Location", ["NO", "YES"], 
                           help="Does the person live in an urban area?")
    
    with col2:
        st.subheader("Work and City")
        city_population = st.number_input("City Population", min_value=0, max_value=500000, 
                                        value=100000, step=1000)
        work_experience = st.number_input("Work Experience (years)", min_value=0, max_value=50, 
                                        value=10, step=1)
    
    # Make prediction
    if st.button("Predict Risk Level", type="primary"):
        # Create input dataframe
        input_data = pd.DataFrame({
            'Undergrad': [undergrad],
            'Marital.Status': [marital_status],
            'City.Population': [city_population],
            'Work.Experience': [work_experience],
            'Urban': [urban]
        })
        
        # Encode categorical variables
        for col, codes in category_codes.items():
            input_data[col] = input_data[col].map(codes)
        
        # Make prediction
        prediction = model.predict(input_data[feature_names])[0]
        probability = model.predict_proba(input_data[feature_names])[0]
        
        # Display results
        st.markdown("---")
        st.subheader("Prediction Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f'<div class="metric-card">'
                       f'<h3>Risk Level</h3>'
                       f'<h2>{prediction}</h2></div>', unsafe_allow_html=True)
        
        with col2:
            if prediction == "Risky":
                confidence = probability[1] * 100  # Risky probability
            else:
                confidence = probability[0] * 100  # Good probability
            
            st.markdown(f'<div class="metric-card">'
                       f'<h3>Share of similar training rows</h3>'
                       f'<h2>{confidence:.1f}%</h2></div>', unsafe_allow_html=True)
        
        # Probability chart
        fig = go.Figure(data=[
            go.Bar(x=['Good', 'Risky'], y=probability, 
                  marker_color=['green', 'red'])
        ])
        fig.update_layout(title="Risk Probability", yaxis_title="Probability")
        st.plotly_chart(fig, width="stretch")

def sales_prediction_page():
    """Sales Analysis Prediction Page"""
    st.markdown('<h2 class="sub-header">Sales Category Prediction</h2>', unsafe_allow_html=True)
    
    # Load model
    sales_model_data = load_sales_model()
    if sales_model_data is None:
        st.stop()
    
    model = sales_model_data['model']
    category_codes = sales_model_data['category_codes']
    feature_names = sales_model_data['feature_names']
    
    # Create input form
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Product & Market Information")
        comp_price = st.number_input("Competitor Price ($)", min_value=1, max_value=300, 
                                   value=120, step=5)
        price = st.number_input("Our Price ($)", min_value=0, max_value=300, 
                              value=110, step=5)
        shelve_loc = st.selectbox("Shelf Location", ["Bad", "Medium", "Good"])
        urban = st.selectbox("Urban Market", ["No", "Yes"])
        us = st.selectbox("US Market", ["No", "Yes"])
    
    with col2:
        st.subheader("Demographics & Investment")
        income = st.number_input("Community Income ($000)", min_value=0, max_value=200, 
                               value=75, step=5)
        advertising = st.number_input("Advertising Budget ($000)", min_value=0, max_value=30, 
                                    value=10, step=1)
        population = st.number_input("Population (000)", min_value=0, max_value=600, 
                                   value=300, step=10)
        age = st.number_input("Average Age", min_value=20, max_value=90, 
                            value=45, step=1)
        education = st.number_input("Education Level", min_value=8, max_value=20, 
                                  value=14, step=1)
    
    # Make prediction
    if st.button("Predict Sales Category", type="primary"):
        # Create input dataframe
        input_data = pd.DataFrame({
            'CompPrice': [comp_price],
            'Income': [income],
            'Advertising': [advertising],
            'Population': [population],
            'Price': [price],
            'ShelveLoc': [shelve_loc],
            'Age': [age],
            'Education': [education],
            'Urban': [urban],
            'US': [us]
        })
        
        # Encode categorical variables
        for col, codes in category_codes.items():
            input_data[col] = input_data[col].map(codes)
        
        # Make prediction
        prediction = model.predict(input_data[feature_names])[0]
        probability = model.predict_proba(input_data[feature_names])[0]
        
        # Display results
        st.markdown("---")
        st.subheader("Prediction Results")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown(f'<div class="metric-card">'
                       f'<h3>Sales Category</h3>'
                       f'<h2>{prediction}</h2></div>', unsafe_allow_html=True)
        
        with col2:
            max_prob_idx = np.argmax(probability)
            confidence = probability[max_prob_idx] * 100
            st.markdown(f'<div class="metric-card">'
                       f'<h3>Share of similar training rows</h3>'
                       f'<h2>{confidence:.1f}%</h2></div>', unsafe_allow_html=True)
        
        with col3:
            price_ratio = (price / comp_price - 1) * 100
            comp_status = "Higher" if price_ratio > 0 else "Lower"
            st.markdown(f'<div class="metric-card">'
                       f'<h3>Price vs Competition</h3>'
                       f'<h2>{abs(price_ratio):.1f}% {comp_status}</h2></div>', unsafe_allow_html=True)
        
        # Probability chart
        categories = list(model.classes_)
        fig = go.Figure(data=[
            go.Bar(x=categories, y=probability, 
                  marker_color=['green', 'red', 'orange'])
        ])
        fig.update_layout(title="Sales Category Probability", yaxis_title="Probability")
        st.plotly_chart(fig, width="stretch")
        
        sales_scores = load_metrics()['sales']['cross_validated_accuracy']
        st.caption(
            f"In cross-validation the tree picks the right group for "
            f"{percent(sales_scores['decision_tree']['mean'])} of unseen stores. Always naming "
            f"the most common group scores {percent(sales_scores['baseline_most_common_class']['mean'])}. "
            "The stores are simulated, so this is not advice for a real shop."
        )

def analytics_dashboard():
    """Analytics Dashboard Page"""
    st.markdown('<h2 class="sub-header">Analytics Dashboard</h2>', unsafe_allow_html=True)
    
    # Load data
    fraud_data, sales_data = load_data()
    if fraud_data is None or sales_data is None:
        st.stop()
    
    # Create tabs for different analytics
    tab1, tab2, tab3 = st.tabs(["Sales Insights", "Fraud Insights", "Comparative Analysis"])
    
    with tab1:
        st.subheader("Sales Analysis Dashboard")
        
        # Sales distribution
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.histogram(sales_data, x='Sales', nbins=30, 
                             title="Sales Distribution")
            st.plotly_chart(fig, width="stretch")
        
        with col2:
            shelf_sales = sales_data.groupby('ShelveLoc')['Sales'].mean().reset_index()
            fig = px.bar(shelf_sales, x='ShelveLoc', y='Sales', 
                        title="Average Sales by Shelf Location")
            st.plotly_chart(fig, width="stretch")
        
        # Correlation analysis
        numeric_cols = sales_data.select_dtypes(include=[np.number]).columns
        corr_matrix = sales_data[numeric_cols].corr()
        
        fig = px.imshow(corr_matrix, title="Feature Correlation Matrix")
        st.plotly_chart(fig, width="stretch")
    
    with tab2:
        st.subheader("Fraud Detection Dashboard")
        
        # Create risk flag
        fraud_data['Risk_Flag'] = fraud_data['Taxable.Income'].apply(
            lambda x: 'Risky' if x <= 30000 else 'Good'
        )
        
        col1, col2 = st.columns(2)
        
        with col1:
            risk_counts = fraud_data['Risk_Flag'].value_counts()
            fig = px.pie(values=risk_counts.values, names=risk_counts.index, 
                        title="Risk Distribution")
            st.plotly_chart(fig, width="stretch")
        
        with col2:
            fig = px.box(fraud_data, x='Risk_Flag', y='Taxable.Income', 
                        title="Income Distribution by Risk Level")
            st.plotly_chart(fig, width="stretch")
        
        # Risk by demographics
        col1, col2 = st.columns(2)
        
        with col1:
            marital_risk = pd.crosstab(fraud_data['Marital.Status'], 
                                     fraud_data['Risk_Flag'], 
                                     normalize='index') * 100
            fig = px.bar(marital_risk.reset_index(), x='Marital.Status', 
                        y=['Good', 'Risky'], 
                        title="Risk by Marital Status (%)",
                        barmode='stack')
            st.plotly_chart(fig, width="stretch")
        
        with col2:
            fig = px.scatter(fraud_data, x='Work.Experience', y='Taxable.Income', 
                           color='Risk_Flag', title="Risk by Experience vs Income")
            st.plotly_chart(fig, width="stretch")
    
    with tab3:
        st.subheader("Model Performance Comparison")
        
        metrics = load_metrics()
        sales_cv = metrics['sales']['cross_validated_accuracy']
        fraud_cv = metrics['fraud']['cross_validated']
        metrics_data = pd.DataFrame({
            'Data': ['Sales', 'Sales', 'Sales', 'Fraud', 'Fraud'],
            'Model': ['Most common group', 'Decision tree', 'Logistic regression',
                      'Always Good', 'Decision tree'],
            'Accuracy': [sales_cv['baseline_most_common_class']['mean'],
                         sales_cv['decision_tree']['mean'],
                         sales_cv['logistic_regression']['mean'],
                         fraud_cv['baseline_always_good']['accuracy']['mean'],
                         fraud_cv['decision_tree']['accuracy']['mean']],
        })
        st.write("Mean accuracy on unseen rows, five folds repeated three times.")
        importance = pd.DataFrame([
            {'Feature': name, 'Accuracy lost': value['loss']}
            for name, value in metrics['sales']['shuffle_test_tree_accuracy'].items()
        ])
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.bar(metrics_data, x='Model', y='Accuracy', facet_col='Data',
                        title="Accuracy Against Simple Baselines")
            fig.update_xaxes(matches=None)
            st.plotly_chart(fig, width="stretch")
        
        with col2:
            fig = px.bar(importance, x='Feature', y='Accuracy lost',
                        title="Sales Tree: Accuracy Lost When a Column Is Shuffled")
            st.plotly_chart(fig, width="stretch")
        
        st.dataframe(metrics_data, width="stretch")

def main():
    """Main Streamlit application"""
    
    # Main header
    st.markdown('<h1 class="main-header">Decision Tree Analytics</h1>', 
                unsafe_allow_html=True)
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["Home", "Fraud Detection", "Sales Prediction", "Analytics Dashboard"]
    )
    
    # Add model info in sidebar
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Model Information")
    st.sidebar.info("""
    **Sales analysis:**
    - Predicts a sales group (High, Medium, Low)
    - 400 simulated stores, 10 features
    
    **Fraud example:**
    - Risky means income of 30,000 or less
    - 5 features, with income left out because the label is made from it
    """)
    
    # Page routing
    if page == "Home":
        st.markdown("""
        Two worked examples of decision trees on teaching data.
        
        ### Sales analysis
        What goes with high sales across 400 stores? The data is Carseats, a simulated
        data set from the ISLR textbook. Shelf position and price matter most.
        
        ### Fraud example
        A lesson in checking a score. The label is made from income, so a tree that sees
        income looks almost perfect. Without income it does no better than guessing.
        
        Scores below are the mean on unseen rows (cross-validation).
        """)
        
        metrics = load_metrics()
        sales_cv = metrics['sales']['cross_validated_accuracy']
        fraud_cv = metrics['fraud']['cross_validated']
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Sales tree accuracy", percent(sales_cv['decision_tree']['mean']))
        with col2:
            st.metric("Sales baseline", percent(sales_cv['baseline_most_common_class']['mean']))
        with col3:
            st.metric("Fraud tree accuracy", percent(fraud_cv['decision_tree']['accuracy']['mean']))
        with col4:
            st.metric("Fraud baseline", percent(fraud_cv['baseline_always_good']['accuracy']['mean']))
    
    elif page == "Fraud Detection":
        fraud_prediction_page()
    
    elif page == "Sales Prediction":
        sales_prediction_page()
    
    elif page == "Analytics Dashboard":
        analytics_dashboard()
    
if __name__ == "__main__":
    main()
