"""
Complete Decision Tree Analysis Pipeline
Author: Kiro AI Assistant
Description: Execute both fraud detection and sales analysis models
"""

import sys
import os
from fraud_detection_decision_tree import FraudDetectionModel
from sales_analysis_decision_tree import SalesAnalysisModel

def main():
    """Run the complete analysis pipeline"""
    print("="*80)
    print("DECISION TREE ANALYSIS PIPELINE")
    print("="*80)
    
    choice = input("""
Choose analysis to run:
1. Fraud Detection Analysis
2. Sales Analysis  
3. Both Analyses
4. Exit

Enter your choice (1-4): """)
    
    if choice == "1":
        print("\n🔍 Running Fraud Detection Analysis...")
        run_fraud_analysis()
        
    elif choice == "2":
        print("\n📈 Running Sales Analysis...")
        run_sales_analysis()
        
    elif choice == "3":
        print("\n🚀 Running Both Analyses...")
        run_fraud_analysis()
        print("\n" + "="*50)
        run_sales_analysis()
        
    elif choice == "4":
        print("👋 Goodbye!")
        sys.exit()
        
    else:
        print("❌ Invalid choice. Please run again.")
        return

def run_fraud_analysis():
    """Execute fraud detection analysis"""
    try:
        # Initialize and run fraud detection model
        fraud_model = FraudDetectionModel()
        
        # Load and preprocess data
        df = fraud_model.load_and_preprocess_data()
        
        # Exploratory Data Analysis
        fraud_model.exploratory_data_analysis()
        
        # Prepare features
        X, y = fraud_model.prepare_features()
        
        # Build model
        model = fraud_model.build_model(X, y)
        
        # Evaluate model
        accuracy, predictions = fraud_model.evaluate_model()
        
        # Extract decision rules
        fraud_model.extract_decision_rules()
        
        # Save model
        fraud_model.save_model()
        
        print(f"\n✅ Fraud Detection Analysis Complete - Accuracy: {accuracy:.4f}")
        
    except Exception as e:
        print(f"❌ Error in fraud detection analysis: {str(e)}")

def run_sales_analysis():
    """Execute sales analysis"""
    try:
        # Initialize and run sales analysis model
        sales_model = SalesAnalysisModel()
        
        # Load and preprocess data
        df = sales_model.load_and_preprocess_data()
        
        # Exploratory Data Analysis
        sales_model.exploratory_data_analysis()
        
        # Prepare features
        X, y = sales_model.prepare_features()
        
        # Build model
        model = sales_model.build_model(X, y)
        
        # Evaluate model
        accuracy, predictions = sales_model.evaluate_model()
        
        # Extract decision rules
        sales_model.extract_decision_rules()
        
        # Save model
        sales_model.save_model()
        
        print(f"\n✅ Sales Analysis Complete - Accuracy: {accuracy:.4f}")
        
    except Exception as e:
        print(f"❌ Error in sales analysis: {str(e)}")

def launch_streamlit():
    """Launch the Streamlit web application"""
    print("\n🚀 Launching Streamlit Web Application...")
    print("The web app will open in your default browser.")
    print("If it doesn't open automatically, go to: http://localhost:8501")
    
    os.system("streamlit run streamlit_deployment.py")

if __name__ == "__main__":
    main()
    
    # Ask if user wants to launch Streamlit app
    launch_app = input(f"\n🌐 Would you like to launch the Streamlit web application? (y/n): ")
    if launch_app.lower() in ['y', 'yes']:
        launch_streamlit()
    else:
        print("You can launch the web app later by running: streamlit run streamlit_deployment.py")