"""
Fraud Detection using Decision Tree
Author: Kiro AI Assistant
Description: Build a decision tree model to classify individuals as "Risky" or "Good"

"Risky" means a taxable income of 30,000 or less. Because the label is made from
income, income must not be a model input: a tree that sees it only repeats the
rule. This script asks whether the other columns can predict the label.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pickle
from pathlib import Path

HERE = Path(__file__).resolve().parent

class FraudDetectionModel:
    # Tree settings tried during tuning
    param_grid = {
        'criterion': ['entropy', 'gini'],
        'max_depth': [3, 5, 7, 10, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    # Only one row in five is Risky, so plain accuracy would reward
    # a model that always answers Good
    scoring = 'balanced_accuracy'
    category_codes = {
        'Undergrad': {'NO': 0, 'YES': 1},
        'Marital.Status': {'Divorced': 0, 'Married': 1, 'Single': 2},
        'Urban': {'NO': 0, 'YES': 1}
    }
    colors = {'Good': 'lightblue', 'Risky': 'lightcoral'}

    def __init__(self):
        self.model = None
        self.feature_names = []
        
    def load_and_preprocess_data(self, file_path='Fraud_check.csv'):
        """Load and preprocess the fraud detection dataset"""
        print("Loading and preprocessing data...")
        
        # Load data
        self.df = pd.read_csv(HERE / file_path)
        
        # Create target variable based on problem statement
        self.df['Risk_Flag'] = self.df['Taxable.Income'].apply(
            lambda x: 'Risky' if x <= 30000 else 'Good'
        )
        
        print(f"Dataset shape: {self.df.shape}")
        print(f"Risk distribution:\n{self.df['Risk_Flag'].value_counts()}")
        
        return self.df
    
    def exploratory_data_analysis(self):
        """Perform EDA"""
        print("\n" + "="*50)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*50)
        
        # Basic statistics
        print("\nDataset Info:")
        self.df.info()
        
        print("\nDescriptive Statistics:")
        print(self.df.describe())
        
        # Risk distribution analysis
        risk_counts = self.df['Risk_Flag'].value_counts()
        risk_pct = self.df['Risk_Flag'].value_counts(normalize=True) * 100
        
        print(f"\nRisk Distribution:")
        print(f"Good: {risk_counts['Good']} ({risk_pct['Good']:.1f}%)")
        print(f"Risky: {risk_counts['Risky']} ({risk_pct['Risky']:.1f}%)")
        
        # Visualizations
        self.create_eda_visualizations()
        
    def create_eda_visualizations(self):
        """Create visualizations"""
        
        # Set up the plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Fraud Detection - Exploratory Data Analysis', fontsize=16, fontweight='bold')
        
        # 1. Risk Flag Distribution
        risk_counts = self.df['Risk_Flag'].value_counts()
        axes[0,0].pie(risk_counts.values, labels=risk_counts.index, autopct='%1.1f%%',
                     colors=[self.colors[c] for c in risk_counts.index])
        axes[0,0].set_title('Risk Flag Distribution')
        
        # 2. Taxable Income Distribution by Risk
        sns.boxplot(data=self.df, x='Risk_Flag', y='Taxable.Income', ax=axes[0,1])
        axes[0,1].set_title('Taxable Income by Risk Flag')
        axes[0,1].axhline(y=30000, color='red', linestyle='--', label='Threshold (30K)')
        axes[0,1].legend()
        
        # 3. Work Experience vs Risk
        sns.boxplot(data=self.df, x='Risk_Flag', y='Work.Experience', ax=axes[0,2])
        axes[0,2].set_title('Work Experience by Risk Flag')
        
        # 4. Marital Status vs Risk
        marital_risk = pd.crosstab(self.df['Marital.Status'], self.df['Risk_Flag'], normalize='index') * 100
        marital_risk.plot(kind='bar', ax=axes[1,0], rot=45)
        axes[1,0].set_title('Risk by Marital Status (%)')
        axes[1,0].legend(title='Risk Flag')
        
        # 5. Urban vs Risk
        urban_risk = pd.crosstab(self.df['Urban'], self.df['Risk_Flag'], normalize='index') * 100
        urban_risk.plot(kind='bar', ax=axes[1,1], rot=0)
        axes[1,1].set_title('Risk by Urban Location (%)')
        axes[1,1].legend(title='Risk Flag')
        
        # 6. Undergrad vs Risk
        undergrad_risk = pd.crosstab(self.df['Undergrad'], self.df['Risk_Flag'], normalize='index') * 100
        undergrad_risk.plot(kind='bar', ax=axes[1,2], rot=0)
        axes[1,2].set_title('Risk by Education Level (%)')
        axes[1,2].legend(title='Risk Flag')
        
        plt.tight_layout()
        plt.savefig(HERE / 'fraud_detection_eda.png', dpi=120, bbox_inches='tight')
        plt.close(fig)
        
        # Interactive Plotly visualization
        self.create_interactive_plots()
    
    def create_interactive_plots(self):
        """Create interactive Plotly visualizations"""
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Taxable Income Distribution', 'Work Experience vs City Population', 
                           'Risky Share by Group (%)', 'Feature Correlation'],
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # 1. Taxable Income Distribution
        for risk in ['Good', 'Risky']:
            data = self.df[self.df['Risk_Flag'] == risk]['Taxable.Income']
            fig.add_trace(
                go.Histogram(x=data, name=f'{risk}', opacity=0.7, nbinsx=30),
                row=1, col=1
            )
        
        # 2. Scatter plot: Work Experience vs City Population
        fig.add_trace(
            go.Scatter(
                x=self.df['Work.Experience'], 
                y=self.df['City.Population'],
                mode='markers',
                marker=dict(
                    color=self.df['Risk_Flag'].map({'Good': 1, 'Risky': 0}),
                    colorscale='RdYlBu'
                ),
                text=self.df['Risk_Flag'],
                name='Risk Distribution'
            ),
            row=1, col=2
        )
        
        # Share of risky people by marital status and by urban or rural home
        for col in ['Marital.Status', 'Urban']:
            share = self.df.groupby(col)['Risk_Flag'].apply(lambda s: (s == 'Risky').mean() * 100)
            fig.add_trace(
                go.Bar(x=[f'{col}: {v}' for v in share.index], y=share.values, name=f'Risky % by {col}'),
                row=2, col=1
            )
        
        # Correlation of the numeric columns
        corr = self.df[['Taxable.Income', 'City.Population', 'Work.Experience']].corr()
        fig.add_trace(
            go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, colorscale='RdBu',
                       zmin=-1, zmax=1, showscale=False, texttemplate='%{z:.2f}'),
            row=2, col=2
        )
        
        fig.update_layout(height=800, showlegend=False, title_text="Fraud Detection - Interactive Analysis (teaching data)")
        fig.write_html(HERE / 'fraud_detection_interactive.html', include_plotlyjs='cdn', div_id='chart')
        
    def prepare_features(self):
        """Prepare features for model training"""
        print("\nPreparing features for model training...")
        
        # Taxable.Income is left out on purpose: the label is made from it
        feature_columns = ['Undergrad', 'Marital.Status', 'City.Population',
                           'Work.Experience', 'Urban']
        
        X = self.df[feature_columns].copy()
        y = self.df['Risk_Flag']
        
        # Encode categorical variables
        for col, codes in self.category_codes.items():
            X[col] = X[col].map(codes)
        
        self.feature_names = feature_columns
        
        print(f"Features prepared: {feature_columns}")
        print(f"Feature matrix shape: {X.shape}")
        
        return X, y
    
    def build_model(self, X, y):
        """Build and train the decision tree model"""
        print("\n" + "="*50)
        print("MODEL BUILDING")
        print("="*50)
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        print(f"Training set size: {X_train.shape[0]}")
        print(f"Test set size: {X_test.shape[0]}")
        
        # Hyperparameter tuning with GridSearchCV
        dt = DecisionTreeClassifier(random_state=42)
        grid_search = GridSearchCV(dt, self.param_grid, cv=5, scoring=self.scoring, n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        # Best model
        self.model = grid_search.best_estimator_
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best cross-validation balanced accuracy: {grid_search.best_score_:.4f}")
        
        # Store train/test data for evaluation
        self.X_train, self.X_test = X_train, X_test
        self.y_train, self.y_test = y_train, y_test
        
        return self.model
    
    def evaluate_model(self):
        """Evaluate the trained model"""
        print("\n" + "="*50)
        print("MODEL EVALUATION")
        print("="*50)
        
        # Predictions
        y_train_pred = self.model.predict(self.X_train)
        y_test_pred = self.model.predict(self.X_test)
        
        # Accuracy scores
        train_accuracy = accuracy_score(self.y_train, y_train_pred)
        test_accuracy = accuracy_score(self.y_test, y_test_pred)
        
        print(f"Training Accuracy: {train_accuracy:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, self.X_train, self.y_train, cv=5)
        print(f"Cross-validation Scores: {cv_scores}")
        print(f"Mean CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Classification Report
        print(f"\nClassification Report (Test Set):")
        print(classification_report(self.y_test, y_test_pred))
        
        # Confusion Matrix
        cm = confusion_matrix(self.y_test, y_test_pred)
        print(f"\nConfusion Matrix:")
        print(cm)
        
        # Visualize results
        self.visualize_results(y_test_pred, cm)
        
        return test_accuracy, y_test_pred
    
    def visualize_results(self, y_pred, cm):
        """Create visualization of model results"""
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Decision Tree Model Results', fontsize=16, fontweight='bold')
        
        # 1. Confusion Matrix
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Good', 'Risky'], yticklabels=['Good', 'Risky'], ax=axes[0,0])
        axes[0,0].set_title('Confusion Matrix')
        axes[0,0].set_xlabel('Predicted')
        axes[0,0].set_ylabel('Actual')
        
        # 2. Feature Importance
        feature_imp = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=True)
        
        axes[0,1].barh(feature_imp['feature'], feature_imp['importance'])
        axes[0,1].set_title('Feature Importance')
        axes[0,1].set_xlabel('Importance')
        
        # 3. Decision Tree Visualization (simplified)
        plot_tree(self.model, max_depth=3, feature_names=self.feature_names, 
                 class_names=['Good', 'Risky'], filled=True, ax=axes[1,0])
        axes[1,0].set_title('Decision Tree (Depth=3)')
        
        # 4. Prediction Distribution
        pred_counts = pd.Series(y_pred).value_counts()
        axes[1,1].pie(pred_counts.values, labels=pred_counts.index, autopct='%1.1f%%',
                     colors=[self.colors[c] for c in pred_counts.index])
        axes[1,1].set_title('Prediction Distribution')
        
        plt.tight_layout()
        plt.savefig(HERE / 'fraud_model_results.png', dpi=120, bbox_inches='tight')
        plt.close(fig)
    
    def extract_decision_rules(self):
        """Extract human-readable decision rules"""
        print("\n" + "="*50)
        print("DECISION RULES")
        print("="*50)
        
        tree_rules = export_text(self.model, feature_names=self.feature_names)
        print(tree_rules)
        
        # Feature importance summary
        feature_imp = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': self.model.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        print(f"\nFeature Importance Ranking:")
        for idx, row in feature_imp.iterrows():
            print(f"{row['Feature']}: {row['Importance']:.4f}")
    
    def save_model(self, filename='fraud_detection_model.pkl'):
        """Save the trained model"""
        model_data = {
            'model': self.model,
            'category_codes': self.category_codes,
            'feature_names': self.feature_names
        }
        
        with open(HERE / filename, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"\nModel saved as {filename}")
    
    def predict_new_data(self, new_data):
        """Make predictions on new data"""
        # Encode categorical variables
        new_data = new_data.copy()
        for col, codes in self.category_codes.items():
            new_data[col] = new_data[col].map(codes)
        
        prediction = self.model.predict(new_data[self.feature_names])
        probability = self.model.predict_proba(new_data[self.feature_names])
        
        return prediction, probability

def main():
    """Main function to run the fraud detection analysis"""
    print("="*60)
    print("FRAUD DETECTION USING DECISION TREE")
    print("="*60)
    
    # Initialize model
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
    
    print(f"\n{'='*60}")
    print(f"ANALYSIS COMPLETE - Final Test Accuracy: {accuracy:.4f}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
