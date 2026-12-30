"""
Sales Analysis using Decision Tree
Author: Kiro AI Assistant
Description: Build a decision tree model to identify segments/attributes that cause high sales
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

class SalesAnalysisModel:
    # Tree settings tried during tuning
    param_grid = {
        'criterion': ['entropy', 'gini'],
        'max_depth': [3, 5, 7, 10, None],
        'min_samples_split': [2, 5, 10, 15],
        'min_samples_leaf': [1, 2, 4, 6]
    }
    colors = {'Low': 'lightcoral', 'Medium': 'gold', 'High': 'lightgreen'}
    # Shelf position has a natural order, so the codes follow it
    category_codes = {
        'ShelveLoc': {'Bad': 0, 'Medium': 1, 'Good': 2},
        'Urban': {'No': 0, 'Yes': 1},
        'US': {'No': 0, 'Yes': 1}
    }

    def __init__(self):
        self.model = None
        self.feature_names = []
        
    def load_and_preprocess_data(self, file_path='Company_Data.csv'):
        """Load and preprocess the sales analysis dataset"""
        print("Loading and preprocessing data...")
        
        # Load data
        self.df = pd.read_csv(HERE / file_path)
        
        # Convert continuous Sales to categorical based on problem statement
        # Three groups of about equal size (cut at the 33rd and 67th percentiles)
        low_cut = self.df['Sales'].quantile(0.33)
        high_cut = self.df['Sales'].quantile(0.67)
        
        self.df['Sales_Category'] = pd.cut(
            self.df['Sales'], 
            bins=[0, low_cut, high_cut, self.df['Sales'].max()],
            labels=['Low', 'Medium', 'High'],
            include_lowest=True
        )
        
        print(f"Dataset shape: {self.df.shape}")
        print(f"Sales category distribution:\n{self.df['Sales_Category'].value_counts()}")
        print(f"Sales thresholds - Low: ≤{low_cut:.2f}, Medium: {low_cut:.2f}-{high_cut:.2f}, High: >{high_cut:.2f}")
        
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
        
        # Sales category analysis
        sales_counts = self.df['Sales_Category'].value_counts()
        sales_pct = self.df['Sales_Category'].value_counts(normalize=True) * 100
        
        print(f"\nSales Category Distribution:")
        for category in ['Low', 'Medium', 'High']:
            if category in sales_counts.index:
                print(f"{category}: {sales_counts[category]} ({sales_pct[category]:.1f}%)")
        
        # Correlation analysis
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        correlation_matrix = self.df[numeric_cols].corr()
        print(f"\nTop correlations with Sales:")
        sales_corr = correlation_matrix['Sales'].drop('Sales').sort_values(key=abs, ascending=False)
        print(sales_corr)
        
        # Visualizations
        self.create_eda_visualizations()
        
    def create_eda_visualizations(self):
        """Create visualizations"""
        
        # Set up the plotting style
        plt.style.use('default')
        sns.set_palette("viridis")
        
        # Create subplots
        fig, axes = plt.subplots(3, 3, figsize=(20, 15))
        fig.suptitle('Sales Analysis - Exploratory Data Analysis', fontsize=16, fontweight='bold')
        
        # 1. Sales Category Distribution
        sales_counts = self.df['Sales_Category'].value_counts()
        axes[0,0].pie(sales_counts.values, labels=sales_counts.index, autopct='%1.1f%%',
                     colors=[self.colors[c] for c in sales_counts.index])
        axes[0,0].set_title('Sales Category Distribution')
        
        # 2. Sales vs Price
        sns.scatterplot(data=self.df, x='Price', y='Sales', hue='Sales_Category', ax=axes[0,1])
        axes[0,1].set_title('Sales vs Price')
        
        # 3. Sales vs Advertising
        sns.scatterplot(data=self.df, x='Advertising', y='Sales', hue='Sales_Category', ax=axes[0,2])
        axes[0,2].set_title('Sales vs Advertising')
        
        # 4. Sales by Shelf Location
        sns.boxplot(data=self.df, x='ShelveLoc', y='Sales', order=['Bad', 'Medium', 'Good'], ax=axes[1,0])
        axes[1,0].set_title('Sales by Shelf Location')
        
        # 5. Sales by Urban/Rural
        sns.boxplot(data=self.df, x='Urban', y='Sales', ax=axes[1,1])
        axes[1,1].set_title('Sales by Urban Location')
        
        # 6. Sales vs Competitor Price
        sns.scatterplot(data=self.df, x='CompPrice', y='Sales', hue='ShelveLoc', ax=axes[1,2])
        axes[1,2].set_title('Sales vs Competitor Price by Shelf Location')
        
        # 7. Correlation Heatmap
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        corr_matrix = self.df[numeric_cols].corr()
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=axes[2,0])
        axes[2,0].set_title('Feature Correlation Matrix')
        
        # 8. Sales Distribution by US/Non-US
        sns.boxplot(data=self.df, x='US', y='Sales', ax=axes[2,1])
        axes[2,1].set_title('Sales by US Market')
        
        # 9. Income vs Sales
        sns.scatterplot(data=self.df, x='Income', y='Sales', hue='Sales_Category', ax=axes[2,2])
        axes[2,2].set_title('Income vs Sales')
        
        plt.tight_layout()
        plt.savefig(HERE / 'sales_analysis_eda.png', dpi=120, bbox_inches='tight')
        plt.close(fig)
        
        # Interactive Plotly visualization
        self.create_interactive_plots()
    
    def create_interactive_plots(self):
        """Create interactive Plotly visualizations"""
        
        # 3D Scatter plot
        fig = px.scatter_3d(
            self.df, x='Price', y='Advertising', z='Sales',
            color='Sales_Category', size='Population',
            hover_data=['ShelveLoc', 'Income'],
            title='3D Sales Analysis: Price vs Advertising vs Sales'
        )
        fig.write_html(HERE / 'sales_analysis_3d.html', include_plotlyjs='cdn', div_id='chart')
        
        # Sales drivers dashboard
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Sales by Shelf Location', 'Price vs Sales', 
                           'Advertising vs Sales (colour: shelf location)', 'Shelf Location, US and Non-US Stores'],
            specs=[[{"type": "bar"}, {"type": "scatter"}],
                   [{"type": "scatter"}, {"type": "box"}]]
        )
        
        # Bar chart for shelf location
        shelf_sales = self.df.groupby('ShelveLoc')['Sales'].mean().sort_values(ascending=False)
        fig.add_trace(
            go.Bar(x=shelf_sales.index, y=shelf_sales.values, name='Avg Sales by Shelf'),
            row=1, col=1
        )
        
        # Scatter: Price vs Sales
        fig.add_trace(
            go.Scatter(
                x=self.df['Price'], y=self.df['Sales'],
                mode='markers',
                marker=dict(color=self.df['Sales'], colorscale='Viridis'),
                name='Price vs Sales'
            ),
            row=1, col=2
        )
        
        # Advertising impact
        fig.add_trace(
            go.Scatter(
                x=self.df['Advertising'], y=self.df['Sales'],
                mode='markers',
                marker=dict(
                    color=self.df['ShelveLoc'].map({'Bad': 0, 'Medium': 1, 'Good': 2}),
                    colorscale='RdYlGn'
                ),
                name='Advertising Effect'
            ),
            row=2, col=1
        )
        
        # Sales by shelf location, split by US and non-US stores
        for us in ['Yes', 'No']:
            part = self.df[self.df['US'] == us]
            fig.add_trace(
                go.Box(x=part['ShelveLoc'], y=part['Sales'],
                       name='US store' if us == 'Yes' else 'Non-US store'),
                row=2, col=2
            )
        fig.update_xaxes(categoryorder='array', categoryarray=['Bad', 'Medium', 'Good'], row=2, col=2)
        fig.update_xaxes(title_text='Price', row=1, col=2)
        fig.update_xaxes(title_text='Advertising budget', row=2, col=1)
        fig.update_yaxes(title_text='Sales (thousand units)')

        fig.update_layout(height=800, showlegend=False, boxmode='group',
                          title_text="Sales drivers in 400 simulated stores (Carseats teaching data)")
        fig.write_html(HERE / 'sales_analysis_dashboard.html', include_plotlyjs='cdn', div_id='chart')
    
    def prepare_features(self):
        """Prepare features for model training"""
        print("\nPreparing features for model training...")
        
        # Select features (exclude Sales as it's used to create target)
        feature_columns = ['CompPrice', 'Income', 'Advertising', 'Population', 
                          'Price', 'ShelveLoc', 'Age', 'Education', 'Urban', 'US']
        
        X = self.df[feature_columns].copy()
        y = self.df['Sales_Category'].astype(str)
        
        # Encode categorical variables
        for col, codes in self.category_codes.items():
            X[col] = X[col].map(codes)
            print(f"Encoded {col}: {codes}")
        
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
        grid_search = GridSearchCV(dt, self.param_grid, cv=5, scoring='accuracy', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        # Best model
        self.model = grid_search.best_estimator_
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
        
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
        
        # Group comparisons
        self.print_group_comparisons()
        
        # Visualize results
        self.visualize_results(y_test_pred, cm)
        
        return test_accuracy, y_test_pred
    
    def print_group_comparisons(self):
        """Print how sales differ by shelf, price and advertising"""
        print("\n" + "="*50)
        print("WHAT GOES WITH HIGH SALES")
        print("="*50)
        
        # Feature importance analysis
        feature_importance = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': self.model.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        print("Features the tree uses most:")
        for idx, row in feature_importance.head().iterrows():
            print(f"  {row['Feature']}: {row['Importance']:.4f}")
        
        # Shelf location analysis
        shelf_analysis = self.df.groupby('ShelveLoc').agg({
            'Sales': ['mean', 'std', 'count'],
            'Sales_Category': lambda x: (x == 'High').sum() / len(x) * 100
        }).round(2)
        shelf_analysis.columns = ['Avg_Sales', 'Sales_Std', 'Count', 'High_Sales_Pct']
        
        print(f"\nShelf Location Impact:")
        print(shelf_analysis)
        
        # Price vs Sales analysis
        price_quartiles = pd.qcut(self.df['Price'], q=4, labels=['Low', 'Medium', 'High', 'Premium'])
        price_analysis = self.df.groupby(price_quartiles).agg({
            'Sales': 'mean',
            'Sales_Category': lambda x: (x == 'High').sum() / len(x) * 100
        }).round(2)
        price_analysis.columns = ['Avg_Sales', 'High_Sales_Pct']
        
        print(f"\nSales by price quarter:")
        print(price_analysis)
        
        # Advertising effectiveness
        # Many stores spend nothing, so two of the four cut points are the same
        ad_quartiles = pd.qcut(self.df['Advertising'], q=4, duplicates='drop')
        ad_analysis = self.df.groupby(ad_quartiles).agg({
            'Sales': 'mean',
            'Sales_Category': lambda x: (x == 'High').sum() / len(x) * 100
        }).round(2)
        ad_analysis.columns = ['Avg_Sales', 'High_Sales_Pct']
        
        print(f"\nSales by advertising budget:")
        print(ad_analysis)
    
    def visualize_results(self, y_pred, cm):
        """Create visualization of model results"""
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Sales Analysis - Decision Tree Model Results', fontsize=16, fontweight='bold')
        
        # 1. Confusion Matrix
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['High', 'Low', 'Medium'], yticklabels=['High', 'Low', 'Medium'], 
                   ax=axes[0,0])
        axes[0,0].set_title('Confusion Matrix')
        axes[0,0].set_xlabel('Predicted')
        axes[0,0].set_ylabel('Actual')
        
        # 2. Feature Importance
        feature_imp = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=True)
        
        axes[0,1].barh(feature_imp['feature'], feature_imp['importance'])
        axes[0,1].set_title('Feature Importance (built in, training stores)')
        axes[0,1].set_xlabel('Importance')
        
        # 3. The two features that matter most
        sns.stripplot(data=self.df, x='ShelveLoc', y='Price', hue='Sales_Category',
                      order=['Bad', 'Medium', 'Good'], dodge=True, size=4,
                      palette=self.colors, edgecolor='grey', linewidth=0.4, ax=axes[0,2])
        axes[0,2].set_title('Price and Shelf Position by Sales Group')
        
        # 4. Decision Tree Visualization (simplified)
        plot_tree(self.model, max_depth=3, feature_names=self.feature_names, 
                 class_names=['High', 'Low', 'Medium'], filled=True, ax=axes[1,0])
        axes[1,0].set_title('Decision Tree (Depth=3)')
        
        # 5. Prediction Distribution
        pred_counts = pd.Series(y_pred).value_counts()
        axes[1,1].pie(pred_counts.values, labels=pred_counts.index, autopct='%1.1f%%',
                     colors=[self.colors[c] for c in pred_counts.index])
        axes[1,1].set_title('Prediction Distribution')
        
        # 6. Actual vs Predicted Sales Distribution
        comparison_data = pd.DataFrame({
            'Actual': self.y_test.value_counts().sort_index(),
            'Predicted': pd.Series(y_pred).value_counts().sort_index()
        })
        comparison_data.plot(kind='bar', ax=axes[1,2])
        axes[1,2].set_title('Actual vs Predicted Distribution')
        axes[1,2].set_xlabel('Sales Category')
        axes[1,2].set_ylabel('Count')
        axes[1,2].legend()
        
        plt.tight_layout()
        plt.savefig(HERE / 'sales_model_results.png', dpi=120, bbox_inches='tight')
        plt.close(fig)
    
    def extract_decision_rules(self):
        """Extract human-readable decision rules"""
        print("\n" + "="*50)
        print("DECISION RULES FOR HIGH SALES")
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
        
        print("\nThese are links in simulated data. They do not prove that moving a")
        print("product or changing a price would raise sales in a real store.")
        
        shelf_impact = self.df.groupby('ShelveLoc')['Sales'].mean().sort_values(ascending=False)
        print(f"\nAverage sales by shelf location:")
        print(f"Highest: {shelf_impact.index[0]} (Avg Sales: {shelf_impact.iloc[0]:.2f})")
        print(f"Lowest: {shelf_impact.index[-1]} (Avg Sales: {shelf_impact.iloc[-1]:.2f})")
    
    def save_model(self, filename='sales_analysis_model.pkl'):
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
    """Main function to run the sales analysis"""
    print("="*60)
    print("SALES ANALYSIS USING DECISION TREE")
    print("="*60)
    
    # Initialize model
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
    
    print(f"\n{'='*60}")
    print(f"ANALYSIS COMPLETE - Final Test Accuracy: {accuracy:.4f}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
