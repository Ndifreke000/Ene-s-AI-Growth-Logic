"""
Run the whole project from a clean start.

    python run_analysis.py               both analyses, charts and scores
    python run_analysis.py --only sales  one analysis
"""

import argparse

import evaluate
from fraud_detection_decision_tree import main as run_fraud_analysis
from sales_analysis_decision_tree import main as run_sales_analysis


def main():
    parser = argparse.ArgumentParser(description='Run the decision tree analyses')
    parser.add_argument('--only', choices=['sales', 'fraud'],
                        help='run one analysis and skip the full scoring')
    only = parser.parse_args().only

    if only != 'fraud':
        run_sales_analysis()
    if only != 'sales':
        run_fraud_analysis()
    if only is None:
        print('\nScoring both models with cross-validation (about two minutes)...')
        evaluate.main()

    print('\nDone. To open the web app: streamlit run streamlit_deployment.py')


if __name__ == '__main__':
    main()
