# Retail Sales Model: what makes one store sell more

What makes one store sell more than another? This project trains a decision tree on 400 stores, measures it on stores it has not seen, and shows which factors matter. A second example uses fraud data to show how a score can look perfect and mean nothing.

**The stores are not real.** `Company_Data.csv` is Carseats, a simulated data set of child car seat sales from the textbook *An Introduction to Statistical Learning* (James, Witten, Hastie and Tibshirani) and its R package `ISLR`. The file matches the published copy value for value.

![Results of the sales tree: confusion matrix, features, tree and predictions](sales_model_results.png)

The feature chart in this picture is measured on the training stores. The tables below use unseen stores, which is the better test.

## Sales results

Stores are split into three groups of about equal size: Low, Medium and High sales. Each model guesses the group.

| Model | 120 held-out stores | Cross-validation |
|---|---|---|
| Always name the most common group | 33.3% | 33.8% |
| Decision tree | 61.7% | 56.6% (spread 4.3 points) |
| Logistic regression | 80.8% | 74.1% (spread 4.6 points) |

Cross-validation is five folds repeated three times, with the tree settings chosen again inside each training part. It is the fairer number, because one split can be lucky.

The tree beats guessing, but a simpler model beats the tree. The same is true when predicting the sales figure itself: a linear regression explains 86% of the variation in unseen stores and a tree explains 42%. The tree is easy to read. It is not the best predictor here.

### What matters

Shelf position and price matter most. Which one comes first depends on the model.

The test: shuffle one column in the unseen stores and see how much the score drops, averaged over the 15 folds.

| Factor | Tree: accuracy lost | Linear model: R² lost | In the linear model, other factors held equal |
|---|---|---|---|
| Shelf position | **13.0 points** | 0.69 | Good sells 4.85 thousand units more than Bad, Medium 1.96 thousand more |
| Price | 9.5 points | **1.30** | 10 more on the price goes with 0.95 thousand fewer units |
| Competitor price | 3.5 points | 0.52 | 10 more goes with 0.93 thousand more units |
| Advertising | 3.4 points | 0.17 | 1 thousand more budget goes with 0.12 thousand more units |
| Age of local people | 1.7 points | 0.14 | 10 years older goes with 0.46 thousand fewer units |
| Income | 0.3 points | 0.05 | 10 thousand more goes with 0.16 thousand more units |

Shelf position came first for the tree in 11 of 15 folds. Price came first for the linear model in all 15, and that model is much more accurate. Education, population, city location and US location add almost nothing in either.

Average sales are 10.21 thousand units with a good shelf position, 7.31 with a medium one and 5.52 with a bad one.

These are links, not proof of cause, and the stores are simulated.

## Fraud example

`Fraud_check.csv` has 600 rows. A person is labelled Risky when taxable income is 30,000 or less. An earlier version of this project gave income to the tree and reported 99.4% accuracy. That tree only copied the rule that made the label.

With income left out, the tree gets 73.1% in cross-validation. Always answering Good gets 79.3%. The balanced accuracy is 0.475, where 0.5 is guessing. **The other columns do not predict the label, so this is not a working fraud model.**

The source of this file was not recorded. It looks like a practice data set, so treat it as one.

## Run it

You need Python 3.12.

```bash
git clone https://github.com/Ndifreke000/retail-sales-model.git
cd retail-sales-model
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python run_analysis.py
```

This rebuilds every chart, both saved models and `results/metrics.json`. It takes a few minutes. Every number above comes from that file.

```bash
streamlit run streamlit_deployment.py   # web app
python -m pytest                        # tests
```

## Files

| File | What it is |
|---|---|
| `sales_analysis_decision_tree.py` | Sales charts and tree |
| `fraud_detection_decision_tree.py` | Fraud charts and tree |
| `evaluate.py` | Scores against baselines |
| `streamlit_deployment.py` | Web app to try both trees |
| `sales_analysis_dashboard.html`, `sales_analysis_3d.html`, `fraud_detection_interactive.html` | Interactive charts. Download and open them in a browser. They need an internet connection |
| `DECISION_TREE_COMPLETE_GUIDE.md` | Notes on how decision trees work |

## Limits

- 400 simulated stores say nothing about a real shop.
- The saved models only load safely with the package versions in `requirements.txt`.
- The web app runs on your computer. It is not hosted.
