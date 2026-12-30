"""
Measure both decision trees against simple alternatives.

Every score comes from rows the model did not see:
  1. one held-out test set (30 percent of the rows), and
  2. cross-validation, five folds repeated three times, with the tree settings
     chosen again inside each training part.

Writes results/metrics.json, which the README numbers and the web app use.
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import (
    GridSearchCV, RepeatedKFold, RepeatedStratifiedKFold, cross_validate,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from fraud_detection_decision_tree import FraudDetectionModel
from sales_analysis_decision_tree import SalesAnalysisModel

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results' / 'metrics.json'
SEED = 42


def cv_summary(model, X, y, cv, scoring):
    """Mean and spread of each score over the folds."""
    scores = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    return {
        name: {'mean': round(float(scores[f'test_{name}'].mean()), 3),
               'std': round(float(scores[f'test_{name}'].std()), 3)}
        for name in scoring
    }


def shuffle_test(model, X, y, cv):
    """
    Score lost on unseen rows when one column is shuffled, averaged over the
    folds. 'folds_first' counts the folds in which that column mattered most.
    """
    losses = []
    for train, test in cv.split(X, y):
        model.fit(X.iloc[train], y.iloc[train])
        losses.append(permutation_importance(
            model, X.iloc[test], y.iloc[test], n_repeats=20,
            random_state=SEED).importances_mean)
    losses = pd.DataFrame(losses, columns=X.columns)
    first = losses.idxmax(axis=1).value_counts()
    return {
        col: {'loss': round(float(loss), 3) + 0.0, 'folds_first': int(first.get(col, 0))}
        for col, loss in losses.mean().sort_values(ascending=False).items()
    }


def evaluate_sales():
    sales = SalesAnalysisModel()
    df = sales.load_and_preprocess_data()
    X, y = sales.prepare_features()
    y = y.astype(str)

    models = {
        'baseline_most_common_class': DummyClassifier(strategy='most_frequent'),
        'decision_tree': GridSearchCV(
            DecisionTreeClassifier(random_state=SEED), sales.param_grid, cv=5,
            scoring='accuracy'),
        'logistic_regression': make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)),
    }
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=SEED, stratify=y)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)

    held_out, cross_val = {}, {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        held_out[name] = round(float(model.score(X_test, y_test)), 3)
        cross_val[name] = cv_summary(model, X, y, cv, ['accuracy'])['accuracy']
    tree = models['decision_tree']

    tree_factors = shuffle_test(clone(tree.estimator).set_params(**tree.best_params_), X, y, cv)
    built_in = dict(sorted(zip(X.columns, tree.best_estimator_.feature_importances_.round(3).tolist()),
                           key=lambda item: -item[1]))

    # The same question asked of the sales figure itself, not three classes.
    raw = df[sales.feature_names]
    text_cols = ['ShelveLoc', 'Urban', 'US']
    linear = make_pipeline(
        make_column_transformer(
            (OneHotEncoder(categories=[['Bad', 'Medium', 'Good'], ['No', 'Yes'],
                                       ['No', 'Yes']], drop='first'), text_cols),
            remainder='passthrough', verbose_feature_names_out=False),
        LinearRegression())
    reg_cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    scoring = ['r2', 'neg_mean_absolute_error']
    amount = {}
    for name, model, data in [
            ('baseline_mean', DummyRegressor(), X),
            ('decision_tree', GridSearchCV(
                DecisionTreeRegressor(random_state=SEED),
                {'max_depth': [3, 5, 7, 10, None],
                 'min_samples_leaf': [1, 2, 4, 6, 10]}, cv=5), X),
            ('linear_regression', linear, raw)]:
        s = cv_summary(model, data, df['Sales'], reg_cv, scoring)
        amount[name] = {'r2': s['r2']['mean'],
                        'mean_absolute_error': -s['neg_mean_absolute_error']['mean']}
    linear_factors = shuffle_test(linear, raw, df['Sales'], reg_cv)
    linear.fit(raw, df['Sales'])
    coef = dict(zip(linear[0].get_feature_names_out(),
                    linear[-1].coef_.round(3).tolist()))

    shelf = df.groupby('ShelveLoc')['Sales'].agg(['mean', 'count']).round(2)
    return {
        'rows': len(df),
        'test_rows': len(X_test),
        'best_params': tree.best_params_,
        'training_accuracy': round(float(tree.score(X_train, y_train)), 3),
        'held_out_accuracy': held_out,
        'cross_validated_accuracy': cross_val,
        'shuffle_test_tree_accuracy': tree_factors,
        'shuffle_test_linear_r2': linear_factors,
        'tree_built_in_importance': built_in,
        'sales_amount_cross_validated': amount,
        'linear_coefficients_thousand_units': coef,
        'mean_sales_by_shelf': shelf.to_dict('index'),
        'correlation_with_sales': df[['Price', 'Advertising', 'Age', 'Income',
                                      'CompPrice', 'Population', 'Education']]
        .corrwith(df['Sales']).round(3).to_dict(),
    }


def evaluate_fraud():
    fraud = FraudDetectionModel()
    fraud.load_and_preprocess_data()
    X, y = fraud.prepare_features()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=SEED, stratify=y)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    scoring = ['accuracy', 'balanced_accuracy', 'roc_auc']

    out = {'rows': len(X), 'test_rows': len(X_test),
           'risky_rows': int((y == 'Risky').sum()), 'held_out_accuracy': {},
           'cross_validated': {}}
    for name, model in {
        'baseline_always_good': DummyClassifier(strategy='most_frequent'),
        'decision_tree': GridSearchCV(
            DecisionTreeClassifier(random_state=SEED), fraud.param_grid, cv=5,
            scoring=fraud.scoring),
    }.items():
        model.fit(X_train, y_train)
        out['held_out_accuracy'][name] = round(
            float((model.predict(X_test) == y_test).mean()), 3)
        out['cross_validated'][name] = cv_summary(model, X, y, cv, scoring)
    return out


def main():
    metrics = {'sales': evaluate_sales(), 'fraud': evaluate_fraud()}
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics, indent=2))
    print(f'\nSaved {RESULTS.relative_to(HERE)}')
    return metrics


if __name__ == '__main__':
    main()
