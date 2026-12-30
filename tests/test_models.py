"""Quick checks: the data is what the README says, and the scores are honest."""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fraud_detection_decision_tree import FraudDetectionModel  # noqa: E402
from sales_analysis_decision_tree import SalesAnalysisModel  # noqa: E402


@pytest.fixture(scope='module')
def metrics():
    return json.loads((ROOT / 'results' / 'metrics.json').read_text())


def fitted(model):
    model.load_and_preprocess_data()
    X, y = model.prepare_features()
    model.build_model(X, y)
    return model


def test_sales_data_and_features():
    model = SalesAnalysisModel()
    df = model.load_and_preprocess_data()
    X, y = model.prepare_features()
    assert len(df) == 400
    assert not X.isna().any().any() and not y.isna().any()
    assert 'Sales' not in X.columns


def test_fraud_label_source_is_not_a_feature():
    model = FraudDetectionModel()
    df = model.load_and_preprocess_data()
    X, _ = model.prepare_features()
    assert len(df) == 600
    assert not X.isna().any().any()
    assert 'Taxable.Income' not in X.columns


def test_saved_sales_score_can_be_repeated(metrics):
    model = fitted(SalesAnalysisModel())
    score = model.model.score(model.X_test, model.y_test)
    assert score == pytest.approx(metrics['sales']['held_out_accuracy']['decision_tree'], abs=0.02)
    assert score > metrics['sales']['held_out_accuracy']['baseline_most_common_class'] + 0.1


def test_new_rows_use_the_same_codes():
    model = fitted(SalesAnalysisModel())
    rows = model.df[model.feature_names].head(5)
    labels, probability = model.predict_new_data(rows)
    assert set(labels) <= {'Low', 'Medium', 'High'}
    assert probability.shape == (5, 3)
    assert rows['ShelveLoc'].iloc[0] == 'Bad'  # the input is not changed


def test_shelf_and_price_are_the_top_two(metrics):
    for test in ('shuffle_test_tree_accuracy', 'shuffle_test_linear_r2'):
        assert set(list(metrics['sales'][test])[:2]) == {'ShelveLoc', 'Price'}


def test_readme_scores_match_metrics(metrics):
    text = (ROOT / 'README.md').read_text()
    sales = metrics['sales']['cross_validated_accuracy']
    fraud = metrics['fraud']['cross_validated']
    for value in [sales['decision_tree']['mean'], sales['logistic_regression']['mean'],
                  sales['baseline_most_common_class']['mean'],
                  fraud['decision_tree']['accuracy']['mean'],
                  fraud['baseline_always_good']['accuracy']['mean']]:
        assert re.search(rf'\b{value * 100:.1f}%', text), value


def test_web_app_pages_open():
    testing = pytest.importorskip('streamlit.testing.v1')
    app = testing.AppTest.from_file(str(ROOT / 'streamlit_deployment.py'), default_timeout=60)
    app.run()
    for page in app.sidebar.selectbox[0].options:
        app.sidebar.selectbox[0].set_value(page).run()
        assert not app.exception, page
        assert not app.error, page
        for button in app.button:
            button.click().run()
            assert not app.exception, page
