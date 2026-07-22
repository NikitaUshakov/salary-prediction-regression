import numpy as np
import pandas as pd

from salary_prediction.data import generate_demo_dataset, load_dataset
from salary_prediction.pipeline import (
    clean_dataset,
    compare_models,
    evaluate_model,
    explore_dataset,
    split_data,
    train_linear_regression,
    train_polynomial_regression,
)


def test_generate_demo_dataset_has_expected_columns_and_missing_values():
    df = generate_demo_dataset(n_samples=100, seed=1)
    assert list(df.columns) == ["Experience", "Salary"]
    assert len(df) == 100
    assert df["Salary"].isna().sum() > 0


def test_load_dataset_without_path_falls_back_to_demo():
    df = load_dataset()
    assert not df.empty
    assert {"Experience", "Salary"}.issubset(df.columns)


def test_load_dataset_rejects_missing_columns(tmp_path):
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"Years": [1, 2], "Pay": [1000, 2000]}).to_csv(bad_csv, index=False)
    try:
        load_dataset(str(bad_csv))
        assert False, "expected ValueError for missing columns"
    except ValueError as exc:
        assert "Experience" in str(exc)


def test_clean_dataset_drops_missing_and_invalid_rows():
    df = pd.DataFrame({
        "Experience": [1, 2, -1, 4, np.nan],
        "Salary": [30000, 40000, 50000, np.nan, 60000],
    })
    cleaned = clean_dataset(df)
    assert len(cleaned) == 2
    assert (cleaned["Experience"] >= 0).all()
    assert cleaned["Salary"].notna().all()


def test_explore_dataset_reports_positive_correlation_on_demo_data():
    df = clean_dataset(generate_demo_dataset(n_samples=300, seed=2))
    eda = explore_dataset(df)
    assert eda["shape"][0] == len(df)
    assert eda["correlation"] > 0.5


def test_split_data_shapes_match_test_size():
    df = clean_dataset(generate_demo_dataset(n_samples=100, seed=3))
    X_train, X_test, y_train, y_test = split_data(df, test_size=0.25, seed=3)
    assert abs(len(X_test) - len(df) * 0.25) <= 1
    assert len(X_train) + len(X_test) == len(df)


def test_linear_and_polynomial_models_fit_and_predict():
    df = clean_dataset(generate_demo_dataset(n_samples=300, seed=4))
    X_train, X_test, y_train, y_test = split_data(df, seed=4)

    linear = train_linear_regression(X_train, y_train)
    poly = train_polynomial_regression(X_train, y_train, degree=2)

    assert linear.predict(X_test).shape == y_test.shape
    assert poly.predict(X_test).shape == y_test.shape


def test_polynomial_model_fits_better_than_linear_on_curved_demo_data():
    df = clean_dataset(generate_demo_dataset(n_samples=400, seed=5))
    results = compare_models(df, degree=2, seed=5)
    assert results["polynomial"]["metrics"]["r2"] >= results["linear"]["metrics"]["r2"]


def test_evaluate_model_returns_expected_keys():
    df = clean_dataset(generate_demo_dataset(n_samples=100, seed=6))
    X_train, X_test, y_train, y_test = split_data(df, seed=6)
    model = train_linear_regression(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)
    assert set(metrics.keys()) == {"r2", "mae", "rmse"}
    assert metrics["mae"] > 0
    assert metrics["rmse"] > 0
