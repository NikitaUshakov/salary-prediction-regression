"""EDA, cleaning, model training and evaluation for the salary-prediction pipeline."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures


def clean_dataset(df):
    """Drop rows with missing Experience/Salary and negative/impossible values."""
    cleaned = df.dropna(subset=["Experience", "Salary"]).copy()
    cleaned = cleaned[(cleaned["Experience"] >= 0) & (cleaned["Salary"] > 0)]
    return cleaned.reset_index(drop=True)


def explore_dataset(df):
    """Basic EDA summary: shape, stats, and correlation between the two columns."""
    return {
        "shape": df.shape,
        "summary": df.describe(),
        "correlation": df["Experience"].corr(df["Salary"]),
    }


def split_data(df, test_size=0.2, seed=42):
    X = df[["Experience"]].to_numpy()
    y = df["Salary"].to_numpy()
    return train_test_split(X, y, test_size=test_size, random_state=seed)


def train_linear_regression(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def train_polynomial_regression(X_train, y_train, degree=2):
    model = make_pipeline(PolynomialFeatures(degree=degree), LinearRegression())
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    return {
        "r2": r2_score(y_test, predictions),
        "mae": mean_absolute_error(y_test, predictions),
        "rmse": root_mean_squared_error(y_test, predictions),
    }


def compare_models(df, degree=2, test_size=0.2, seed=42):
    """Train linear and polynomial regression on the same split, return metrics for both."""
    X_train, X_test, y_train, y_test = split_data(df, test_size=test_size, seed=seed)

    linear_model = train_linear_regression(X_train, y_train)
    poly_model = train_polynomial_regression(X_train, y_train, degree=degree)

    return {
        "linear": {"model": linear_model, "metrics": evaluate_model(linear_model, X_test, y_test)},
        "polynomial": {"model": poly_model, "metrics": evaluate_model(poly_model, X_test, y_test)},
    }
