"""Dataset loading and synthetic demo data generation."""
import numpy as np
import pandas as pd


def generate_demo_dataset(n_samples=200, seed=42):
    """Synthetic Experience -> Salary dataset with a mild non-linear trend and noise.

    Standing in for the client's real salary_prediction_data.csv, which has the
    same two columns (Experience, Salary). Swap load_dataset's path to use it.
    """
    rng = np.random.default_rng(seed)
    experience = rng.uniform(0, 20, n_samples)
    base_salary = 30000 + 4500 * experience + 120 * experience ** 2
    noise = rng.normal(0, 8000, n_samples)
    salary = np.clip(base_salary + noise, 20000, None)

    df = pd.DataFrame({"Experience": experience, "Salary": salary})

    # A few missing values, matching what real-world CSVs usually look like.
    missing_idx = rng.choice(df.index, size=max(1, n_samples // 40), replace=False)
    df.loc[missing_idx, "Salary"] = np.nan
    return df


def load_dataset(path=None):
    """Load Experience/Salary data from a CSV, or fall back to the demo dataset."""
    if path is None:
        return generate_demo_dataset()
    df = pd.read_csv(path)
    missing = {"Experience", "Salary"} - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return df
