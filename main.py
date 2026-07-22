"""Run the full salary-prediction pipeline end to end and print a model comparison."""
import argparse

from salary_prediction.data import load_dataset
from salary_prediction.pipeline import clean_dataset, compare_models, explore_dataset
from salary_prediction.visualize import plot_fit


def main():
    parser = argparse.ArgumentParser(description="Salary prediction via regression")
    parser.add_argument("--csv", default=None, help="Path to salary_prediction_data.csv (Experience, Salary columns)")
    parser.add_argument("--degree", type=int, default=2, help="Polynomial regression degree")
    parser.add_argument("--plot", default="salary_fit.png", help="Output path for the comparison plot")
    args = parser.parse_args()

    raw = load_dataset(args.csv)
    print(f"Loaded {len(raw)} rows ({raw['Salary'].isna().sum()} missing salaries).")

    clean = clean_dataset(raw)
    eda = explore_dataset(clean)
    print(f"\nAfter cleaning: {eda['shape'][0]} rows.")
    print(f"Experience/Salary correlation: {eda['correlation']:.3f}\n")
    print(eda["summary"])

    results = compare_models(clean, degree=args.degree)
    print("\nModel comparison:")
    for name, entry in results.items():
        m = entry["metrics"]
        print(f"  {name:<10} R²={m['r2']:.3f}  MAE={m['mae']:.0f}  RMSE={m['rmse']:.0f}")

    out = plot_fit(clean, results, out_path=args.plot)
    print(f"\nSaved comparison plot to {out}")


if __name__ == "__main__":
    main()
