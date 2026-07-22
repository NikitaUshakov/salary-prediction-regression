# Salary Prediction via Regression

Full ML pipeline for predicting salary from years of experience: data loading,
cleaning, EDA, linear regression, polynomial regression, and side-by-side
model evaluation (R², MAE, RMSE) with a comparison plot.

## Run it

```bash
pip install -r requirements.txt
python main.py
```

This runs on a generated demo dataset (same two-column shape as a real
`salary_prediction_data.csv`: `Experience`, `Salary`). To run on a real
dataset:

```bash
python main.py --csv path/to/salary_prediction_data.csv
```

Output: an EDA summary printed to the console, R²/MAE/RMSE for both linear
and polynomial regression, and `salary_fit.png` showing both fitted curves
against the actual data points.

## Tests

```bash
pytest
```

Covers dataset loading/validation, cleaning (missing values, invalid rows),
EDA, train/test splitting, and that both regression models fit and predict
correctly (polynomial regression is checked to fit at least as well as linear
on the demo dataset's non-linear trend).

## Layout

- `salary_prediction/data.py` — dataset loading + synthetic demo generator
- `salary_prediction/pipeline.py` — cleaning, EDA, training, evaluation
- `salary_prediction/visualize.py` — comparison plot
- `main.py` — CLI entry point
- `tests/` — pytest suite
