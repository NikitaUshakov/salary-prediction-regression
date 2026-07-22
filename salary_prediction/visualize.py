"""Plot helpers: experience vs salary scatter with fitted regression curves."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_fit(df, models, out_path="salary_fit.png"):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(df["Experience"], df["Salary"], alpha=0.5, label="Data")

    x_line = np.linspace(df["Experience"].min(), df["Experience"].max(), 200).reshape(-1, 1)
    for name, entry in models.items():
        y_line = entry["model"].predict(x_line)
        ax.plot(x_line, y_line, label=f"{name} (R²={entry['metrics']['r2']:.3f})")

    ax.set_xlabel("Experience (years)")
    ax.set_ylabel("Salary")
    ax.set_title("Salary vs Experience: Linear vs Polynomial Regression")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path
