import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error


DATA_PATH = Path("data") / "Oschadbank_3curr.xlsx"
DATE_COL = "Дата"
RATE_COL = "USD"

OUTPUT_PLOTS = Path("output") / "plots"
OUTPUT_TABLES = Path("output") / "tables"


def ensure_dirs():
    os.makedirs(OUTPUT_PLOTS, exist_ok=True)
    os.makedirs(OUTPUT_TABLES, exist_ok=True)


def load_series(path: Path, date_col: str, rate_col: str) -> pd.DataFrame:

    if path.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)


    df[date_col] = pd.to_datetime(df[date_col], dayfirst=True)
    df = df.sort_values(date_col).reset_index(drop=True)

    df["t"] = np.arange(len(df))
    df = df[[date_col, "t", rate_col]].rename(
        columns={date_col: "date", rate_col: "rate"}
    )
    return df


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


def select_best_polynomial(t: np.ndarray, y: np.ndarray,
                           degrees=(1, 2, 3, 4)):

    n = len(t)
    split_idx = int(n * 0.8)

    t_train, t_val = t[:split_idx], t[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    results = []
    best_deg = None
    best_rmse = np.inf
    best_coeffs = None

    for deg in degrees:
        coeffs = np.polyfit(t_train, y_train, deg)
        y_val_pred = np.polyval(coeffs, t_val)
        mse_val = mean_squared_error(y_val, y_val_pred)
        rmse_val = np.sqrt(mse_val)
        results.append({"degree": deg, "rmse_val": rmse_val})

        if rmse_val < best_rmse:
            best_rmse = rmse_val
            best_deg = deg
            best_coeffs = coeffs

    results_df = pd.DataFrame(results)
    return best_deg, best_coeffs, results_df


def fit_full_and_forecast(t: np.ndarray,
                          y: np.ndarray,
                          degree: int,
                          horizon_ratio: float = 0.5):

    n = len(t)
    horizon = int(n * horizon_ratio)

    coeffs = np.polyfit(t, y, degree)

    t_all = np.arange(n + horizon)
    y_all = np.polyval(coeffs, t_all)

    y_fit = y_all[:n]
    y_forecast = y_all[n:]

    return coeffs, t_all, y_fit, y_forecast


def plot_series_with_forecast(df: pd.DataFrame,
                              t_all: np.ndarray,
                              y_fit: np.ndarray,
                              y_forecast: np.ndarray,
                              degree: int):

    t = df["t"].values
    y = df["rate"].values

    plt.figure(figsize=(10, 5))
    plt.plot(t, y, label="Реальні дані (USD/UAH)")
    plt.plot(t, y_fit, label=f"Поліном ступеня {degree} (LSM)")
    forecast_index = np.arange(len(t), len(t) + len(y_forecast))
    plt.plot(forecast_index, y_forecast, "--", label="Прогноз (0.5 інтервалу)")
    plt.xlabel("Часовий індекс t")
    plt.ylabel("Курс, UAH")
    plt.title("Реальні дані, поліноміальна регресія та прогноз")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    out_path = OUTPUT_PLOTS / "series_poly_forecast.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Збережено графік: {out_path}")


def plot_zoom_poly(df: pd.DataFrame, y_fit: np.ndarray, degree: int):

    t = df["t"].values
    y = df["rate"].values

    plt.figure(figsize=(10, 5))
    plt.plot(t, y, label="Реальні дані (USD/UAH)")
    plt.plot(t, y_fit, label=f"Поліном ступеня {degree}")
    plt.xlabel("Часовий індекс t")
    plt.ylabel("Курс, UAH")
    plt.title("Поліноміальна апроксимація часовго ряду")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    out_path = OUTPUT_PLOTS / "series_poly_fit_only.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Збережено графік: {out_path}")


def plot_residuals(residuals: np.ndarray):

    plt.figure(figsize=(10, 4))
    plt.plot(residuals)
    plt.axhline(0, color="black", linewidth=1)
    plt.title("Залишки (residuals) між реальними даними та поліномом")
    plt.xlabel("t")
    plt.ylabel("residual")
    plt.grid(True)
    plt.tight_layout()
    out_path1 = OUTPUT_PLOTS / "residuals_series.png"
    plt.savefig(out_path1, dpi=200)
    plt.close()
    print(f"Збережено графік: {out_path1}")

    plt.figure(figsize=(8, 4))
    plt.hist(residuals, bins=30, edgecolor="black", alpha=0.7)
    plt.title("Гістограма залишків")
    plt.xlabel("residual")
    plt.ylabel("частота")
    plt.tight_layout()
    out_path2 = OUTPUT_PLOTS / "residuals_hist.png"
    plt.savefig(out_path2, dpi=200)
    plt.close()
    print(f"Збережено графік: {out_path2}")


def main():
    ensure_dirs()

    df = load_series(DATA_PATH, DATE_COL, RATE_COL)
    t = df["t"].values
    y = df["rate"].values

    best_deg, best_coeffs, cv_results = select_best_polynomial(t, y)
    print("Результати підбору ступеня полінома:")
    print(cv_results)
    print(f"Обраний ступінь полінома: {best_deg}")

    cv_results.to_csv(OUTPUT_TABLES / "cv_rmse_by_degree.csv", index=False)

    coeffs_full, t_all, y_fit, y_forecast = fit_full_and_forecast(
        t, y, degree=best_deg, horizon_ratio=0.5
    )

    rmse_full = np.sqrt(mean_squared_error(y, y_fit))
    mape_full = mape(y, y_fit)

    metrics_df = pd.DataFrame(
        [
            {
                "degree": best_deg,
                "rmse_full": rmse_full,
                "mape_full": mape_full,
            }
        ]
    )
    metrics_df.to_csv(OUTPUT_TABLES / "final_model_metrics.csv", index=False)
    print("Метрики фінальної моделі:")
    print(metrics_df)

    residuals = y - y_fit

    plot_series_with_forecast(df, t_all, y_fit, y_forecast, degree=best_deg)
    plot_zoom_poly(df, y_fit, degree=best_deg)
    plot_residuals(residuals)


if __name__ == "__main__":
    main()
