# -*- coding: utf-8 -*-
# ============================================================
# ANFIS-GA FINAL MAIZE YIELD FORECAST
# - Reads historical and 2025-2034 forecast sheets from Excel
# - Builds a Sugeno-type ANFIS-like model
# - Optimizes sigma parameters using GA
# - Produces final yield forecasts and SCI-style figures
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.seasonal import seasonal_decompose

warnings.filterwarnings("ignore")
np.random.seed(42)

# ============================================================
# 0) FILE PATHS
# ============================================================
INPUT_FILE = r"C:\Users\Lenovo\Desktop\Misir_2025_2034_Girdi_ve_Cikti_Tahminleri_DUZELTILMIS.xlsx"
OUT_FILE   = r"C:\Users\Lenovo\Desktop\ANFIS_GA_Final_Sonuclar_Misir.xlsx"
GRAPH_DIR  = r"C:\Users\Lenovo\Desktop\ANFIS_GA_Grafikler_Misir"

os.makedirs(GRAPH_DIR, exist_ok=True)

# ============================================================
# 1) READ SHEETS
# ============================================================
hist_df = pd.read_excel(INPUT_FILE, sheet_name="Tarihsel_Veri")
future_df = pd.read_excel(INPUT_FILE, sheet_name="2025_2034_Tahmin")

# ============================================================
# 2) VARIABLES
# ============================================================
feature_cols = [
    "Sicaklik_Anomalisi",
    "Yagis",
    "Nispi_Nem",
    "SPEI",
    "NDVI",
    "Donlu_Gun",
    "Dolu_Skoru",
    "Traktor",
    "Gubre",
    "Sulama"
]
target_col = "Misir_Verimi"

# Cleaning
hist_df = hist_df.dropna(subset=feature_cols + [target_col]).copy()
future_df = future_df.dropna(subset=feature_cols).copy()

X = hist_df[feature_cols].values.astype(float)
y = hist_df[target_col].values.astype(float)
X_future = future_df[feature_cols].values.astype(float)

years_hist = hist_df["Yil"].values
years_future = future_df["Yil"].values

# ============================================================
# 3) STANDARDIZATION
# ============================================================
x_scaler = StandardScaler()
X_scaled = x_scaler.fit_transform(X)
X_future_scaled = x_scaler.transform(X_future)

y_mean = y.mean()
y_std = y.std(ddof=0)
if y_std < 1e-8:
    y_std = 1.0
y_scaled = (y - y_mean) / y_std

# ============================================================
# 4) ANFIS-GA LIKE MODEL
# ============================================================
N_RULES = 6

kmeans = KMeans(n_clusters=N_RULES, random_state=42, n_init=20)
kmeans.fit(X_scaled)
rule_centers = kmeans.cluster_centers_

n_samples, n_features = X_scaled.shape
n_rules = rule_centers.shape[0]

def gaussian_membership(Xs, centers, sigmas):
    """
    Xs: (n, p)
    centers: (r, p)
    sigmas: (p,) -> shared sigma for each input
    """
    sigmas = np.clip(sigmas, 0.08, 3.0)
    diff = Xs[:, None, :] - centers[None, :, :]
    z = -0.5 * (diff / sigmas[None, None, :]) ** 2
    mu = np.exp(np.sum(z, axis=2))
    mu = np.clip(mu, 1e-12, None)
    return mu

def build_design_matrix(Xs, firing_strengths):
    """
    First-order Sugeno consequent:
      for rule j: f_j = a0 + a1*x1 + ... + ap*xp
    multiplied by normalized w_j.
    """
    n, p = Xs.shape
    r = firing_strengths.shape[1]
    cols = []
    for j in range(r):
        wj = firing_strengths[:, j].reshape(-1, 1)
        cols.append(wj)
        cols.append(wj * Xs)
    return np.hstack(cols)

def fit_consequents(Xs, ys, centers, sigmas, ridge=1e-4):
    mu = gaussian_membership(Xs, centers, sigmas)
    w = mu / np.sum(mu, axis=1, keepdims=True)
    Phi = build_design_matrix(Xs, w)

    A = Phi.T @ Phi + ridge * np.eye(Phi.shape[1])
    b = Phi.T @ ys
    theta = np.linalg.solve(A, b)
    yhat = Phi @ theta
    return theta, yhat

def predict_anfis(Xs, centers, sigmas, theta):
    mu = gaussian_membership(Xs, centers, sigmas)
    w = mu / np.sum(mu, axis=1, keepdims=True)
    Phi = build_design_matrix(Xs, w)
    yhat = Phi @ theta
    return yhat

def compute_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2

# ============================================================
# 5) GENETIC ALGORITHM
# ============================================================
POP_SIZE = 40
N_GEN = 80
MUT_RATE = 0.20
ELITE = 6

SIGMA_LOW = 0.10
SIGMA_HIGH = 2.50

def init_population(pop_size, n_features, low, high):
    return np.random.uniform(low, high, size=(pop_size, n_features))

def fitness_function(sigmas, Xs, ys, centers):
    try:
        theta, yhat = fit_consequents(Xs, ys, centers, sigmas, ridge=1e-4)
        rmse = np.sqrt(np.mean((ys - yhat) ** 2))
        penalty = 0.002 * np.mean(sigmas)
        return rmse + penalty
    except Exception:
        return 1e9

def tournament_select(pop, fitness, k=3):
    idx = np.random.choice(len(pop), size=k, replace=False)
    best = idx[np.argmin(fitness[idx])]
    return pop[best].copy()

def crossover(p1, p2):
    alpha = np.random.uniform(0.3, 0.7, size=p1.shape)
    c1 = alpha * p1 + (1 - alpha) * p2
    c2 = alpha * p2 + (1 - alpha) * p1
    return c1, c2

def mutate(child, low, high, rate=0.20, scale=0.15):
    out = child.copy()
    for i in range(len(out)):
        if np.random.rand() < rate:
            span = high - low
            out[i] += np.random.normal(0, scale * span)
    out = np.clip(out, low, high)
    return out

population = init_population(POP_SIZE, n_features, SIGMA_LOW, SIGMA_HIGH)
best_history = []

for gen in range(N_GEN):
    fitness = np.array([fitness_function(ind, X_scaled, y_scaled, rule_centers) for ind in population])

    elite_idx = np.argsort(fitness)[:ELITE]
    new_pop = [population[i].copy() for i in elite_idx]

    while len(new_pop) < POP_SIZE:
        p1 = tournament_select(population, fitness, k=3)
        p2 = tournament_select(population, fitness, k=3)
        c1, c2 = crossover(p1, p2)
        c1 = mutate(c1, SIGMA_LOW, SIGMA_HIGH, rate=MUT_RATE, scale=0.10)
        c2 = mutate(c2, SIGMA_LOW, SIGMA_HIGH, rate=MUT_RATE, scale=0.10)
        new_pop.append(c1)
        if len(new_pop) < POP_SIZE:
            new_pop.append(c2)

    population = np.array(new_pop[:POP_SIZE])

    best_fit = np.min(fitness)
    best_history.append(best_fit)

    if (gen + 1) % 10 == 0:
        print(f"Jenerasyon {gen+1}/{N_GEN} | En iyi fitness: {best_fit:.6f}")

final_fitness = np.array([fitness_function(ind, X_scaled, y_scaled, rule_centers) for ind in population])
best_idx = np.argmin(final_fitness)
best_sigmas = population[best_idx].copy()

best_theta, yhat_scaled = fit_consequents(X_scaled, y_scaled, rule_centers, best_sigmas, ridge=1e-4)

yhat_hist = yhat_scaled * y_std + y_mean
yhat_future_scaled = predict_anfis(X_future_scaled, rule_centers, best_sigmas, best_theta)
yhat_future = yhat_future_scaled * y_std + y_mean

yhat_hist = np.clip(yhat_hist, 0, None)
yhat_future = np.clip(yhat_future, 0, None)

yhat_hist = np.round(yhat_hist, 2)
yhat_future = np.round(yhat_future, 2)

# ============================================================
# 6) PERFORMANCE
# ============================================================
mae, rmse, r2 = compute_metrics(y, yhat_hist)

print("\n--- ANFIS-GA TARIHSEL PERFORMANS ---")
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R2   : {r2:.4f}")

print("\n--- EN IYI SIGMA PARAMETRELERI ---")
for c, s in zip(feature_cols, best_sigmas):
    print(f"{c}: {s:.4f}")

# ============================================================
# 7) RESULTS
# ============================================================
hist_results = hist_df.copy()
hist_results["Misir_Verimi_ANFIS_GA_Tahmin"] = yhat_hist
hist_results["Hata"] = np.round(hist_results["Misir_Verimi"] - hist_results["Misir_Verimi_ANFIS_GA_Tahmin"], 2)

future_results = future_df.copy()
future_results["Misir_Verimi_ANFIS_GA"] = yhat_future

print("\n--- 2025-2034 FINAL ANFIS-GA VERIM TAHMINI ---")
print(future_results[["Yil", "Misir_Verimi_ANFIS_GA"]].to_string(index=False))

# ============================================================
# 8) SAVE TO EXCEL
# ============================================================
perf_df = pd.DataFrame({
    "Metric": ["MAE", "RMSE", "R2"],
    "Value": [mae, rmse, r2]
})

sigma_df = pd.DataFrame({
    "Degisken": feature_cols,
    "En_Iyi_Sigma": best_sigmas
})

ga_df = pd.DataFrame({
    "Jenerasyon": np.arange(1, len(best_history) + 1),
    "En_Iyi_Fitness": best_history
})

with pd.ExcelWriter(OUT_FILE, engine="openpyxl") as writer:
    hist_results.to_excel(writer, sheet_name="Tarihsel_AnfisGA", index=False)
    future_results.to_excel(writer, sheet_name="2025_2034_Final", index=False)
    perf_df.to_excel(writer, sheet_name="Performans", index=False)
    sigma_df.to_excel(writer, sheet_name="Sigma_Parametreleri", index=False)
    ga_df.to_excel(writer, sheet_name="GA_Fitness", index=False)

print(f"\n[OK] Excel kaydedildi: {OUT_FILE}")

# ============================================================
# 9) FIGURE SETTINGS
# ============================================================
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9
})

# ============================================================
# 10) FIGURE 1 - DECOMPOSITION OF ORIGINAL DATA
# ============================================================
decomp_series = pd.Series(
    y,
    index=pd.period_range(
        start=str(int(years_hist.min())),
        periods=len(y),
        freq="Y"
    ).to_timestamp()
)

decomposition = None
try:
    decomposition = seasonal_decompose(
        decomp_series,
        model="additive",
        period=3,
        extrapolate_trend="freq"
    )
except Exception:
    decomposition = None

if decomposition is not None:
    fig, axes = plt.subplots(4, 1, figsize=(10, 7), sharex=True)

    axes[0].plot(decomp_series.index.year, decomp_series.values, linewidth=1.2)
    axes[0].set_title("Decomposition of Original Data")
    axes[0].set_ylabel("Observed")

    axes[1].plot(decomp_series.index.year, decomposition.trend, linewidth=1.2)
    axes[1].set_ylabel("Trend")

    axes[2].plot(decomp_series.index.year, decomposition.seasonal, linewidth=1.2)
    axes[2].set_ylabel("Seasonal")

    axes[3].plot(decomp_series.index.year, decomposition.resid, linewidth=1.2)
    axes[3].set_ylabel("Residual")
    axes[3].set_xlabel("Year")

    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_DIR, "01_decomposition_of_original_data_misir.png"), dpi=600, bbox_inches="tight")
    plt.close()
else:
    rolling_trend = pd.Series(y).rolling(window=5, center=True).mean().values
    resid = y - np.nan_to_num(rolling_trend, nan=np.nanmean(y))
    pseudo_seasonal = y - np.nan_to_num(rolling_trend, nan=np.nanmean(y)) - resid.mean()

    fig, axes = plt.subplots(4, 1, figsize=(10, 7), sharex=True)

    axes[0].plot(years_hist, y, linewidth=1.2)
    axes[0].set_title("Decomposition of Original Data")
    axes[0].set_ylabel("Observed")

    axes[1].plot(years_hist, rolling_trend, linewidth=1.2)
    axes[1].set_ylabel("Trend")

    axes[2].plot(years_hist, pseudo_seasonal, linewidth=1.2)
    axes[2].set_ylabel("Seasonal")

    axes[3].plot(years_hist, resid, linewidth=1.2)
    axes[3].set_ylabel("Residual")
    axes[3].set_xlabel("Year")

    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_DIR, "01_decomposition_of_original_data_misir.png"), dpi=600, bbox_inches="tight")
    plt.close()

# ============================================================
# 11) FIGURE 2 - CALIBRATION / VALIDATION SCATTER
# ============================================================
split_idx = int(len(X_scaled) * 0.80)

X_cal, X_val = X_scaled[:split_idx], X_scaled[split_idx:]
y_cal, y_val = y_scaled[:split_idx], y_scaled[split_idx:]

theta_cal, yhat_cal_scaled = fit_consequents(X_cal, y_cal, rule_centers, best_sigmas, ridge=1e-4)
yhat_val_scaled = predict_anfis(X_val, rule_centers, best_sigmas, theta_cal)

yhat_cal = np.clip(yhat_cal_scaled * y_std + y_mean, 0, None)
yhat_val = np.clip(yhat_val_scaled * y_std + y_mean, 0, None)

y_cal_real = y[:split_idx]
y_val_real = y[split_idx:]

min_val = min(y_cal_real.min(), y_val_real.min(), yhat_cal.min(), yhat_val.min())
max_val = max(y_cal_real.max(), y_val_real.max(), yhat_cal.max(), yhat_val.max())

fig, axes = plt.subplots(1, 2, figsize=(10, 5))

axes[0].scatter(y_cal_real, yhat_cal, s=18, alpha=0.8)
axes[0].plot([min_val, max_val], [min_val, max_val], "k--", linewidth=1.2)
axes[0].set_title("Calibration")
axes[0].set_xlabel("Observed yield")
axes[0].set_ylabel("Model yield")

axes[1].scatter(y_val_real, yhat_val, s=18, alpha=0.8)
axes[1].plot([min_val, max_val], [min_val, max_val], "k--", linewidth=1.2)
axes[1].set_title("Validation")
axes[1].set_xlabel("Observed yield")
axes[1].set_ylabel("Model yield")

plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "02_calibration_validation_scatter_misir.png"), dpi=600, bbox_inches="tight")
plt.close()

# ============================================================
# 12) FIGURE 3 - OBSERVED AND PREDICTED TIME SERIES
# ============================================================
residuals = y - yhat_hist
resid_std = np.std(residuals, ddof=1)

forecast_lower = np.clip(yhat_future - 1.96 * resid_std, 0, None)
forecast_upper = np.clip(yhat_future + 1.96 * resid_std, 0, None)

plt.figure(figsize=(12, 5))
ax = plt.gca()
ax.set_facecolor("#f2f2f2")

plt.plot(years_hist, y, color="red", linewidth=1.2, label="Observed")
plt.plot(years_future, yhat_future, color="blue", linewidth=1.4, label="Predicted")
plt.fill_between(years_future, forecast_lower, forecast_upper, color="blue", alpha=0.18)

plt.axvline(2024.5, color="gray", linestyle="--", linewidth=1)

plt.xlabel("Date")
plt.ylabel("Maize yield (kg/da)")
plt.title("Observed and Predicted Maize Yield")
plt.legend(loc="upper left", frameon=True, fontsize=9)

for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "03_observed_predicted_time_series_misir.png"), dpi=600, bbox_inches="tight")
plt.close()

# ============================================================
# 13) EXTRA FIGURES
# ============================================================
# Historical observed vs fitted
plt.figure(figsize=(11, 5))
plt.plot(years_hist, y, linewidth=1.8, marker="o", markersize=4, label="Observed yield")
plt.plot(years_hist, yhat_hist, linewidth=1.8, linestyle="--", marker="o", markersize=3, label="Fitted yield")
plt.xlabel("Year")
plt.ylabel("Maize yield (kg/da)")
plt.title("Historical Observed and Fitted Maize Yield")
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "04_historical_observed_vs_fitted_misir.png"), dpi=600, bbox_inches="tight")
plt.close()

# Forecast only
plt.figure(figsize=(10, 5))
plt.plot(years_future, yhat_future, linewidth=2.0, linestyle="--", marker="o", markersize=5, label="Forecast yield")
plt.fill_between(years_future, forecast_lower, forecast_upper, alpha=0.15)
plt.xlabel("Year")
plt.ylabel("Maize yield (kg/da)")
plt.title("Projected Maize Yield for 2025-2034")
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "05_projected_maize_yield_2025_2034.png"), dpi=600, bbox_inches="tight")
plt.close()

# Residuals
plt.figure(figsize=(11, 5))
plt.plot(years_hist, hist_results["Hata"].values, linewidth=1.5, marker="o", markersize=4)
plt.axhline(0, linestyle="--", linewidth=1.2, color="black")
plt.xlabel("Year")
plt.ylabel("Residual (Observed - Fitted)")
plt.title("Residuals of Historical ANFIS-GA Estimates")
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "06_residuals_historical_fit_misir.png"), dpi=600, bbox_inches="tight")
plt.close()

# GA fitness curve
plt.figure(figsize=(10, 5))
plt.plot(np.arange(1, len(best_history) + 1), best_history, linewidth=1.8)
plt.xlabel("Generation")
plt.ylabel("Best fitness")
plt.title("Genetic Algorithm Optimization Curve")
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "07_ga_optimization_curve_misir.png"), dpi=600, bbox_inches="tight")
plt.close()

print(f"[OK] Grafikler kaydedildi: {GRAPH_DIR}")

# ============================================================
# 14) SUMMARY
# ============================================================
print("\n--- OZET ---")
print("1) Model tarihsel veride ANFIS-GA benzeri Sugeno yapisi ile egitildi.")
print("2) Membership sigma parametreleri GA ile optimize edildi.")
print("3) 2025-2034 final verim tahminleri Excel'e ve grafiklere yazildi.")
print("4) Ana sekiller:")
print("   - 01_decomposition_of_original_data_misir.png")
print("   - 02_calibration_validation_scatter_misir.png")
print("   - 03_observed_predicted_time_series_misir.png")