# -*- coding: utf-8 -*-
# ============================================================
# ANFIS-GA FINAL BUGDAY VERIM TAHMINI
# - Excel'den tarihsel ve 2025-2034 tahmin sheetlerini okur
# - Sugeno tip ANFIS-benzeri model kurar
# - GA ile sigma parametrelerini optimize eder
# - Final verim tahmini ve grafikler üretir
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")
np.random.seed(42)

# ============================================================
# 0) DOSYA YOLLARI
# ============================================================
INPUT_FILE = r"C:\Users\Lenovo\Desktop\Bugday_2025_2034_Girdi_ve_Cikti_Tahminleri_DUZELTILMIS.xlsx"
OUT_FILE   = r"C:\Users\Lenovo\Desktop\ANFIS_GA_Final_Sonuclar.xlsx"
GRAPH_DIR  = r"C:\Users\Lenovo\Desktop\ANFIS_GA_Grafikler"

os.makedirs(GRAPH_DIR, exist_ok=True)

# ============================================================
# 1) SHEETLERI OKU
# ============================================================
hist_df = pd.read_excel(INPUT_FILE, sheet_name="Tarihsel_Veri")
future_df = pd.read_excel(INPUT_FILE, sheet_name="2025_2034_Tahmin")

# ============================================================
# 2) KULLANILACAK DEGISKENLER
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
target_col = "Bugday_Verimi"

# Temizlik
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

# hedefi de ölçekleyelim ki optimizasyon daha stabil olsun
y_mean = y.mean()
y_std = y.std(ddof=0)
if y_std < 1e-8:
    y_std = 1.0
y_scaled = (y - y_mean) / y_std

# ============================================================
# 4) ANFIS-GA BENZERI MODEL
#    - KMeans -> rule centers
#    - Gaussian MF
#    - Weighted Least Squares -> consequents
#    - GA -> sigma optimizasyonu
# ============================================================

# Kural sayisi
N_RULES = 6

# KMeans ile merkezler
kmeans = KMeans(n_clusters=N_RULES, random_state=42, n_init=20)
kmeans.fit(X_scaled)
rule_centers = kmeans.cluster_centers_   # shape = (n_rules, n_features)

n_samples, n_features = X_scaled.shape
n_rules = rule_centers.shape[0]

# ------------------------------------------------------------
# Yardimci fonksiyonlar
# ------------------------------------------------------------
def gaussian_membership(Xs, centers, sigmas):
    """
    Xs: (n, p)
    centers: (r, p)
    sigmas: (p,)  -> her input icin ortak sigma
    """
    sigmas = np.clip(sigmas, 0.08, 3.0)
    # (n, r, p)
    diff = Xs[:, None, :] - centers[None, :, :]
    z = -0.5 * (diff / sigmas[None, None, :]) ** 2
    # boyut bazli carpim = exp(toplam log-membership)
    mu = np.exp(np.sum(z, axis=2))  # (n, r)
    mu = np.clip(mu, 1e-12, None)
    return mu

def build_design_matrix(Xs, firing_strengths):
    """
    Sugeno 1. derece consequent:
      rule j icin: f_j = a0 + a1*x1 + ... + ap*xp
    normalize edilmis w_j ile carpilir.
    Tasarim matrisi:
      [w1, w1*x1, ..., w1*xp, w2, w2*x1, ..., w2*xp, ...]
    """
    n, p = Xs.shape
    r = firing_strengths.shape[1]
    cols = []
    for j in range(r):
        wj = firing_strengths[:, j].reshape(-1, 1)
        cols.append(wj)          # bias
        cols.append(wj * Xs)     # linear terms
    return np.hstack(cols)       # (n, r*(p+1))

def fit_consequents(Xs, ys, centers, sigmas, ridge=1e-4):
    mu = gaussian_membership(Xs, centers, sigmas)
    w = mu / np.sum(mu, axis=1, keepdims=True)
    Phi = build_design_matrix(Xs, w)

    # Ridge closed form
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

# ------------------------------------------------------------
# GA
# ------------------------------------------------------------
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
        # hafif regularization -> cok buyuk sigma istemeyelim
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

    # elite
    elite_idx = np.argsort(fitness)[:ELITE]
    new_pop = [population[i].copy() for i in elite_idx]

    # yeni nesil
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

# En iyi birey
final_fitness = np.array([fitness_function(ind, X_scaled, y_scaled, rule_centers) for ind in population])
best_idx = np.argmin(final_fitness)
best_sigmas = population[best_idx].copy()

# Consequentleri final fit et
best_theta, yhat_scaled = fit_consequents(X_scaled, y_scaled, rule_centers, best_sigmas, ridge=1e-4)

# Ölçek geri dönüşü
yhat_hist = yhat_scaled * y_std + y_mean
yhat_future_scaled = predict_anfis(X_future_scaled, rule_centers, best_sigmas, best_theta)
yhat_future = yhat_future_scaled * y_std + y_mean

# Negatif olmasin
yhat_hist = np.clip(yhat_hist, 0, None)
yhat_future = np.clip(yhat_future, 0, None)

# Yuvarla
yhat_hist = np.round(yhat_hist, 2)
yhat_future = np.round(yhat_future, 2)

# ============================================================
# 5) PERFORMANS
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
# 6) TAHMIN SONUCLARI
# ============================================================
hist_results = hist_df.copy()
hist_results["Bugday_Verimi_ANFIS_GA_Tahmin"] = yhat_hist
hist_results["Hata"] = np.round(hist_results["Bugday_Verimi"] - hist_results["Bugday_Verimi_ANFIS_GA_Tahmin"], 2)

future_results = future_df.copy()
future_results["Bugday_Verimi_ANFIS_GA"] = yhat_future

print("\n--- 2025-2034 FINAL ANFIS-GA VERIM TAHMINI ---")
print(future_results[["Yil", "Bugday_Verimi_ANFIS_GA"]].to_string(index=False))

# ============================================================
# 7) EXCEL'E KAYDET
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
# 8) GRAFIKLER
# ============================================================
# 8.1 Tarihsel gercek vs tahmin
plt.figure(figsize=(11, 5))
plt.plot(years_hist, y, marker="o", label="Gercek Verim")
plt.plot(years_hist, yhat_hist, marker="o", linestyle="--", label="ANFIS-GA Tahmin")
plt.xlabel("Yil")
plt.ylabel("Buğday Verimi (kg/da)")
plt.title("Tarihsel Verim: Gercek vs ANFIS-GA Tahmin")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "01_tarihsel_gercek_vs_tahmin.png"), dpi=300)
plt.close()

# 8.2 Gelecek projeksiyon
plt.figure(figsize=(11, 5))
plt.plot(years_hist, y, marker="o", label="Tarihsel Verim")
plt.plot(years_future, yhat_future, marker="o", linestyle="--", label="2025-2034 ANFIS-GA Tahmin")
plt.xlabel("Yil")
plt.ylabel("Buğday Verimi (kg/da)")
plt.title("Buğday Verimi: Tarihsel + 2025-2034 ANFIS-GA Projeksiyonu")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "02_gelecek_projeksiyon.png"), dpi=300)
plt.close()

# 8.3 Tum seri birlesik
all_years = np.concatenate([years_hist, years_future])
all_vals = np.concatenate([y, yhat_future])

plt.figure(figsize=(12, 5))
plt.plot(years_hist, y, marker="o", label="Tarihsel Gercek")
plt.plot(years_future, yhat_future, marker="o", linestyle="--", label="ANFIS-GA Gelecek")
plt.axvline(x=2024.5, linestyle=":", linewidth=1)
plt.xlabel("Yil")
plt.ylabel("Buğday Verimi (kg/da)")
plt.title("1964-2034 Buğday Verimi Serisi")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "03_1964_2034_birlesik_seri.png"), dpi=300)
plt.close()

# 8.4 Hata grafiği
plt.figure(figsize=(11, 5))
plt.plot(years_hist, hist_results["Hata"].values, marker="o")
plt.axhline(0, linestyle="--", linewidth=1)
plt.xlabel("Yil")
plt.ylabel("Hata (Gercek - Tahmin)")
plt.title("Tarihsel ANFIS-GA Tahmin Hatalari")
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "04_hata_grafigi.png"), dpi=300)
plt.close()

# 8.5 GA fitness eğrisi
plt.figure(figsize=(10, 5))
plt.plot(np.arange(1, len(best_history)+1), best_history)
plt.xlabel("Jenerasyon")
plt.ylabel("En Iyi Fitness")
plt.title("GA Optimizasyon Eğrisi")
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "05_ga_fitness.png"), dpi=300)
plt.close()

print(f"[OK] Grafikler kaydedildi: {GRAPH_DIR}")

# ============================================================
# 9) OZET
# ============================================================
print("\n--- OZET ---")
print("1) Model tarihsel veride ANFIS-GA benzeri Sugeno yapisi ile egitildi.")
print("2) Membership sigma parametreleri GA ile optimize edildi.")
print("3) 2025-2034 final verim tahminleri Excel'e ve grafiklere yazildi.")
print("4) En kritik dosya: 2025_2034_Final sheet'i")