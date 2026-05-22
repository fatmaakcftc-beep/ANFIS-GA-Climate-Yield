# -*- coding: utf-8 -*-
"""
ANFIS-GA ile verim tahmini ve 2025-2034 projeksiyonu
-----------------------------------------------------
- Tüm giriş değişkenleri birlikte kullanılır
- Hedef değişken: verim
- Model: ANFIS-GA
- Gelecek giriş değişkenleri akıllı/kısıtlı trend ile üretilir
- Çıktı: test performansı + test grafiği + 2025-2034 projeksiyonu + forecast grafiği
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, r2_score


# =====================================================
# USER SETTINGS
# =====================================================
DATA_PATH = r"C:\Users\Lenovo\Desktop\Mısır.xlsx"
OUT_DIR = r"C:\Users\Lenovo\PycharmProjects\Fatma\IHRACAT\outputs_anfis_ga_projection"

# Eğer Excel içinde belirli bir sayfa kullanılacaksa buraya yaz.
# Örnek: SHEET_NAME = "Bugday"
# Eğer None ise ilk sayfa okunur.
SHEET_NAME = None

TARGET_COL = "Misir Verimi (kg/da)"
YEAR_COL = "Yıl"

FEATURE_COLS = [
    "Sıcaklık Anomalisi (°C)",
    "Yağış (Ekim-Haz) (mm)",
    "Nispi Nem (%)",
    "SPEI İndeksi",
    "Max NDVI (0-1)",
    "Donlu Gün",
    "Dolu Skoru",
    "Traktör/1000ha",
    "Gübre (kg/ha)",
    "Sulama %"
]

SEED = 42
N_RULES = 12

# GA ayarları
GA_POP = 30
GA_ITERS = 40
CX_RATE = 0.8
MUT_RATE = 0.2
MUT_SIGMA = 0.05

# Gelecek tahmin yılları
FUTURE_START = 2025
FUTURE_END = 2034


# =====================================================
# HELPERS
# =====================================================
def slugify_text(text):
    text = str(text)
    repl = {
        "ğ": "g", "Ğ": "G",
        "ü": "u", "Ü": "U",
        "ş": "s", "Ş": "S",
        "ı": "i", "İ": "I",
        "ö": "o", "Ö": "O",
        "ç": "c", "Ç": "C",
        " ": "_", "/": "_", "\\": "_",
        "(": "", ")": "", "%": "pct", "-": "_"
    }
    for k, v in repl.items():
        text = text.replace(k, v)
    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
    text = "".join(ch if ch in allowed else "_" for ch in text)
    while "__" in text:
        text = text.replace("__", "_")
    return text.strip("_")


def safe_excel_path(path):
    """
    Eğer hedef dosya açıksa ya da yazılamıyorsa,
    aynı klasörde sıra numaralı yeni isim üretir.
    """
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)

    if not os.path.exists(path):
        return path

    # Dosya mevcutsa yazılabilir mi dene
    try:
        with open(path, "a+b"):
            return path
    except PermissionError:
        pass

    base, ext = os.path.splitext(path)
    i = 1
    while True:
        new_path = f"{base}_{i}{ext}"
        if not os.path.exists(new_path):
            return new_path
        try:
            with open(new_path, "a+b"):
                return new_path
        except PermissionError:
            i += 1


def safe_figure_path(path):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)

    if not os.path.exists(path):
        return path

    base, ext = os.path.splitext(path)
    i = 1
    while True:
        new_path = f"{base}_{i}{ext}"
        if not os.path.exists(new_path):
            return new_path
        i += 1


# =====================================================
# METRICS
# =====================================================
def mape(y_true, y_pred, eps=1e-12):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.mean(np.abs((y_true - y_pred) / (y_true + eps))) * 100.0)


def metrics_all(y_true, y_pred):
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    mp = float(mape(y_true, y_pred))
    return {"MSE": mse, "RMSE": rmse, "R2": r2, "MAPE": mp}


# =====================================================
# MINMAX
# =====================================================
def minmax_fit(X):
    xmin = X.min(axis=0)
    xmax = X.max(axis=0)
    return xmin, xmax


def minmax_transform(X, xmin, xmax):
    return (X - xmin) / (xmax - xmin + 1e-12)


def minmax_fit_y(y):
    return float(y.min()), float(y.max())


def minmax_transform_y(y, ymin, ymax):
    return (y - ymin) / (ymax - ymin + 1e-12)


def minmax_inverse_y(yn, ymin, ymax):
    return yn * (ymax - ymin) + ymin


# =====================================================
# GBELLMF
# =====================================================
def gbellmf(x, a, b, c):
    a = np.maximum(a, 1e-6)
    b = np.maximum(b, 1e-6)
    return 1.0 / (1.0 + np.abs((x - c) / a) ** (2.0 * b))


# =====================================================
# ANFIS MODEL
# =====================================================
class ANFIS_GBELL:
    def __init__(self, n_inputs, n_rules, seed=42):
        self.d = n_inputs
        self.R = n_rules
        self.seed = seed

        self.a = None
        self.b = None
        self.c = None
        self.A = None

    def init_rules_kmeans(self, X):
        km = KMeans(n_clusters=self.R, random_state=self.seed, n_init="auto")
        labels = km.fit_predict(X)
        centers = km.cluster_centers_

        self.c = centers.copy()

        global_std = np.std(X, axis=0) + 1e-3
        a = np.zeros((self.R, self.d), float)

        for r in range(self.R):
            Xr = X[labels == r]
            if Xr.shape[0] >= 2:
                a[r, :] = np.std(Xr, axis=0) + 1e-3
            else:
                a[r, :] = global_std

        self.a = np.clip(a, 0.02, 0.8)
        self.b = np.full((self.R, self.d), 2.0)

    def firing_strengths(self, X):
        n = X.shape[0]
        w = np.ones((self.R, n), float)
        for r in range(self.R):
            mu_prod = np.ones(n, float)
            for j in range(self.d):
                mu_prod *= gbellmf(X[:, j], self.a[r, j], self.b[r, j], self.c[r, j])
            w[r, :] = mu_prod
        return w

    @staticmethod
    def normalize_w(w):
        return w / (np.sum(w, axis=0, keepdims=True) + 1e-12)

    def solve_consequents_ls(self, X, y, wbar):
        n = X.shape[0]
        base = np.hstack([np.ones((n, 1)), X])
        Phi = np.zeros((n, self.R * (self.d + 1)), float)

        for r in range(self.R):
            Phi[:, r * (self.d + 1):(r + 1) * (self.d + 1)] = wbar[r, :].reshape(-1, 1) * base

        theta, *_ = np.linalg.lstsq(Phi, y, rcond=None)
        self.A = theta.reshape(self.R, self.d + 1)

    def predict(self, X):
        w = self.firing_strengths(X)
        wbar = self.normalize_w(w)
        n = X.shape[0]
        base = np.hstack([np.ones((n, 1)), X])
        fr = (self.A @ base.T)
        yhat = np.sum(wbar * fr, axis=0)
        return yhat

    def unpack(self, vec):
        k = self.R * self.d
        self.a = vec[0:k].reshape(self.R, self.d)
        self.b = vec[k:2*k].reshape(self.R, self.d)
        self.c = vec[2*k:3*k].reshape(self.R, self.d)

        self.a = np.clip(self.a, 1e-4, 1.0)
        self.b = np.clip(self.b, 1e-3, 6.0)
        self.c = np.clip(self.c, 0.0, 1.0)


# =====================================================
# COST FUNCTION
# =====================================================
def anfis_train_mse(vec, model: ANFIS_GBELL, Xtr, ytr):
    model.unpack(vec)
    w = model.firing_strengths(Xtr)
    wbar = model.normalize_w(w)
    model.solve_consequents_ls(Xtr, ytr, wbar)
    yhat = model.predict(Xtr)
    return float(np.mean((ytr - yhat) ** 2))


# =====================================================
# GA OPTIMIZER
# =====================================================
def ga_optimize(cost_fn, dim, lo, hi, pop=30, iters=40, cx=0.8, mut=0.2, mut_sigma=0.05, seed=42):
    rng = np.random.default_rng(seed)
    P = rng.uniform(lo, hi, size=(pop, dim))
    fP = np.array([cost_fn(x) for x in P])

    def tournament(k=3):
        ids = rng.choice(pop, size=k, replace=False)
        return P[ids[np.argmin(fP[ids])]].copy()

    for t in range(1, iters + 1):
        newP = []
        while len(newP) < pop:
            p1 = tournament()
            p2 = tournament()

            if rng.random() < cx:
                alpha = rng.random(dim)
                c1 = alpha * p1 + (1 - alpha) * p2
                c2 = alpha * p2 + (1 - alpha) * p1
            else:
                c1, c2 = p1.copy(), p2.copy()

            for child in (c1, c2):
                if rng.random() < mut:
                    child += rng.normal(0, mut_sigma, size=dim)
                child[:] = np.clip(child, lo, hi)
                newP.append(child)
                if len(newP) >= pop:
                    break

        P = np.array(newP)
        fP = np.array([cost_fn(x) for x in P])

        best = float(np.min(fP))
        if t == 1 or t % 10 == 0:
            print(f"GA iter {t:3d}/{iters} | best train MSE: {best:.6f}")

    bi = int(np.argmin(fP))
    return P[bi].copy(), float(fP[bi])


# =====================================================
# PLOT FUNCTIONS
# =====================================================
def plot_test_data(y_true, y_pred, save_path):
    plt.figure(figsize=(9, 3.8))
    plt.plot(y_true, color="black", linewidth=0.9, label="Target")
    plt.plot(y_pred, color="red", linewidth=0.9, label="Output by ANFIS-GA")
    plt.title("Test Data", fontsize=11)
    plt.xlabel("Sample Index", fontsize=10)
    plt.ylabel("Verim (kg/da)", fontsize=10)
    plt.xlim(0, len(y_true))
    plt.legend(loc="upper right", fontsize=8, frameon=True)
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    save_path = safe_figure_path(save_path)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return save_path


def plot_forecast(history_years, history_y, future_years, future_y, title, save_path):
    plt.figure(figsize=(10, 5))
    plt.plot(history_years, history_y, marker='o', linewidth=1.3, label="Historical Data")
    plt.plot(future_years, future_y, marker='o', linestyle='--', linewidth=1.5, label="ANFIS-GA Forecast")
    plt.axvline(x=np.max(history_years), linestyle=':', linewidth=1, color="gray")
    plt.xlabel("Year")
    plt.ylabel("Yield (kg/da)")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    save_path = safe_figure_path(save_path)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return save_path


# =====================================================
# SMART FUTURE FEATURE GENERATION
# =====================================================
def build_future_inputs_smart(df_hist, year_col, feature_cols, start_year, end_year, window=5):
    future_years = np.arange(start_year, end_year + 1)
    future_df = pd.DataFrame({year_col: future_years})

    x_year = df_hist[year_col].to_numpy(dtype=float)

    for col in feature_cols:
        y_feat = df_hist[col].to_numpy(dtype=float)

        recent_vals = y_feat[-window:]
        recent_years = x_year[-window:]

        coeffs_all = np.polyfit(x_year, y_feat, deg=1)
        slope_all, intercept_all = coeffs_all[0], coeffs_all[1]
        linear_future = slope_all * future_years + intercept_all

        coeffs_recent = np.polyfit(recent_years, recent_vals, deg=1)
        slope_recent, intercept_recent = coeffs_recent[0], coeffs_recent[1]
        recent_future = slope_recent * future_years + intercept_recent

        if col == "Max NDVI (0-1)":
            base_val = np.mean(recent_vals)
            adj = 0.25 * (recent_future - np.mean(recent_future))
            future_vals = base_val + adj
            future_vals = np.clip(future_vals, 0.60, 0.98)

        elif col == "Donlu Gün":
            base_val = np.mean(recent_vals)
            adj = 0.50 * (recent_future - np.mean(recent_future))
            future_vals = base_val + adj
            future_vals = np.clip(future_vals, 0.20, None)

        elif col == "Dolu Skoru":
            base_val = np.mean(recent_vals)
            adj = 0.60 * (recent_future - np.mean(recent_future))
            future_vals = base_val + adj
            future_vals = np.clip(future_vals, 0.05, None)

        elif col in ["Yağış (Ekim-Haz) (mm)", "Nispi Nem (%)"]:
            future_vals = linear_future.copy()

            if col == "Yağış (Ekim-Haz) (mm)":
                low = max(0, np.percentile(y_feat, 5))
                high = np.percentile(y_feat, 95) * 1.05
                future_vals = np.clip(future_vals, low, high)

            if col == "Nispi Nem (%)":
                future_vals = np.clip(future_vals, 20, 100)

        elif col in ["Sıcaklık Anomalisi (°C)", "SPEI İndeksi"]:
            future_vals = linear_future.copy()

        elif col in ["Traktör/1000ha", "Gübre (kg/ha)", "Sulama %"]:
            future_vals = linear_future.copy()
            future_vals = np.maximum(future_vals, 0)

            if col == "Sulama %":
                future_vals = np.clip(future_vals, 0, 100)

        else:
            future_vals = linear_future.copy()
            future_vals = np.maximum(future_vals, 0)

        future_df[col] = future_vals

    return future_df


# =====================================================
# MAIN
# =====================================================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 70)
    print("ANFIS-GA PROJEKSİYON BAŞLADI")
    print("=" * 70)
    print(f"OKUNAN DOSYA     : {DATA_PATH}")
    print(f"OKUNAN SHEET     : {SHEET_NAME if SHEET_NAME is not None else 'İlk sayfa'}")
    print(f"HEDEF DEĞİŞKEN   : {TARGET_COL}")
    print(f"ÇIKTI KLASÖRÜ    : {OUT_DIR}")
    print("=" * 70)

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dosya bulunamadı: {DATA_PATH}")

    # 1. Veri oku
    if SHEET_NAME is None:
        df = pd.read_excel(DATA_PATH)
    else:
        df = pd.read_excel(DATA_PATH, sheet_name=SHEET_NAME)

    needed_cols = [YEAR_COL] + FEATURE_COLS + [TARGET_COL]
    for col in needed_cols:
        if col not in df.columns:
            raise ValueError(f"Eksik sütun: {col}")

    df = df[needed_cols].copy()
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df = df.sort_values(by=YEAR_COL).reset_index(drop=True)

    if df.empty:
        raise ValueError("Veri çerçevesi boş. Excel dosyasını ve sütunları kontrol et.")

    print("\n--- VERİ KONTROL ---")
    print(f"Gözlem sayısı     : {len(df)}")
    print(f"Yıl aralığı       : {df[YEAR_COL].min()} - {df[YEAR_COL].max()}")
    print(f"Hedef min-max     : {df[TARGET_COL].min():.4f} - {df[TARGET_COL].max():.4f}")
    print("\nİlk 5 satır:")
    print(df.head())
    print("\nSon 5 satır:")
    print(df.tail())

    years_hist = df[YEAR_COL].to_numpy(dtype=int)
    X = df[FEATURE_COLS].to_numpy(dtype=float)
    y = df[TARGET_COL].to_numpy(dtype=float)

    # 2. Normalizasyon
    Xmin, Xmax = minmax_fit(X)
    ymin, ymax = minmax_fit_y(y)

    Xn = minmax_transform(X, Xmin, Xmax)
    yn = minmax_transform_y(y, ymin, ymax)

    # 3. Train/Test split
    Xtr, Xte, ytr, yte = train_test_split(
        Xn, yn, test_size=0.20, random_state=SEED
    )

    print("\n--- TRAIN / TEST ---")
    print(f"Train gözlem sayısı : {len(Xtr)}")
    print(f"Test gözlem sayısı  : {len(Xte)}")

    # 4. ANFIS-GA eğitimi
    template = ANFIS_GBELL(n_inputs=Xtr.shape[1], n_rules=N_RULES, seed=SEED)
    template.init_rules_kmeans(Xtr)

    dim = template.R * template.d * 3
    k = template.R * template.d

    lo = np.zeros(dim)
    hi = np.zeros(dim)

    lo[0:k], hi[0:k] = 0.02, 1.0
    lo[k:2*k], hi[k:2*k] = 0.5, 6.0
    lo[2*k:3*k], hi[2*k:3*k] = 0.0, 1.0

    cost = lambda v: anfis_train_mse(v, template, Xtr, ytr)

    print("\nANFIS-GA eğitiliyor...")
    best_ga, best_mse = ga_optimize(
        cost_fn=cost,
        dim=dim,
        lo=lo,
        hi=hi,
        pop=GA_POP,
        iters=GA_ITERS,
        cx=CX_RATE,
        mut=MUT_RATE,
        mut_sigma=MUT_SIGMA,
        seed=SEED
    )

    model_ga = ANFIS_GBELL(n_inputs=Xtr.shape[1], n_rules=N_RULES, seed=SEED)
    model_ga.unpack(best_ga)
    w = model_ga.firing_strengths(Xtr)
    wbar = model_ga.normalize_w(w)
    model_ga.solve_consequents_ls(Xtr, ytr, wbar)

    # 5. Test performansı
    yhat_te = model_ga.predict(Xte)
    yte_real = minmax_inverse_y(yte, ymin, ymax)
    yhat_te_real = minmax_inverse_y(yhat_te, ymin, ymax)

    perf = metrics_all(yte_real, yhat_te_real)
    perf_df = pd.DataFrame([{"Method": "ANFIS-GA", **perf}])

    product_tag = slugify_text(os.path.splitext(os.path.basename(DATA_PATH))[0])
    target_tag = slugify_text(TARGET_COL)

    perf_path = safe_excel_path(
        os.path.join(OUT_DIR, f"ANFIS_GA_Test_Performance_{product_tag}_{target_tag}.xlsx")
    )
    perf_df.to_excel(perf_path, index=False)

    print("\n--- TEST PERFORMANSI ---")
    print(perf_df)

    # 6. Test grafiği
    test_plot_path = os.path.join(OUT_DIR, f"Test_Data_ANFIS_GA_{product_tag}_{target_tag}.png")
    test_plot_path = plot_test_data(
        y_true=yte_real,
        y_pred=yhat_te_real,
        save_path=test_plot_path
    )

    # 7. Gelecek giriş değişkenlerini üret
    future_df = build_future_inputs_smart(
        df_hist=df,
        year_col=YEAR_COL,
        feature_cols=FEATURE_COLS,
        start_year=FUTURE_START,
        end_year=FUTURE_END,
        window=5
    )

    future_inputs_path = safe_excel_path(
        os.path.join(OUT_DIR, f"Future_Inputs_2025_2034_{product_tag}_{target_tag}.xlsx")
    )
    future_df.to_excel(future_inputs_path, index=False)

    print("\n--- GELECEK GİRDİLER (İLK 5 SATIR) ---")
    print(future_df.head())

    years_future = future_df[YEAR_COL].to_numpy(dtype=int)
    X_future = future_df[FEATURE_COLS].to_numpy(dtype=float)

    # 8. Gelecek verim tahmini
    X_future_n = minmax_transform(X_future, Xmin, Xmax)
    y_future_n = model_ga.predict(X_future_n)
    y_future_real = minmax_inverse_y(y_future_n, ymin, ymax)

    proj_df = future_df.copy()
    proj_df["Verim_Tahmin (kg/da)"] = y_future_real

    proj_path = safe_excel_path(
        os.path.join(OUT_DIR, f"Projection_2025_2034_ANFIS_GA_{product_tag}_{target_tag}.xlsx")
    )
    proj_df.to_excel(proj_path, index=False)

    print("\n--- 2025-2034 PROJEKSİYON ---")
    print(proj_df[[YEAR_COL, "Verim_Tahmin (kg/da)"]])

    # 9. Forecast grafiği
    forecast_plot_path = os.path.join(OUT_DIR, f"Forecast_ANFIS_GA_{product_tag}_{target_tag}.png")
    forecast_plot_path = plot_forecast(
        history_years=years_hist,
        history_y=y,
        future_years=years_future,
        future_y=y_future_real,
        title=f"{TARGET_COL} için ANFIS-GA Projeksiyonu",
        save_path=forecast_plot_path
    )

    print(f"\n[OK] En iyi eğitim MSE: {best_mse:.6f}")
    print(f"[OK] Test performansı: {perf_path}")
    print(f"[OK] Test grafiği: {test_plot_path}")
    print(f"[OK] Gelecek girişler: {future_inputs_path}")
    print(f"[OK] Projeksiyon: {proj_path}")
    print(f"[OK] Forecast grafiği: {forecast_plot_path}")
    print("\nİŞLEM TAMAMLANDI.")


if __name__ == "__main__":
    main()