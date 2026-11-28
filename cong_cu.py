"""
cong_cu.py
Mô-đun dùng chung cho toàn bộ quy trình phân tích (đọc dữ liệu từ MySQL hoặc CSV,
chuẩn hóa Z-score, K-Means++, Silhouette, OLS-HC3, VIF, Ridge, Random Forest, Logistic).
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "data", "raw", "ree_solar_20_du_an_400_quan_sat.csv")


def doc_du_lieu_ree(use_mysql: bool = False) -> pd.DataFrame:
    """Đọc bảng dữ liệu 400 quan sát từ MySQL (ưu tiên nếu bật use_mysql) hoặc tự động đọc CSV."""
    df = None
    if use_mysql:
        try:
            import mysql.connector
            conn = mysql.connector.connect(
                host=os.getenv("MYSQL_HOST", "localhost"),
                port=int(os.getenv("MYSQL_PORT", "3306")),
                user=os.getenv("MYSQL_USER", "root"),
                password=os.getenv("MYSQL_PASSWORD", ""),
                database=os.getenv("MYSQL_DB", "tieu_luan_ree_solar"),
            )
            df = pd.read_sql("SELECT * FROM vw_ree_solar_ml_panel;", conn)
            conn.close()
        except Exception as exc:
            print(f"[Thông báo] Không kết nối được MySQL ({exc}), chuyển sang đọc tệp CSV.")
    if df is None:
        df = pd.read_csv(CSV_PATH)
    if "SIZE" not in df.columns:
        df["SIZE"] = np.log(df["capacity_kwp"].astype(float)).round(4)
    if "PR_x_OMR" not in df.columns:
        df["PR_x_OMR"] = ((df["PR"] - df["PR"].mean()) * (df["OMR"] - df["OMR"].mean())).round(4)
    return df


def zscore_matrix(X: np.ndarray):
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=0)
    return (X - mu) / sd, mu, sd


def kmeans_pp(X: np.ndarray, k: int, n_init: int = 50, max_iter: int = 300, seed: int = 2026):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    best_inertia = np.inf
    best_labels = None
    best_centers = None

    for _ in range(n_init):
        # Khởi tạo tâm cụm K-Means++
        centers = np.empty((k, X.shape[1]), dtype=float)
        centers[0] = X[rng.integers(0, n)]
        for c_idx in range(1, k):
            d2 = np.min(np.sum((X[:, None, :] - centers[None, :c_idx, :]) ** 2, axis=2), axis=1)
            probs = d2 / d2.sum()
            centers[c_idx] = X[rng.choice(n, p=probs)]

        for _it in range(max_iter):
            dists = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            labels = np.argmin(dists, axis=1)
            new_centers = np.array([
                X[labels == j].mean(axis=0) if np.any(labels == j) else centers[j]
                for j in range(k)
            ])
            if np.linalg.norm(new_centers - centers) < 1e-4:
                centers = new_centers
                break
            centers = new_centers

        inertia = float(np.sum((X - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
            best_centers = centers.copy()

    return best_labels, best_centers, best_inertia


def silhouette_score_exact(X: np.ndarray, labels: np.ndarray) -> float:
    n = len(X)
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return 0.0
    dist_mat = np.sqrt(np.maximum(0.0, np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2)))
    s_vals = np.zeros(n)
    for i in range(n):
        own_c = labels[i]
        own_mask = (labels == own_c)
        if np.sum(own_mask) > 1:
            a_i = dist_mat[i, own_mask].sum() / (np.sum(own_mask) - 1)
        else:
            a_i = 0.0
        b_i = np.inf
        for c in uniq:
            if c == own_c:
                continue
            b_i = min(b_i, float(dist_mat[i, labels == c].mean()))
        s_vals[i] = (b_i - a_i) / max(a_i, b_i) if max(a_i, b_i) > 0 else 0.0
    return float(s_vals.mean())


def fit_ols_hc3(df: pd.DataFrame, target_col: str, feature_cols: list) -> dict:
    X_raw = df[feature_cols].values.astype(float)
    X = np.column_stack([np.ones(len(df)), X_raw])
    y = df[target_col].values.astype(float)
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    y_hat = X @ beta
    resid = y - y_hat

    rss = float(np.sum(resid ** 2))
    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - rss / tss
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - k)
    f_stat = ((tss - rss) / (k - 1)) / (rss / (n - k))

    # Sai số chuẩn vững MacKinnon–White HC3
    hat_diag = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
    u_hc3 = (resid / (1.0 - hat_diag)) ** 2
    cov_hc3 = xtx_inv @ ((X.T * u_hc3) @ X) @ xtx_inv
    se_hc3 = np.sqrt(np.diag(cov_hc3))
    t_hc3 = beta / se_hc3
    p_hc3 = 2.0 * (1.0 - stats.t.cdf(np.abs(t_hc3), df=n - k))

    # Tính nhân tử phóng đại phương sai VIF
    vifs = [0.0]
    for j in range(len(feature_cols)):
        yj = X_raw[:, j]
        Xj = np.column_stack([np.ones(n), np.delete(X_raw, j, axis=1)])
        bj = np.linalg.lstsq(Xj, yj, rcond=None)[0]
        r2_j = 1.0 - np.sum((yj - Xj @ bj) ** 2) / np.sum((yj - yj.mean()) ** 2)
        vifs.append(1.0 / max(1e-8, 1.0 - r2_j))

    rows = []
    names = ["Intercept"] + feature_cols
    for idx, nm in enumerate(names):
        rows.append({
            "variable": nm,
            "beta": float(beta[idx]),
            "se_hc3": float(se_hc3[idx]),
            "t_hc3": float(t_hc3[idx]),
            "p_hc3": float(p_hc3[idx]),
            "vif": float(vifs[idx]),
        })

    return {
        "r2": float(r2),
        "adj_r2": float(adj_r2),
        "f_stat": float(f_stat),
        "rmse": float(np.sqrt(np.mean(resid ** 2))),
        "mae": float(np.mean(np.abs(resid))),
        "beta": beta,
        "rows": rows,
    }


def fit_ridge(X_tr: np.ndarray, y_tr: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    X_aug = np.column_stack([np.ones(len(X_tr)), X_tr])
    reg = np.eye(X_aug.shape[1]) * alpha
    reg[0, 0] = 0.0
    return np.linalg.inv(X_aug.T @ X_aug + reg) @ (X_aug.T @ y_tr)


def fit_logistic_newton(X_tr: np.ndarray, y_tr: np.ndarray, l2: float = 0.1, max_iter: int = 50) -> np.ndarray:
    X_aug = np.column_stack([np.ones(len(X_tr)), X_tr])
    w = np.zeros(X_aug.shape[1])
    reg = np.eye(X_aug.shape[1]) * l2
    reg[0, 0] = 0.0
    for _ in range(max_iter):
        z = np.clip(X_aug @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = X_aug.T @ (p - y_tr) + reg @ w
        W = p * (1.0 - p) + 1e-6
        H = (X_aug.T * W) @ X_aug + reg
        step = np.linalg.solve(H, grad)
        w -= step
        if np.linalg.norm(step) < 1e-6:
            break
    return w


def roc_auc_exact(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    pos = y_prob[y_true == 1]
    neg = y_prob[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    comp = (pos[:, None] > neg[None, :]).astype(float) + 0.5 * (pos[:, None] == neg[None, :]).astype(float)
    return float(comp.mean())
