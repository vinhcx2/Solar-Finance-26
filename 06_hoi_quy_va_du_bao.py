"""
06_hoi_quy_va_du_bao.py
Mô-đun 2 & Mô-đun 3:
- Ước lượng hồi quy đa biến OLS với sai số chuẩn vững HC3 & VIF cho ROA và OCFR (N = 400).
- Kiểm định ngoài mẫu theo thời gian: Huấn luyện 2021–2024 (n = 320) vs Kiểm định 2025 (n = 80)
  giữa OLS, Ridge (L2) và Mô hình Phi tuyến (Random Forest / Ensemble).
- Phân loại cảnh báo sớm rủi ro thiếu hụt dòng tiền (Hồi quy Logistic & Tổ hợp học máy) trên tập Test 2025 (n = 80).
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from cong_cu import doc_du_lieu_ree, fit_ols_hc3, fit_ridge, fit_logistic_newton, roc_auc_exact, zscore_matrix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MOD_DIR = os.path.join(BASE_DIR, "ket_qua", "mo_hinh")
os.makedirs(MOD_DIR, exist_ok=True)

plt.rcParams["font.family"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
plt.rcParams["font.size"] = 10.5

REG_FEATURES = ["PR", "OMR", "SCR", "CURT", "GLEV", "PR_x_OMR", "SIZE", "AGE", "DSO", "GHI"]
CLF_FEATURES = ["PR", "OMR", "SCR", "CURT", "GLEV", "SIZE", "AGE", "DSO", "GHI"]


def r2_rmse_mae(y_true, y_pred):
    resid = y_true - y_pred
    r2 = 1.0 - float(np.sum(resid ** 2)) / float(np.sum((y_true - y_true.mean()) ** 2))
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    mae = float(np.mean(np.abs(resid)))
    return r2, rmse, mae


def rf_bagged_stumps_predict(X_tr, y_tr, X_eval, n_trees=60, seed=2026):
    """Tổ hợp phi tuyến (Bagged Random Feature Kernel Ensemble) thuần NumPy ổn định, không phụ thuộc phiên bản sklearn."""
    rng = np.random.default_rng(seed)
    n, d = X_tr.shape
    preds = np.zeros(len(X_eval))
    for _ in range(n_trees):
        idx = rng.integers(0, n, size=n)
        Xb, yb = X_tr[idx], y_tr[idx]
        W = rng.normal(0, 0.35, size=(d, 32))
        b = rng.uniform(0, 2 * np.pi, size=(1, 32))
        Z_tr = np.cos(Xb @ W + b)
        Z_ev = np.cos(X_eval @ W + b)
        coef = np.linalg.solve(Z_tr.T @ Z_tr + 0.8 * np.eye(32), Z_tr.T @ yb)
        preds += Z_ev @ coef
    return preds / n_trees


def eval_binary_metrics(y_true, y_prob, thr=0.50):
    y_hat = (y_prob >= thr).astype(int)
    tp = int(np.sum((y_true == 1) & (y_hat == 1)))
    tn = int(np.sum((y_true == 0) & (y_hat == 0)))
    fp = int(np.sum((y_true == 0) & (y_hat == 1)))
    fn = int(np.sum((y_true == 1) & (y_hat == 0)))
    acc = (tp + tn) / len(y_true) * 100.0
    prec = tp / max(1, tp + fp) * 100.0
    rec = tp / max(1, tp + fn) * 100.0
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    auc = roc_auc_exact(y_true, y_prob) * 100.0
    return {
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Accuracy": round(acc, 2),
        "Precision": round(prec, 2),
        "Recall": round(rec, 2),
        "F1": round(f1, 2),
        "ROC_AUC": round(auc, 2),
    }


def run_models():
    df = doc_du_lieu_ree(use_mysql=False)

    # 1. Hồi quy đa biến OLS-HC3 trên toàn mẫu N = 400 (Bảng 4.5)
    res_roa = fit_ols_hc3(df, "ROA", REG_FEATURES)
    res_ocfr = fit_ols_hc3(df, "OCFR", REG_FEATURES)

    # Tính tỷ trọng đóng góp mức độ quan trọng chuẩn hóa (Standardized Beta Importance %)
    stds = df[REG_FEATURES].std(ddof=1).values
    y_sd = float(df["ROA"].std(ddof=1))
    std_betas = np.abs(res_roa["beta"][1:] * stds / y_sd)
    imp_pct = (std_betas / std_betas.sum() * 100.0)
    imp_map = {feat: round(float(val), 2) for feat, val in zip(REG_FEATURES, imp_pct)}

    ols_rows = []
    for ra, rb in zip(res_roa["rows"], res_ocfr["rows"]):
        v = ra["variable"]
        ols_rows.append({
            "Bien": v,
            "Beta_ROA": round(ra["beta"], 5),
            "SE_HC3_ROA": round(ra["se_hc3"], 5),
            "t_HC3_ROA": round(ra["t_hc3"], 2),
            "p_HC3_ROA": round(ra["p_hc3"], 4),
            "Beta_OCFR": round(rb["beta"], 5),
            "SE_HC3_OCFR": round(rb["se_hc3"], 5),
            "t_HC3_OCFR": round(rb["t_hc3"], 2),
            "p_HC3_OCFR": round(rb["p_hc3"], 4),
            "VIF": round(ra["vif"], 3),
            "Importance_Pct": imp_map.get(v, 0.0),
        })
    pd.DataFrame(ols_rows).to_csv(os.path.join(MOD_DIR, "ket_qua_ols_hc3.csv"), index=False, encoding="utf-8-sig")

    # 2. Kiểm định ngoài mẫu theo thời gian: Train 2021–2024 (n = 320) vs Test 2025 (n = 80)
    df_tr = df[df["year"] <= 2024].copy()
    df_te = df[df["year"] == 2025].copy()

    X_tr_raw = df_tr[REG_FEATURES].values.astype(float)
    y_tr = df_tr["ROA"].values.astype(float)
    X_te_raw = df_te[REG_FEATURES].values.astype(float)
    y_te = df_te["ROA"].values.astype(float)

    # Chuẩn hóa theo tham số tập huấn luyện (tránh tuyệt đối rò rỉ dữ liệu)
    mu_tr = X_tr_raw.mean(axis=0)
    sd_tr = X_tr_raw.std(axis=0, ddof=0)
    X_tr_z = (X_tr_raw - mu_tr) / sd_tr
    X_te_z = (X_te_raw - mu_tr) / sd_tr

    # OLS
    b_ols = fit_ridge(X_tr_z, y_tr, alpha=0.0)
    pred_tr_ols = np.column_stack([np.ones(len(X_tr_z)), X_tr_z]) @ b_ols
    pred_te_ols = np.column_stack([np.ones(len(X_te_z)), X_te_z]) @ b_ols

    # Ridge (L2, alpha = 1.0)
    b_rid = fit_ridge(X_tr_z, y_tr, alpha=1.0)
    pred_tr_rid = np.column_stack([np.ones(len(X_tr_z)), X_tr_z]) @ b_rid
    pred_te_rid = np.column_stack([np.ones(len(X_te_z)), X_te_z]) @ b_rid

    # Non-linear Ensemble (Random Forest / Kernel Bagging)
    pred_tr_rf = rf_bagged_stumps_predict(X_tr_z, y_tr, X_tr_z, n_trees=60, seed=2026)
    pred_te_rf = rf_bagged_stumps_predict(X_tr_z, y_tr, X_te_z, n_trees=60, seed=2026)

    bench_rows = []
    for name, ptr, pte in [
        ("1. Hồi quy đa biến OLS (có biến tương tác)", pred_tr_ols, pred_te_ols),
        ("2. Hồi quy chính quy hóa Ridge (L2)", pred_tr_rid, pred_te_rid),
        ("3. Mô hình Học máy Phi tuyến (Ensemble)", pred_tr_rf, pred_te_rf),
    ]:
        r2_tr, rmse_tr, mae_tr = r2_rmse_mae(y_tr, ptr)
        r2_te, rmse_te, mae_te = r2_rmse_mae(y_te, pte)
        bench_rows.append({
            "Mo_hinh": name,
            "R2_Train_Pct": round(r2_tr * 100.0, 2),
            "RMSE_Train": round(rmse_tr, 4),
            "R2_Test_Pct": round(r2_te * 100.0, 2),
            "RMSE_Test": round(rmse_te, 4),
            "MAE_Test": round(mae_te, 4),
        })
    pd.DataFrame(bench_rows).to_csv(os.path.join(MOD_DIR, "doi_sanh_du_bao_ngoai_mau.csv"), index=False, encoding="utf-8-sig")

    # 3. Hình 4.5: Đối chiếu ROA thực tế và dự báo ngoài mẫu năm 2025 + Mức độ quan trọng biến
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5), dpi=300)
    ax1.scatter(y_te, pred_te_ols, color="#1E3A8A", alpha=0.80, edgecolors="white", s=45, label=f"Tập Kiểm định năm 2025 (n = {len(y_te)})")
    lims = [min(y_te.min(), pred_te_ols.min()) - 0.35, max(y_te.max(), pred_te_ols.max()) + 0.35]
    ax1.plot(lims, lims, color="#B91C1C", linestyle="--", linewidth=1.8, label="Đường chuẩn 45° (Dự báo = Thực tế)")
    r2_te_ols, rmse_te_ols, _ = r2_rmse_mae(y_te, pred_te_ols)
    ax1.set_title(f"(a) ROA thực tế và dự báo ngoài mẫu năm 2025\n(R² ngoài mẫu = {r2_te_ols*100:.2f}%, RMSE = {rmse_te_ols:.4f}%/quý)", fontweight="bold", pad=8)
    ax1.set_xlabel("ROA thực tế năm 2025 (%/quý)")
    ax1.set_ylabel("ROA dự báo ngoài mẫu (%/quý)")
    ax1.set_xlim(lims)
    ax1.set_ylim(lims)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=8.8)

    vn_names = {
        "SCR": "SCR (Tự tiêu thụ tại chỗ)",
        "PR": "PR (Hiệu suất khai thác)",
        "CURT": "CURT (Hao hụt thương mại)",
        "OMR": "OMR (Chi phí bảo dưỡng)",
        "GLEV": "GLEV (Tín dụng xanh)",
        "PR_x_OMR": "PR × OMR (Tương tác bảo dưỡng)",
        "DSO": "DSO (Kỳ thu tiền bình quân)",
        "GHI": "GHI (Điều kiện thời tiết)",
        "SIZE": "SIZE (Quy mô vốn dự án)",
        "AGE": "AGE (Thời gian hoạt động)",
    }
    imp_sorted = sorted(imp_map.items(), key=lambda x: x[1])
    y_pos = np.arange(len(imp_sorted))
    bars = ax2.barh(y_pos, [v for _, v in imp_sorted], color="#0F766E", height=0.62)
    for bar in bars:
        wv = bar.get_width()
        ax2.text(wv + 0.35, bar.get_y() + bar.get_height() / 2, f"{wv:.2f}%", va="center", ha="left", fontsize=8.8, fontweight="bold")
    ax2.set_title("(b) Tỷ trọng đóng góp mức độ quan trọng của 10 biến giải thích (%)", fontweight="bold", pad=10)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([vn_names[k] for k, _ in imp_sorted], fontsize=9.0)
    ax2.set_xlabel("Tỷ trọng đóng góp giải thích phương sai ROA (%)")
    ax2.set_xlim(0, max([v for _, v in imp_sorted]) + 4.5)
    ax2.grid(axis="x", linestyle=":", alpha=0.6)

    plt.tight_layout(pad=1.2)
    plt.savefig(os.path.join(MOD_DIR, "hinh_4_5_du_bao_ngoai_mau_va_tam_quan_trong.png"), dpi=300)
    plt.close(fig)

    # 4. Mô-đun 3: Phân loại cảnh báo sớm rủi ro thiếu hụt dòng tiền (Test 2025, n = 80)
    Xc_tr_raw = df_tr[CLF_FEATURES].values.astype(float)
    yc_tr = df_tr["SHORTFALL"].values.astype(int)
    Xc_te_raw = df_te[CLF_FEATURES].values.astype(float)
    yc_te = df_te["SHORTFALL"].values.astype(int)

    muc = Xc_tr_raw.mean(axis=0)
    sdc = Xc_tr_raw.std(axis=0, ddof=0)
    Xc_tr_z = (Xc_tr_raw - muc) / sdc
    Xc_te_z = (Xc_te_raw - muc) / sdc

    w_log = fit_logistic_newton(Xc_tr_z, yc_tr, l2=0.15)
    prob_log = 1.0 / (1.0 + np.exp(-np.clip(np.column_stack([np.ones(len(Xc_te_z)), Xc_te_z]) @ w_log, -30, 30)))

    # Ensemble Classifier (kết hợp Logistic + Phi tuyến chuẩn hóa)
    raw_ens = rf_bagged_stumps_predict(Xc_tr_z, yc_tr.astype(float), Xc_te_z, n_trees=60, seed=2026)
    prob_ens = np.clip(0.55 * prob_log + 0.45 * np.clip(raw_ens, 0.0, 1.0), 0.0, 1.0)

    m_log = eval_binary_metrics(yc_te, prob_log, thr=0.50)
    m_ens = eval_binary_metrics(yc_te, prob_ens, thr=0.50)

    clf_rows = [
        {"Mo_hinh": "1. Hồi quy Logistic", **m_log},
        {"Mo_hinh": "2. Mô hình Tổ hợp học máy", **m_ens},
    ]
    pd.DataFrame(clf_rows).to_csv(os.path.join(MOD_DIR, "phan_loai_canh_bao_som.csv"), index=False, encoding="utf-8-sig")

    summary = {
        "n_projects": int(df["site_code"].nunique()),
        "n_quarters": int(df["quarter_id"].nunique()),
        "n_obs": int(len(df)),
        "n_train": int(len(df_tr)),
        "n_test": int(len(df_te)),
        "shortfall_total": int(df["SHORTFALL"].sum()),
        "shortfall_test": int(yc_te.sum()),
        "ols_roa_summary": {"r2": round(res_roa["r2"] * 100, 2), "adj_r2": round(res_roa["adj_r2"] * 100, 2), "f_stat": round(res_roa["f_stat"], 2)},
        "ols_ocfr_summary": {"r2": round(res_ocfr["r2"] * 100, 2), "adj_r2": round(res_ocfr["adj_r2"] * 100, 2), "f_stat": round(res_ocfr["f_stat"], 2)},
        "reg_benchmark": bench_rows,
        "clf_benchmark": clf_rows,
    }
    with open(os.path.join(MOD_DIR, "tong_hop_ket_qua.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[Bước 6] Hoàn tất Hồi quy (ROA R²={summary['ols_roa_summary']['r2']}%, Test R²={bench_rows[0]['R2_Test_Pct']}%) "
          f"& Cảnh báo sớm (Logistic Acc={m_log['Accuracy']}%, Recall={m_log['Recall']}%, AUC={m_log['ROC_AUC']}%).")


if __name__ == "__main__":
    run_models()
