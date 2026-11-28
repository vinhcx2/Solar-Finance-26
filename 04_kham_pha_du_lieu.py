"""
04_kham_pha_du_lieu.py
Phân tích khám phá dữ liệu (EDA) trên 20 dự án REE Solar × 20 quý (2021Q1–2025Q4) = 400 quan sát.
Xuất bảng thống kê mô tả, ma trận tương quan (.csv) và 2 biểu đồ sắc nét chuẩn font Times New Roman/Serif (.png).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from cong_cu import doc_du_lieu_ree

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EDA_DIR = os.path.join(BASE_DIR, "ket_qua", "eda")
os.makedirs(EDA_DIR, exist_ok=True)

# Ưu tiên font Times New Roman (Windows/macOS) hoặc Liberation Serif (Linux)
plt.rcParams["font.family"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
plt.rcParams["font.size"] = 10.5

VARS = ["ROA", "OCFR", "PR", "OMR", "SCR", "CURT", "GLEV", "SIZE", "AGE", "DSO", "GHI"]


def run_eda():
    df = doc_du_lieu_ree(use_mysql=False)

    # 1. Bảng thống kê mô tả (Bảng 4.1)
    desc_rows = []
    for v in VARS:
        s = df[v].astype(float)
        desc_rows.append({
            "Bien": v,
            "Mean": round(float(s.mean()), 2),
            "SD": round(float(s.std(ddof=1)), 2),
            "Min": round(float(s.min()), 2),
            "Q25": round(float(s.quantile(0.25)), 2),
            "Median": round(float(s.median()), 2),
            "Q75": round(float(s.quantile(0.75)), 2),
            "Max": round(float(s.max()), 2),
            "Skew": round(float(stats.skew(s)), 2),
            "Kurt": round(float(stats.kurtosis(s)), 2),
        })
    desc_df = pd.DataFrame(desc_rows)
    desc_df.to_csv(os.path.join(EDA_DIR, "thong_ke_mo_ta.csv"), index=False, encoding="utf-8-sig")

    # 2. Ma trận tương quan Pearson (Bảng 4.2)
    corr_df = df[VARS].corr().round(2)
    corr_df.to_csv(os.path.join(EDA_DIR, "ma_tran_tuong_quan.csv"), encoding="utf-8-sig")

    # 3. Hình 4.1: Phân phối ROA và xu hướng ROA, OCFR qua 20 quý (2021Q1–2025Q4)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), dpi=300)
    roa_vals = df["ROA"].values
    ax1.hist(roa_vals, bins=16, color="#2B4C7E", edgecolor="white", alpha=0.90)
    ax1.axvline(np.mean(roa_vals), color="#B91C1C", linestyle="--", linewidth=1.8, label=f"Trung bình: {np.mean(roa_vals):.2f}%/quý")
    ax1.axvline(np.median(roa_vals), color="#0F766E", linestyle="-.", linewidth=1.8, label=f"Trung vị: {np.median(roa_vals):.2f}%/quý")
    ax1.set_title("(a) Phân phối tần suất tỷ suất sinh lời ROA (N = 400)", fontweight="bold", pad=10)
    ax1.set_xlabel("Tỷ suất sinh lời trên tài sản dự án - ROA (%/quý)")
    ax1.set_ylabel("Số lượng quan sát (quý)")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=9.2)

    q_grp = df.groupby("quarter_id").agg(
        roa_mean=("ROA", "mean"),
        roa_q25=("ROA", lambda x: np.percentile(x, 25)),
        roa_q75=("ROA", lambda x: np.percentile(x, 75)),
        ocfr_mean=("OCFR", "mean"),
    ).reset_index()
    q_grp.to_csv(os.path.join(EDA_DIR, "xu_huong_20_quy.csv"), index=False, encoding="utf-8-sig")

    x_idx = np.arange(len(q_grp))
    ax2.plot(x_idx, q_grp["ocfr_mean"], marker="s", color="#0F766E", linewidth=2.0, markersize=4.2, label="OCFR trung bình (%/quý)")
    ax2.plot(x_idx, q_grp["roa_mean"], marker="o", color="#1E3A8A", linewidth=2.0, markersize=4.2, label="ROA trung bình (%/quý)")
    ax2.fill_between(x_idx, q_grp["roa_q25"], q_grp["roa_q75"], color="#93C5FD", alpha=0.30, label="Dải phân vị Q25–Q75 của ROA")
    ax2.set_title("(b) Diễn biến ROA và OCFR trung bình qua 20 quý (2021–2025)", fontweight="bold", pad=10)
    ax2.set_xlabel("Kỳ quan sát theo quý (2021Q1–2025Q4)")
    ax2.set_ylabel("Tỷ suất (%/quý)")
    ax2.set_xticks(x_idx[::2])
    ax2.set_xticklabels(q_grp["quarter_id"].iloc[::2], rotation=35, ha="right", fontsize=8.8)
    ax2.set_ylim(1.5, 9.8)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8.8)

    plt.tight_layout(pad=1.2)
    plt.savefig(os.path.join(EDA_DIR, "hinh_4_1_phan_phoi_xu_huong.png"), dpi=300)
    plt.close(fig)

    # 4. Hình 4.2: Biểu đồ nhiệt Ma trận tương quan Pearson
    fig, ax = plt.subplots(figsize=(8.8, 6.8), dpi=300)
    mat = corr_df.values
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(VARS)))
    ax.set_yticks(np.arange(len(VARS)))
    ax.set_xticklabels(VARS, fontweight="bold", fontsize=9.5)
    ax.set_yticklabels(VARS, fontweight="bold", fontsize=9.5)
    ax.set_title("Ma trận hệ số tương quan cặp Pearson giữa 11 biến nghiên cứu (N = 400)", fontweight="bold", pad=12)
    for i in range(len(VARS)):
        for j in range(len(VARS)):
            val = mat[i, j]
            col = "white" if abs(val) >= 0.55 else "#111827"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=col, fontsize=8.8, fontweight="bold" if i == j else "normal")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Hệ số tương quan Pearson (r)", fontsize=9.5)
    plt.tight_layout(pad=1.0)
    plt.savefig(os.path.join(EDA_DIR, "hinh_4_2_ma_tran_tuong_quan.png"), dpi=300)
    plt.close(fig)

    print("[Bước 4] Hoàn tất EDA (20 dự án × 20 quý = 400 quan sát). Đã lưu CSV và Hình 4.1, 4.2 tại ket_qua/eda/.")


if __name__ == "__main__":
    run_eda()
