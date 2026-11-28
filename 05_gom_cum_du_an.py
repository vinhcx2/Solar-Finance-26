"""
05_gom_cum_du_an.py
Mô-đun 1: Gom cụm không giám sát K-Means++ (K = 2..7) và đối chứng Gom cụm phân cấp Ward
trên 400 quan sát quý (20 dự án REE Solar × 20 quý 2021Q1–2025Q4).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, fcluster
from cong_cu import doc_du_lieu_ree, zscore_matrix, kmeans_pp, silhouette_score_exact

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CL_DIR = os.path.join(BASE_DIR, "ket_qua", "gom_cum")
os.makedirs(CL_DIR, exist_ok=True)

plt.rcParams["font.family"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
plt.rcParams["font.size"] = 10.5

CLUSTER_FEATURES = ["PR", "OMR", "SCR", "CURT", "GLEV", "DSO", "ROA", "OCFR"]


def run_clustering():
    df = doc_du_lieu_ree(use_mysql=False)
    Z, _, _ = zscore_matrix(df[CLUSTER_FEATURES].values.astype(float))

    # 1. Đánh giá số cụm K từ 2 đến 7 (WCSS & Silhouette)
    eval_rows = []
    best_labels_k3 = None
    for k in range(2, 8):
        labels, _, inertia = kmeans_pp(Z, k=k, n_init=50, seed=2026)
        sil = silhouette_score_exact(Z, labels)
        eval_rows.append({"K": k, "WCSS": round(inertia, 2), "Silhouette": round(sil, 4)})
        if k == 3:
            best_labels_k3 = labels

    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(os.path.join(CL_DIR, "chon_k_toi_uu.csv"), index=False, encoding="utf-8-sig")

    # Sắp xếp nhãn cụm theo ROA trung bình giảm dần: Cụm 0 (Hiệu quả cao), Cụm 1 (Ổn định), Cụm 2 (Rủi ro cao)
    df["raw_c"] = best_labels_k3
    order = df.groupby("raw_c")["ROA"].mean().sort_values(ascending=False).index.tolist()
    remap = {old_c: new_c for new_c, old_c in enumerate(order)}
    df["Cluster_KMeans"] = df["raw_c"].map(remap)

    # Đối chứng Gom cụm phân cấp Ward (K = 3)
    Z_ward = linkage(Z, method="ward")
    ward_raw = fcluster(Z_ward, t=3, criterion="maxclust")
    df["raw_w"] = ward_raw
    w_order = df.groupby("raw_w")["ROA"].mean().sort_values(ascending=False).index.tolist()
    w_remap = {old_c: new_c for new_c, old_c in enumerate(w_order)}
    df["Cluster_Ward"] = df["raw_w"].map(w_remap)
    agreement_pct = float((df["Cluster_KMeans"] == df["Cluster_Ward"]).mean() * 100.0)

    # Hồ sơ đặc tính 3 cụm (Bảng 4.4)
    prof_rows = []
    for c_id in [0, 1, 2]:
        sub = df[df["Cluster_KMeans"] == c_id]
        prof_rows.append({
            "Cluster": c_id,
            "Count": int(len(sub)),
            "Share_Pct": round(len(sub) / len(df) * 100.0, 2),
            "ROA": round(float(sub["ROA"].mean()), 2),
            "OCFR": round(float(sub["OCFR"].mean()), 2),
            "PR": round(float(sub["PR"].mean()), 2),
            "OMR": round(float(sub["OMR"].mean()), 2),
            "SCR": round(float(sub["SCR"].mean()), 2),
            "CURT": round(float(sub["CURT"].mean()), 2),
            "GLEV": round(float(sub["GLEV"].mean()), 2),
            "DSO": round(float(sub["DSO"].mean()), 2),
            "Shortfall_Rate_Pct": round(float(sub["SHORTFALL"].mean() * 100.0), 2),
            "Ward_Agreement_Pct": round(agreement_pct, 2),
        })
    prof_df = pd.DataFrame(prof_rows)
    prof_df.to_csv(os.path.join(CL_DIR, "ho_so_3_cum_ree.csv"), index=False, encoding="utf-8-sig")

    # Lưu bảng dữ liệu có nhãn cụm
    df.drop(columns=["raw_c", "raw_w"]).to_csv(
        os.path.join(CL_DIR, "du_lieu_co_nhan_cum.csv"), index=False, encoding="utf-8-sig"
    )

    # 2. Hình 4.3: Phương pháp Khuỷu tay (WCSS) và Hệ số Bóng (Silhouette)
    ks = eval_df["K"].values
    wcss = eval_df["WCSS"].values
    sils = eval_df["Silhouette"].values

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=300)
    ax1.plot(ks, wcss, marker="o", color="#1E3A8A", linewidth=2.2, markersize=6.5)
    ax1.axvline(3, color="#B91C1C", linestyle="--", linewidth=1.6, label="Điểm gãy tối ưu K = 3")
    offsets_1 = {2: (24, -4), 3: (-24, -14), 4: (0, 9), 5: (0, 9), 6: (0, 9), 7: (0, 9)}
    for k_v, in_v in zip(ks, wcss):
        dx, dy = offsets_1[int(k_v)]
        ax1.annotate(f"{in_v:.1f}", (k_v, in_v), textcoords="offset points", xytext=(dx, dy),
                     ha="center", fontsize=8.8, fontweight="bold" if k_v == 3 else "normal")
    ax1.set_title("(a) Phương pháp Khuỷu tay (Tổng phương sai nội cụm WCSS)", fontweight="bold", pad=10)
    ax1.set_xlabel("Số cụm K")
    ax1.set_ylabel("WCSS")
    ax1.set_xlim(1.6, 7.4)
    ax1.set_ylim(min(wcss) - 120, max(wcss) + 140)
    ax1.set_xticks(ks)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=9.2)

    sil_k3 = float(eval_df.loc[eval_df["K"] == 3, "Silhouette"].iloc[0])
    ax2.plot(ks, sils, marker="s", color="#0F766E", linewidth=2.2, markersize=6.5)
    ax2.axvline(3, color="#B91C1C", linestyle="--", linewidth=1.6, label=f"K = 3 (Silhouette = {sil_k3:.4f})")
    offsets_2 = {2: (0, 9), 3: (-26, 7), 4: (20, 5), 5: (20, 5), 6: (0, 9), 7: (0, 9)}
    for k_v, s_v in zip(ks, sils):
        dx, dy = offsets_2[int(k_v)]
        ax2.annotate(f"{s_v:.4f}", (k_v, s_v), textcoords="offset points", xytext=(dx, dy),
                     ha="center", fontsize=8.8, fontweight="bold" if k_v == 3 else "normal")
    ax2.set_title("(b) Chỉ số Hệ số Bóng (Silhouette Score) theo số cụm K", fontweight="bold", pad=10)
    ax2.set_xlabel("Số cụm K")
    ax2.set_ylabel("Giá trị Silhouette trung bình")
    ax2.set_xlim(1.6, 7.4)
    ax2.set_ylim(max(0.05, min(sils) - 0.05), max(sils) + 0.07)
    ax2.set_xticks(ks)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=9.2)

    plt.tight_layout(pad=1.2)
    plt.savefig(os.path.join(CL_DIR, "hinh_4_3_chon_k_silhouette.png"), dpi=300)
    plt.close(fig)

    # 3. Hình 4.4: Đối sánh hồ sơ 3 cụm dự án REE Solar
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5), dpi=300)
    c_names = [
        f"Cụm 0: Hiệu quả cao\n(n = {prof_rows[0]['Count']} | {prof_rows[0]['Share_Pct']:.1f}%)",
        f"Cụm 1: Ổn định\n(n = {prof_rows[1]['Count']} | {prof_rows[1]['Share_Pct']:.1f}%)",
        f"Cụm 2: Rủi ro cao\n(n = {prof_rows[2]['Count']} | {prof_rows[2]['Share_Pct']:.1f}%)",
    ]
    x_c = np.arange(3)
    w = 0.25

    b1 = ax1.bar(x_c - w, [r["ROA"] for r in prof_rows], width=w, color="#1E3A8A", label="ROA (%/quý)")
    b2 = ax1.bar(x_c, [r["OCFR"] for r in prof_rows], width=w, color="#0F766E", label="OCFR (%/quý)")
    b3 = ax1.bar(x_c + w, [r["OMR"] for r in prof_rows], width=w, color="#D97706", label="Chi phí OMR (% DT)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.22, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax1.set_title("(a) Hiệu quả sinh lời (ROA, OCFR) và Tỷ lệ chi phí bảo dưỡng (OMR)", fontweight="bold", pad=10)
    ax1.set_xticks(x_c)
    ax1.set_xticklabels(c_names, fontsize=9.0)
    ax1.set_ylabel("Tỷ lệ phần trăm (%)")
    ax1.set_ylim(0, max([r["OMR"] for r in prof_rows]) + 2.8)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=8.8)

    b4 = ax2.bar(x_c - w, [r["PR"] for r in prof_rows], width=w, color="#2563EB", label="Hiệu suất khai thác PR (%)")
    b5 = ax2.bar(x_c, [r["SCR"] for r in prof_rows], width=w, color="#16A34A", label="Tự tiêu thụ tại chỗ SCR (%)")
    b6 = ax2.bar(x_c + w, [r["GLEV"] for r in prof_rows], width=w, color="#7C3AED", label="Tín dụng xanh GLEV (%)")
    for bars in (b4, b5, b6):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.set_title("(b) Hiệu suất khai thác (PR), Tự tiêu thụ (SCR) và Tín dụng xanh (GLEV)", fontweight="bold", pad=10)
    ax2.set_xticks(x_c)
    ax2.set_xticklabels(c_names, fontsize=9.0)
    ax2.set_ylabel("Tỷ lệ phần trăm (%)")
    ax2.set_ylim(0, 108)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8.8)

    plt.tight_layout(pad=1.2)
    plt.savefig(os.path.join(CL_DIR, "hinh_4_4_ho_so_3_cum.png"), dpi=300)
    plt.close(fig)

    print(f"[Bước 5] Hoàn tất Gom cụm K-Means++ (K=3, Silhouette={sil_k3:.4f}, tương đồng Ward={agreement_pct:.2f}%).")


if __name__ == "__main__":
    run_clustering()
