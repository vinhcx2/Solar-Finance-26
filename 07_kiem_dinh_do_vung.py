"""
07_kiem_dinh_do_vung.py
Kiểm định độ vững của kết quả ước lượng và mô phỏng 4 kịch bản điều hành tài chính (theo chuẩn bài mẫu):
1. Toàn mẫu 20 dự án REE Solar (N = 400).
2. Nhóm 17 dự án nhà máy khu công nghiệp (loại trừ 3 tòa nhà văn phòng e.town 1-6, n = 340).
3. Giai đoạn hậu đại dịch 2021–2023 (n = 240) so với giai đoạn chính sách mới 2024–2025 (n = 160).
4. Phân tích độ nhạy 4 kịch bản quản trị kinh doanh (Bảng 4.8).
"""
import os
import numpy as np
import pandas as pd
from cong_cu import doc_du_lieu_ree, fit_ols_hc3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROB_DIR = os.path.join(BASE_DIR, "ket_qua", "do_vung")
os.makedirs(ROB_DIR, exist_ok=True)

REG_FEATURES = ["PR", "OMR", "SCR", "CURT", "GLEV", "PR_x_OMR", "SIZE", "AGE", "DSO", "GHI"]


def run_robustness():
    df = doc_du_lieu_ree(use_mysql=False)

    subsets = [
        ("1. Toàn mẫu chuẩn (20 dự án REE, 2021–2025)", df),
        ("2. Chỉ xét 17 dự án nhà máy KCN (bỏ 3 tòa e.town)", df[df["roof_type"] != "Văn phòng e.town"]),
        ("3. Giai đoạn 2021–2023 (12 quý đầu)", df[df["year"] <= 2023]),
        ("4. Giai đoạn 2024–2025 (8 quý áp dụng cơ chế mới)", df[df["year"] >= 2024]),
    ]

    rob_rows = []
    for label, sub in subsets:
        res = fit_ols_hc3(sub, "ROA", REG_FEATURES)
        rmap = {r["variable"]: r for r in res["rows"]}
        rob_rows.append({
            "Cau_hinh_kiem_dinh": label,
            "So_quan_sat": int(len(sub)),
            "R2_Pct": round(res["r2"] * 100.0, 2),
            "Beta_SCR": round(rmap["SCR"]["beta"], 4),
            "Beta_PR": round(rmap["PR"]["beta"], 4),
            "Beta_CURT": round(rmap["CURT"]["beta"], 4),
            "Beta_PR_x_OMR": round(rmap["PR_x_OMR"]["beta"], 4),
            "p_PR_x_OMR": round(rmap["PR_x_OMR"]["p_hc3"], 4),
            "Beta_GLEV": round(rmap["GLEV"]["beta"], 4),
        })
    pd.DataFrame(rob_rows).to_csv(os.path.join(ROB_DIR, "kiem_dinh_do_vung.csv"), index=False, encoding="utf-8-sig")

    # Mô phỏng 4 kịch bản điều hành tài chính (dùng chính hệ số OLS-HC3 toàn mẫu)
    res_roa = fit_ols_hc3(df, "ROA", REG_FEATURES)
    res_ocfr = fit_ols_hc3(df, "OCFR", REG_FEATURES)
    b_roa = res_roa["beta"]
    b_ocfr = res_ocfr["beta"]

    def sim_df(df_mod):
        X = np.column_stack([np.ones(len(df_mod)), df_mod[REG_FEATURES].values.astype(float)])
        r_hat = X @ b_roa
        o_hat = X @ b_ocfr
        sf_hat = ((o_hat < 4.25) | ((r_hat < 2.20) & (df_mod["DSO"].values > 52.0))).mean() * 100.0
        return round(float(r_hat.mean()), 2), round(float(o_hat.mean()), 2), round(float(sf_hat), 2)

    df_s1 = df.copy()
    mask_low = df_s1["archetype"] == "Low_Risk"
    df_s1.loc[mask_low, "PR"] = np.clip(df_s1.loc[mask_low, "PR"] + 5.0, 65.0, 86.0)
    df_s1.loc[mask_low, "OMR"] = np.clip(df_s1.loc[mask_low, "OMR"] - 2.2, 3.5, 16.5)
    df_s1["PR_x_OMR"] = (df_s1["PR"] - df["PR"].mean()) * (df_s1["OMR"] - df["OMR"].mean())

    df_s2 = df.copy()
    df_s2["SCR"] = np.clip(df_s2["SCR"] + 8.0, 48.0, 98.5)
    df_s2["CURT"] = np.clip(df_s2["CURT"] - 2.5, 0.2, 13.5)

    df_s3 = df.copy()
    mask_m = df_s3["archetype"] != "High_Eff"
    df_s3.loc[mask_m, "GLEV"] = np.clip(df_s3.loc[mask_m, "GLEV"] + 15.0, 0.0, 70.0)
    df_s3["DSO"] = np.minimum(df_s3["DSO"], 35.0)

    scen_rows = []
    for s_name, d_sc in [
        ("Kịch bản 0: Cơ sở thực tế (2021–2025)", df),
        ("Kịch bản 1: Chuẩn hóa bảo dưỡng định kỳ cho Cụm 2", df_s1),
        ("Kịch bản 2: Mở rộng tự tiêu thụ tại chỗ (DPPA) & giảm CURT", df_s2),
        ("Kịch bản 3: Tăng vốn vay tín dụng xanh & rút ngắn DSO ≤ 35 ngày", df_s3),
    ]:
        r_m, o_m, sf_m = sim_df(d_sc)
        scen_rows.append({
            "Kich_ban": s_name,
            "ROA_ky_vong_pct": r_m,
            "OCFR_ky_vong_pct": o_m,
            "Ty_le_rui_ro_pct": sf_m,
        })
    pd.DataFrame(scen_rows).to_csv(os.path.join(ROB_DIR, "mo_phong_kich_ban.csv"), index=False, encoding="utf-8-sig")
    print("[Bước 7] Hoàn tất Kiểm định độ vững (4 cấu hình) và Mô phỏng 4 kịch bản tại ket_qua/do_vung/.")


if __name__ == "__main__":
    run_robustness()
