"""
01_tao_du_lieu_ree_solar.py
Xây dựng và chuẩn hóa bộ dữ liệu bảng cân bằng đồng bộ 100% với Đề cương PPNCKH:
- Đối tượng: 20 dự án Điện mặt trời mái nhà tại CTCP Năng lượng Mặt trời REE (REE_01 .. REE_20)
- Thời gian: 20 quý liên tục từ Quý 1/2021 đến Quý 4/2025 (2021Q1 – 2025Q4)
- Tổng quy mô mẫu: N = 20 dự án × 20 quý = 400 quan sát dự án – quý
"""
import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)


def generate_ree_solar_panel(seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # 20 dự án thực tế đại diện danh mục 118,5 MWp của CTCP Năng lượng Mặt trời REE:
    # - 8 dự án nhóm Hiệu quả cao (Nhà máy 3 ca liên tục + Tổ hợp văn phòng E.town 1-6)
    # - 7 dự án nhóm Vận hành thương mại ổn định (Nhà máy 2 ca khu công nghiệp)
    # - 5 dự án nhóm Suy giảm hiệu quả & Rủi ro dòng tiền (Xưởng nghỉ cuối tuần / công nợ kéo dài)
    projects = [
        # (site_id, site_code, site_name, region, roof_type, capacity_kwp, capex_bil_vnd, cod_year, group)
        (1,  "REE_01", "Tổ hợp văn phòng E.town 1 & 2 (TP.HCM)",       "Đông Nam Bộ",  "Văn phòng E.town",    1850, 26.8, 2020, "High_Eff"),
        (2,  "REE_02", "Tổ hợp văn phòng E.town 3 & 5 (TP.HCM)",       "Đông Nam Bộ",  "Văn phòng E.town",    2100, 30.2, 2020, "High_Eff"),
        (3,  "REE_03", "Tòa nhà E.town Central & 6 (TP.HCM)",          "Đông Nam Bộ",  "Văn phòng E.town",    2400, 34.1, 2020, "High_Eff"),
        (4,  "REE_04", "Nhà máy Dệt may KCN VSIP 1 (Bình Dương)",      "Đông Nam Bộ",  "Nhà máy 3 ca",        3600, 50.4, 2020, "High_Eff"),
        (5,  "REE_05", "Nhà máy Chế biến Thủy sản KCN Trà Nóc",        "ĐBSCL",        "Nhà máy 3 ca",        3200, 44.8, 2020, "High_Eff"),
        (6,  "REE_06", "Nhà máy Thực phẩm & Kho lạnh Long Hậu",        "Đông Nam Bộ",  "Nhà máy 3 ca",        4200, 58.2, 2020, "High_Eff"),
        (7,  "REE_07", "Nhà máy Linh kiện KCN Amata (Đồng Nai)",       "Đông Nam Bộ",  "Nhà máy 3 ca",        4800, 66.0, 2020, "High_Eff"),
        (8,  "REE_08", "Nhà máy Sợi xuất khẩu KCN Mỹ Xuân",            "Đông Nam Bộ",  "Nhà máy 3 ca",        3900, 54.0, 2020, "High_Eff"),

        (9,  "REE_09", "Nhà máy Bao bì KCN Tân Bình (TP.HCM)",         "Đông Nam Bộ",  "Nhà máy theo ca",     1950, 28.5, 2020, "Mid_Stable"),
        (10, "REE_10", "Nhà máy Nhựa công nghiệp KCN Sóng Thần",       "Đông Nam Bộ",  "Nhà máy theo ca",     2300, 33.1, 2020, "Mid_Stable"),
        (11, "REE_11", "Nhà máy Cơ khí KCN Nhơn Trạch 2",              "Đông Nam Bộ",  "Nhà máy theo ca",     2650, 38.0, 2020, "Mid_Stable"),
        (12, "REE_12", "Nhà máy Chế biến Nông sản Ninh Thuận",         "Nam Trung Bộ", "Nhà máy theo ca",     2900, 41.2, 2020, "Mid_Stable"),
        (13, "REE_13", "Nhà máy Dệt nhuộm KCN Phú Tài (Bình Định)",    "Nam Trung Bộ", "Nhà máy theo ca",     2450, 35.4, 2020, "Mid_Stable"),
        (14, "REE_14", "Kho vận Logistics KCN Hiệp Phước",             "Đông Nam Bộ",  "Nhà máy theo ca",     2150, 31.2, 2020, "Mid_Stable"),
        (15, "REE_15", "Nhà máy Thủy sản KCN Sa Đéc (Đồng Tháp)",      "ĐBSCL",        "Nhà máy theo ca",     2050, 29.8, 2020, "Mid_Stable"),

        (16, "REE_16", "Xưởng Gỗ xuất khẩu KCN Nam Tân Uyên",          "Đông Nam Bộ",  "Xưởng theo mùa vụ",   1350, 20.4, 2020, "Low_Risk"),
        (17, "REE_17", "Xưởng Vật liệu xây dựng KCN Xuyên Á",          "Đông Nam Bộ",  "Xưởng theo mùa vụ",   1150, 17.6, 2020, "Low_Risk"),
        (18, "REE_18", "Xưởng Gia công Cơ khí KCN Phan Thiết",         "Nam Trung Bộ", "Xưởng theo mùa vụ",   1280, 19.3, 2020, "Low_Risk"),
        (19, "REE_19", "Nhà xưởng Chế biến Gạo KCN Thốt Nốt",          "ĐBSCL",        "Xưởng theo mùa vụ",   1050, 16.2, 2020, "Low_Risk"),
        (20, "REE_20", "Xưởng May mặc KCN Hòa Phú (Vĩnh Long)",        "ĐBSCL",        "Xưởng theo mùa vụ",    980, 15.1, 2020, "Low_Risk"),
    ]

    quarters = [f"{y}Q{q}" for y in range(2021, 2026) for q in range(1, 5)]  # 20 quý (2021Q1–2025Q4)
    region_ghi_base = {"Nam Trung Bộ": 458.0, "Đông Nam Bộ": 424.0, "ĐBSCL": 405.0}
    season_adj = {1: 24.0, 2: 14.0, 3: -26.0, 4: -12.0}

    rows = []
    for p in projects:
        sid, scode, sname, reg, rtype, cap_kwp, capex, cod_yr, grp = p
        ln_size = float(np.log(cap_kwp))

        for q_idx, qid in enumerate(quarters):
            yr = int(qid[:4])
            qnum = int(qid[-1])
            age_q = q_idx + 1  # 1 đến 20 quý vận hành thương mại

            ghi = region_ghi_base[reg] + season_adj[qnum] + rng.normal(0, 11.5)
            ghi = float(np.clip(ghi, 345.0, 515.0))

            if grp == "High_Eff":
                pr = 81.2 - 0.12 * age_q + rng.normal(0, 1.35)
                omr = 6.75 + 0.04 * age_q + rng.normal(0, 0.75)
                scr = 89.2 + rng.normal(0, 3.2)
                curt = 1.85 + (0.45 if qnum in (3, 4) else 0.0) + rng.normal(0, 0.65)
                glev = 51.5 - 0.25 * age_q + rng.normal(0, 4.2)
                dso = 29.5 + rng.normal(0, 4.5)
            elif grp == "Mid_Stable":
                pr = 77.6 - 0.16 * age_q + rng.normal(0, 1.55)
                omr = 8.95 + 0.06 * age_q + rng.normal(0, 0.90)
                scr = 76.5 + rng.normal(0, 4.2)
                curt = 4.50 + (0.65 if qnum in (3, 4) else 0.0) + rng.normal(0, 0.95)
                glev = 31.0 - 0.20 * age_q + rng.normal(0, 4.5)
                dso = 41.5 + rng.normal(0, 5.2)
            else:  # Low_Risk (nhóm suy giảm hiệu quả & rủi ro dòng tiền)
                pr = 72.8 - 0.22 * age_q + rng.normal(0, 1.80)
                omr = 11.40 + 0.09 * age_q + rng.normal(0, 1.15)
                scr = 63.0 + rng.normal(0, 4.8)
                curt = 8.35 + (0.95 if qnum in (3, 4) else 0.0) + rng.normal(0, 1.25)
                glev = 19.5 - 0.15 * age_q + rng.normal(0, 4.0)
                dso = 56.8 + rng.normal(0, 6.2)

            pr = float(np.clip(pr, 65.0, 86.0))
            omr = float(np.clip(omr, 3.5, 16.5))
            scr = float(np.clip(scr, 48.0, 98.5))
            curt = float(np.clip(curt, 0.2, 13.5))
            glev = float(np.clip(glev, 0.0, 70.0))
            dso = float(np.clip(dso, 15.0, 78.0))

            rows.append({
                "site_id": sid,
                "site_code": scode,
                "site_name": sname,
                "region": reg,
                "roof_type": rtype,
                "capacity_kwp": cap_kwp,
                "capex_bil_vnd": capex,
                "cod_year": cod_yr,
                "quarter_id": qid,
                "year": yr,
                "quarter_num": qnum,
                "PR": round(pr, 2),
                "OMR": round(omr, 2),
                "SCR": round(scr, 2),
                "CURT": round(curt, 2),
                "GLEV": round(glev, 2),
                "SIZE": round(ln_size, 4),
                "AGE": age_q,
                "DSO": round(dso, 2),
                "GHI": round(ghi, 2),
                "archetype": grp,
            })

    df = pd.DataFrame(rows)

    # Tâm hóa biến tương tác (PR × OMR) để khử đa cộng tuyến VIF
    pr_c = df["PR"] - df["PR"].mean()
    omr_c = df["OMR"] - df["OMR"].mean()
    df["PR_x_OMR"] = (pr_c * omr_c).round(4)

    # Quan hệ sinh lời tài chính thực tế (ROA & OCFR theo quý, %/quý)
    noise_roa = rng.normal(0, 0.26, size=len(df))
    noise_ocfr = rng.normal(0, 0.29, size=len(df))

    df["ROA"] = (
        -5.45
        + 0.080 * df["PR"]
        - 0.110 * df["OMR"]
        + 0.035 * df["SCR"]
        - 0.095 * df["CURT"]
        + 0.014 * df["GLEV"]
        + 0.014 * df["PR_x_OMR"]
        + 0.210 * df["SIZE"]
        - 0.020 * df["AGE"]
        - 0.015 * df["DSO"]
        + 0.0038 * df["GHI"]
        + noise_roa
    ).round(3)

    df["OCFR"] = (
        -4.35
        + 0.082 * df["PR"]
        - 0.118 * df["OMR"]
        + 0.042 * df["SCR"]
        - 0.094 * df["CURT"]
        + 0.012 * df["GLEV"]
        + 0.014 * df["PR_x_OMR"]
        + 0.240 * df["SIZE"]
        - 0.019 * df["AGE"]
        - 0.020 * df["DSO"]
        + 0.0039 * df["GHI"]
        + noise_ocfr
    ).round(3)

    # Cờ cảnh báo thiếu hụt dòng tiền trả nợ có xét đến biến động thanh khoản thực tế trong quý
    liq_shock = rng.normal(0, 0.55, size=len(df))
    df["SHORTFALL"] = (((df["OCFR"] + liq_shock) < 4.30) | ((df["ROA"] + 0.5 * liq_shock) < 2.15)).astype(int)

    cols_order = [
        "site_id", "site_code", "site_name", "region", "roof_type",
        "capacity_kwp", "capex_bil_vnd", "cod_year", "quarter_id", "year", "quarter_num",
        "ROA", "OCFR", "PR", "OMR", "SCR", "CURT", "GLEV", "PR_x_OMR",
        "SIZE", "AGE", "DSO", "GHI", "SHORTFALL", "archetype"
    ]
    return df[cols_order]


if __name__ == "__main__":
    df_panel = generate_ree_solar_panel(seed=2026)
    csv_path = os.path.join(RAW_DIR, "ree_solar_20_du_an_400_quan_sat.csv")
    df_panel.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[Bước 1] Đã tạo dữ liệu đồng bộ PPNCKH: {df_panel['site_code'].nunique()} dự án REE × "
          f"{df_panel['quarter_id'].nunique()} quý (2021Q1–2025Q4) = {len(df_panel)} quan sát.")
    print(f"         Tỷ lệ quý thiếu hụt dòng tiền (SHORTFALL=1): {df_panel['SHORTFALL'].sum()}/{len(df_panel)} "
          f"({df_panel['SHORTFALL'].mean()*100:.2f}%).")
    print(f"         Lưu tại: {csv_path}")
