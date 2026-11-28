"""
03_nap_du_lieu_mysql.py
Nạp dữ liệu 20 dự án REE Solar (400 quan sát quý 2021Q1–2025Q4) vào MySQL 8.0.
Thông tin kết nối lấy từ tệp .env (không đưa lên GitHub).
"""
import os
import pandas as pd

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "data", "raw", "ree_solar_20_du_an_400_quan_sat.csv")


def load_to_mysql():
    df = pd.read_csv(CSV_PATH)
    try:
        import mysql.connector
    except ImportError:
        print("[Cảnh báo] Chưa cài mysql-connector-python. Chạy: pip install mysql-connector-python")
        return

    conn = mysql.connector.connect(
        host=os.getenv("MYSQL_HOST", "localhost"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        user=os.getenv("MYSQL_USER", "root"),
        password=os.getenv("MYSQL_PASSWORD", ""),
        database=os.getenv("MYSQL_DB", "tieu_luan_ree_solar"),
    )
    cur = conn.cursor()

    # 1. Nạp bảng solar_projects (20 dự án)
    proj_df = df[["site_id", "site_code", "site_name", "region", "roof_type", "capacity_kwp", "capex_bil_vnd", "cod_year"]].drop_duplicates()
    sql_proj = """
        INSERT INTO solar_projects (site_id, site_code, site_name, region, roof_type, capacity_kwp, capex_bil_vnd, cod_year)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON DUPLICATE KEY UPDATE site_name = VALUES(site_name), capacity_kwp = VALUES(capacity_kwp)
    """
    cur.executemany(sql_proj, [tuple(r) for r in proj_df.itertuples(index=False, name=None)])

    # 2. Nạp bảng ops_quarterly (400 quan sát)
    ops_df = df[["site_id", "quarter_id", "year", "quarter_num", "AGE", "PR", "SCR", "CURT", "GHI"]]
    sql_ops = """
        INSERT INTO ops_quarterly (site_id, quarter_id, year_num, quarter_num, age_quarters, pr_pct, scr_pct, curt_pct, ghi_index)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON DUPLICATE KEY UPDATE pr_pct = VALUES(pr_pct), scr_pct = VALUES(scr_pct), curt_pct = VALUES(curt_pct)
    """
    cur.executemany(sql_ops, [tuple(r) for r in ops_df.itertuples(index=False, name=None)])

    # 3. Nạp bảng fin_quarterly (400 quan sát)
    fin_df = df[["site_id", "quarter_id", "OMR", "GLEV", "DSO", "ROA", "OCFR", "SHORTFALL"]]
    sql_fin = """
        INSERT INTO fin_quarterly (site_id, quarter_id, omr_pct, glev_pct, dso_days, roa_pct, ocfr_pct, shortfall_flag)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON DUPLICATE KEY UPDATE roa_pct = VALUES(roa_pct), ocfr_pct = VALUES(ocfr_pct), shortfall_flag = VALUES(shortfall_flag)
    """
    cur.executemany(sql_fin, [tuple(r) for r in fin_df.itertuples(index=False, name=None)])

    conn.commit()
    cur.execute("SELECT COUNT(DISTINCT site_id), COUNT(*) FROM vw_ree_solar_ml_panel;")
    n_sites, n_obs = cur.fetchone()
    print(f"[Bước 3] Đã nạp thành công vào MySQL: {n_sites} dự án REE Solar, {n_obs} bản ghi quý.")
    cur.close()
    conn.close()


if __name__ == "__main__":
    load_to_mysql()
