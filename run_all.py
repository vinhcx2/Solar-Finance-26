"""
run_all.py
Chạy toàn bộ quy trình 1 lần duy nhất trên PyCharm (Run 'run_all').
Tự động sinh dữ liệu chuẩn 20 dự án REE Solar × 20 quý (2021–2025) = 400 quan sát,
chạy EDA, Gom cụm K-Means++/Ward, Hồi quy OLS-HC3/Ridge/Ensemble, Cảnh báo sớm dòng tiền và Kiểm định độ vững.
"""
import subprocess
import sys

SCRIPTS = [
    "01_tao_du_lieu_ree_solar.py",
    "04_kham_pha_du_lieu.py",
    "05_gom_cum_du_an.py",
    "06_hoi_quy_va_du_bao.py",
    "07_kiem_dinh_do_vung.py",
]

if __name__ == "__main__":
    print("=== BẮT ĐẦU CHẠY TOÀN BỘ QUY TRÌNH PHÂN TÍCH DỮ LIỆU REE SOLAR (20 DỰ ÁN × 20 QUÝ) ===")
    for sc in SCRIPTS:
        print(f"\n>>> Đang chạy {sc} ...")
        res = subprocess.run([sys.executable, sc], check=True)
    print("\n=== HOÀN TẤT 100%! TOÀN BỘ BẢNG (.csv) VÀ BIỂU ĐỒ (.png) ĐÃ ĐƯỢC LƯU TRONG THƯ MỤC ket_qua/ ===")
