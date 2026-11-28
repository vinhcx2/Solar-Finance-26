# Phân tích Hiệu quả Tài chính Dự án Điện mặt trời tại Công ty Năng lượng Mặt trời REE

- **Dữ liệu đồng bộ với Đề cương PPNCKH:** 20 dự án ĐMTMN tại CTCP Năng lượng Mặt trời REE × 20 quý (`2021Q1–2025Q4`) = **400 quan sát**.

---

## 1. Cấu trúc kho mã nguồn

| Tệp / Thư mục | Chức năng chính |
| :--- | :--- |
| `01_tao_du_lieu_ree_solar.py` | Tạo và chuẩn hóa bộ dữ liệu bảng 20 dự án REE × 20 quý (400 quan sát) vào `data/raw/` |
| `02_tao_bang_mysql.sql` | Kịch bản MySQL 8.0 tạo CSDL `tieu_luan_ree_solar` (3 bảng chuẩn 3NF + 1 View) |
| `03_nap_du_lieu_mysql.py` | Nạp 400 quan sát vào MySQL (đọc mật khẩu an toàn từ tệp `.env`) |
| `cong_cu.py` | Mô-đun dùng chung: chuẩn hóa Z-score, K-Means++, Silhouette, OLS-HC3, VIF, Ridge, Logistic |
| `04_kham_pha_du_lieu.py` | Chạy EDA, xuất `thong_ke_mo_ta.csv`, `ma_tran_tuong_quan.csv` và Hình 4.1, Hình 4.2 |
| `05_gom_cum_du_an.py` | Chạy K-Means++ (K = 2..7) và Ward, xuất `ho_so_3_cum_ree.csv` và Hình 4.3, Hình 4.4 |
| `06_hoi_quy_va_du_bao.py` | Chạy OLS-HC3, đối sánh dự báo ngoài mẫu 2025 (OLS/Ridge/Ensemble) & Cảnh báo sớm dòng tiền (Hình 4.5) |
| `07_kiem_dinh_do_vung.py` | Kiểm định độ vững (4 cấu hình mẫu/giai đoạn) và mô phỏng 4 kịch bản điều hành |
| `run_all.py` | Chạy toàn bộ quy trình `01 -> 04 -> 05 -> 06 -> 07` chỉ bằng 1 cú bấm trên PyCharm |

---

## 2. Hướng dẫn chạy trên PyCharm (5 phút)

1. Giải nén thư mục `ree_solar_pycharm_github` và mở bằng **PyCharm** (`File -> Open`).
2. Khi PyCharm hỏi tạo môi trường ảo (`.venv`), bấm **OK** để tự động cài đặt các thư viện trong `requirements.txt` (hoặc mở Terminal trong PyCharm gõ: `pip install -r requirements.txt`).
3. *(Tùy chọn MySQL)* Mở **MySQL Workbench**, chạy tệp `02_tao_bang_mysql.sql`, đổi tên `.env.example` thành `.env`, điền mật khẩu MySQL rồi chạy `03_nap_du_lieu_mysql.py`.
4. Nhấp chuột phải vào tệp `run_all.py` chọn **Run 'run_all'**. Toàn bộ bảng kết quả (`.csv`) và 5 biểu đồ sắc nét chuẩn font Times New Roman (`.png`) sẽ tự động sinh ra trong thư mục `ket_qua/`.

---
