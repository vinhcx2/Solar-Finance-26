-- ============================================================================
-- 02_tao_bang_mysql.sql
-- Khởi tạo Cơ sở dữ liệu quan hệ MySQL 8.0 chuẩn 3NF: tieu_luan_ree_solar
-- Đề tài: Phân tích Hiệu quả Tài chính Dự án Điện mặt trời tại Công ty Năng lượng Mặt trời REE
-- Học viên: Cao Xuân Vinh (MSHV: C26604238) - Khoa Tài chính - Ngân hàng UEL
-- ============================================================================

CREATE DATABASE IF NOT EXISTS tieu_luan_ree_solar
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE tieu_luan_ree_solar;

-- 1. Bảng Danh mục 20 Dự án ĐMTMN tại CTCP Năng lượng Mặt trời REE
CREATE TABLE IF NOT EXISTS solar_projects (
    site_id INT NOT NULL PRIMARY KEY,
    site_code VARCHAR(15) NOT NULL UNIQUE,
    site_name VARCHAR(120) NOT NULL,
    region VARCHAR(50) NOT NULL,
    roof_type VARCHAR(60) NOT NULL,
    capacity_kwp DECIMAL(10,2) NOT NULL,
    capex_bil_vnd DECIMAL(12,3) NOT NULL,
    cod_year INT NOT NULL,
    INDEX idx_region (region),
    INDEX idx_roof_type (roof_type)
) ENGINE=InnoDB;

-- 2. Bảng Hạch toán Vận hành Thương mại theo Quý (20 dự án × 20 quý = 400 dòng)
CREATE TABLE IF NOT EXISTS ops_quarterly (
    op_id INT AUTO_INCREMENT PRIMARY KEY,
    site_id INT NOT NULL,
    quarter_id CHAR(6) NOT NULL,
    year_num SMALLINT NOT NULL,
    quarter_num TINYINT NOT NULL,
    age_quarters INT NOT NULL,
    pr_pct DECIMAL(6,2) NOT NULL,
    scr_pct DECIMAL(6,2) NOT NULL,
    curt_pct DECIMAL(6,2) NOT NULL,
    ghi_index DECIMAL(8,2) NOT NULL,
    UNIQUE KEY uq_ops_site_quarter (site_id, quarter_id),
    CONSTRAINT fk_ops_project FOREIGN KEY (site_id)
        REFERENCES solar_projects(site_id) ON DELETE CASCADE
) ENGINE=InnoDB;

-- 3. Bảng Chỉ số Tài chính và Rủi ro Dòng tiền theo Quý (400 dòng)
CREATE TABLE IF NOT EXISTS fin_quarterly (
    fin_id INT AUTO_INCREMENT PRIMARY KEY,
    site_id INT NOT NULL,
    quarter_id CHAR(6) NOT NULL,
    omr_pct DECIMAL(6,2) NOT NULL,
    glev_pct DECIMAL(6,2) NOT NULL,
    dso_days DECIMAL(6,2) NOT NULL,
    roa_pct DECIMAL(6,3) NOT NULL,
    ocfr_pct DECIMAL(6,3) NOT NULL,
    shortfall_flag TINYINT(1) NOT NULL DEFAULT 0,
    UNIQUE KEY uq_fin_site_quarter (site_id, quarter_id),
    CONSTRAINT fk_fin_project FOREIGN KEY (site_id)
        REFERENCES solar_projects(site_id) ON DELETE CASCADE
) ENGINE=InnoDB;

-- 4. Khung nhìn Truy vấn Tích hợp phục vụ phân tích Học máy trên Python
CREATE OR REPLACE VIEW vw_ree_solar_ml_panel AS
SELECT
    p.site_id,
    p.site_code,
    p.site_name,
    p.region,
    p.roof_type,
    p.capacity_kwp,
    p.capex_bil_vnd,
    p.cod_year,
    o.quarter_id,
    o.year_num AS year,
    o.quarter_num,
    o.age_quarters AS AGE,
    o.pr_pct AS PR,
    o.scr_pct AS SCR,
    o.curt_pct AS CURT,
    o.ghi_index AS GHI,
    f.omr_pct AS OMR,
    f.glev_pct AS GLEV,
    f.dso_days AS DSO,
    f.roa_pct AS ROA,
    f.ocfr_pct AS OCFR,
    f.shortfall_flag AS SHORTFALL
FROM solar_projects p
INNER JOIN ops_quarterly o ON p.site_id = o.site_id
INNER JOIN fin_quarterly f ON o.site_id = f.site_id AND o.quarter_id = f.quarter_id
ORDER BY p.site_id ASC, o.year_num ASC, o.quarter_num ASC;

-- Truy vấn kiểm tra độ đầy đủ dữ liệu bảng cân bằng (20 dự án × 20 quý = 400 quan sát)
SELECT
    COUNT(DISTINCT site_id) AS so_du_an,
    COUNT(DISTINCT quarter_id) AS so_quy,
    COUNT(*) AS tong_quan_sat,
    SUM(SHORTFALL) AS so_quy_hut_dong_tien
FROM vw_ree_solar_ml_panel;
