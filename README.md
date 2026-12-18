# Intranet FaceID — Real-Time 1:1 Multi-Angle Facial Verification

Hệ thống xác minh khuôn mặt **1:1 (FR-02)** theo thời gian thực chạy cục bộ trên **ONNX Runtime (GPU CUDA 13)** (`SCRFD-500M` + `MobileFaceNet w600k_mbf`), đăng ký **multi-vector 3 góc (`-15°`, `0°`, `+15°`, `K = 3`)**, lưu trữ bảo mật trên **PostgreSQL 16 (A2)** có mã hóa **AES-256-GCM** gắn AAD (tuân thủ Nghị định 13/2023/NĐ-CP), và giao diện web tách biệt 2 luồng **`/enroll`** & **`/verify`**.

## Cấu trúc thư mục

```text
.
├── web_app.py                  # Backend FastAPI + giao diện web tách luồng (/enroll, /verify)
├── webcam_inference.py         # Engine FaceIDPipeline + cửa sổ OpenCV webcam trực tiếp
├── face_quality.py             # Ước lượng góc Yaw 5 điểm mốc & độ nét Laplacian
├── docker-compose.yml          # Container PostgreSQL 16 (giới hạn 256 MB RAM)
├── requirements.txt            # Thư viện Python (CUDA 13 GPU + PostgreSQL + FastAPI)
├── pytest.ini                  # Cấu hình pytest
├── .env.example                # Mẫu biến môi trường (copy thành .env và sinh khóa AES-256)
│
├── storage/                    # Tầng lưu trữ PostgreSQL 16 (schema 5 bảng, codec AES-GCM, FaceRepository)
├── web/                        # Giao diện tĩnh (HTML/CSS/JS offline, không dùng CDN)
├── scripts/                    # Script benchmark & đánh giá (LFW, PostgreSQL, webcam, biểu đồ báo cáo)
├── tests/                      # Bộ test tự động (unit, ACID/CRUD PostgreSQL, Web API)
├── docs/                       # Toàn bộ tài liệu hướng dẫn, phân tích & tài liệu cũ (docs/legacy/)
├── report/                     # Báo cáo LaTeX CO4029 (HCMUT) kèm report/image/
│
├── models/                     # [gitignored] det_500m.onnx, w600k_mbf.onnx, MiniFASNet.onnx
├── benchmark_dataset/          # [gitignored] pairs (1).txt, multipie.zip
├── benchmark_result/           # Kết quả benchmark CSV (LFW, PostgreSQL 1:1)
├── exports/                    # [gitignored] File nén bàn giao (DACN_FaceID.zip, report_overleaf.zip)
├── pgdata/                     # [gitignored] Dữ liệu bền vững của PostgreSQL Docker
├── local_db/                   # [gitignored] CSDL JSON dự phòng cục bộ
└── eval_snapshots/             # [gitignored] Ảnh chụp kiểm thử webcam
```

## Chạy nhanh

1. **Khởi động PostgreSQL 16 (Docker Desktop đang mở):**
   ```powershell
   docker compose up -d --wait
   ```
2. **Chạy giao diện Web tách biệt 2 luồng:**
   ```powershell
   .\.venv\Scripts\python.exe web_app.py
   ```
   - Trang chọn luồng: `http://127.0.0.1:8000/`
   - Luồng Đăng ký (FR-01): `http://127.0.0.1:8000/enroll`
   - Luồng Xác thực 1:1 (FR-02): `http://127.0.0.1:8000/verify`
3. **Hoặc chạy cửa sổ OpenCV webcam:**
   ```powershell
   .\.venv\Scripts\python.exe webcam_inference.py
   ```
4. **Chạy kiểm thử tự động:**
   ```powershell
   .\.venv\Scripts\pytest.exe -v
   ```

## Tài liệu chi tiết

- [docs/HUONG_DAN_CAI_DAT_VA_CHAY.md](docs/HUONG_DAN_CAI_DAT_VA_CHAY.md) — Hướng dẫn cài đặt từ đầu (GPU/CPU, `.env`, Docker, xử lý lỗi)
- [docs/TONG_QUAN_DO_AN.md](docs/TONG_QUAN_DO_AN.md) — Tổng hợp toàn bộ kiến trúc, mã nguồn và kết quả thực nghiệm
- [storage/README.md](storage/README.md) — Tài liệu nhanh cho lớp lưu trữ PostgreSQL 16
- [docs/giai_thich_task1.md](docs/giai_thich_task1.md) & [docs/giai_thich_toan_hoc.md](docs/giai_thich_toan_hoc.md) — Giải thích kỹ thuật & toán học phục vụ bảo vệ
