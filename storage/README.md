# Storage Layer (Task 3 — A2: PostgreSQL 16, 1:1 Multi-Vector 3 Angles)

Triển khai lưu trữ cho hệ thống **Intranet FaceID** theo phương án **A2 (PostgreSQL 16)**, tập trung **1:1 Verification** với mô hình **multi-vector 3 góc (`-15°`, `0°`, `+15°`, `K = 3`)** và mã hóa sinh trắc **AES-256-GCM** (tuân thủ Nghị định 13/2023/NĐ-CP).

## Cấu trúc thư mục

| Tệp | Chức năng |
| --- | --- |
| `docker-compose.yml` | Khởi chạy `postgres:16-alpine` giới hạn RAM (`mem_limit: 256m`, `shared_buffers=128MB`) |
| `storage/schema_pg.sql` | 5 bảng chuẩn hóa: `model_registry`, `users`, `face_embeddings`, `access_logs`, `admin_audit_logs` |
| `storage/vector_codec.py` | `storage_gate` (512-D, finite, unit L2), đóng gói `fp32`/`fp16`/`int8`, mã hóa `AES-256-GCM` gắn AAD |
| `storage/base_repo.py` | Giao diện `FaceRepository` (hợp đồng tích hợp cho Task 4) + chấm điểm `max`/`centroid` |
| `storage/pg_repo.py` | Hiện thực `PostgresFaceRepository` (ACID, kiểm tra `status`/`consent`, hard delete CASCADE, async log) |
| `face_quality.py` | Ước lượng góc yaw từ 5 landmark SCRFD (`-15°`, `0°`, `+15°`) và phương sai Laplacian |
| `tests/test_storage_acid.py` | Unit test + Thí nghiệm 3 (ACID rollback, update, model isolation, Right to Erasure) |
| `scripts/bench_pg_1to1.py` | Benchmark 1:1 (Thí nghiệm 1, 4, 5): latency p50/p95/p99, lượng tử hóa + AES-256-GCM, RAM & đĩa |

## Khởi chạy nhanh

```powershell
# 1. Tạo .env (nếu chưa có) và sinh khóa AES-256 ngẫu nhiên (không commit .env lên Git)
Copy-Item .env.example .env

# 2. Khởi động PostgreSQL 16 (tự động nạp storage/schema_pg.sql ở lần đầu)
docker compose up -d --wait

# 3. Chạy bộ test ACID & mã hóa
.\.venv\Scripts\pytest.exe -v

# 4. Chạy giao diện Web tách biệt 2 luồng (khuyên dùng):
.\.venv\Scripts\python.exe web_app.py
# Sau đó mở trình duyệt:
#   - Trang chọn luồng : http://127.0.0.1:8000/
#   - Luồng Đăng ký    : http://127.0.0.1:8000/enroll
#   - Luồng Xác thực   : http://127.0.0.1:8000/verify

# Hoặc chạy cửa sổ OpenCV webcam truyền thống:
.\.venv\Scripts\python.exe webcam_inference.py

# Hoặc chạy chế độ JSON cục bộ khi không bật Docker:
.\.venv\Scripts\python.exe webcam_inference.py --storage json

# 5. Chạy benchmark 1:1 (xuất kết quả ra benchmark_result/db_benchmark_raw.csv)
.\.venv\Scripts\python.exe scripts/bench_pg_1to1.py --scales 100 5000 --queries 1000
```

## Phím tắt trên cửa sổ Webcam

| Phím | Chức năng |
| --- | --- |
| `E` | Đăng ký người dùng mới: nhập ID, họ tên, vai trò, xác nhận đồng ý (consent), sau đó chụp đủ 3 góc `-15°`, `0°`, `+15°` |
| `X` | Hủy phiên đăng ký đang chụp dở |
| `V` | Nhập `user_id` cần xác minh 1:1 (tải 3 vector từ PostgreSQL, chấm điểm `max` cosine) |
| `C` | Bỏ `user_id` đang xác minh |
| `L` | Ghi nhận lượt thử vào **cả** `access_logs` (PostgreSQL) và `local_webcam_eval.csv` + lưu ảnh chụp |
| `D` | Xóa cứng 1 người dùng (Right to Erasure — xóa sạch vector, giữ lại audit/access log) |
| `U` | In danh sách người dùng đã đăng ký và các góc đã lưu ra terminal |
| `Q` | Thoát và đóng kết nối PostgreSQL |
