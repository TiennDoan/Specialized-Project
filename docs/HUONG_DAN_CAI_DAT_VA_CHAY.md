# Hướng dẫn cài đặt và chạy — Intranet FaceID

Hệ thống xác minh khuôn mặt **1:1** (`SCRFD-500M` + `MobileFaceNet`) lưu trữ trên **PostgreSQL 16 (phương án A2)** theo mô hình **multi-vector 3 góc (`-15°`, `0°`, `+15°`)**, mã hóa sinh trắc **AES-256-GCM** (tuân thủ Nghị định 13/2023/NĐ-CP) và cung cấp **giao diện web tách biệt 2 luồng Đăng ký / Xác thực**.

---

## 1. Yêu cầu môi trường

- **Hệ điều hành:** Windows 10 / 11 (64-bit)
- **Python:** 3.13 (khuyên dùng) hoặc 3.10+
- **Docker Desktop:** Đang cài đặt và mở chạy (để chạy máy chủ PostgreSQL 16)
- **GPU (khuyên dùng):** NVIDIA GPU (driver ≥ 580 cho CUDA 13). Nếu máy không có GPU NVIDIA vẫn chạy được bằng cờ `--allow-cpu` (chậm hơn).
- **Webcam:** Webcam laptop hoặc USB webcam
- **2 tệp mô hình AI** đặt sẵn trong thư mục `models/`:
  - `models/det_500m.onnx` (SCRFD-500M)
  - `models/w600k_mbf.onnx` (MobileFaceNet `w600k_mbf`)
  - `models/MiniFASNet.onnx` (chống giả mạo MiniFASNetV2-SE của Facenox, xem `docs/CHONG_GIA_MAO_MINIFASNET.md`)

---

## 2. Cài đặt từ đầu

Mở **PowerShell** ngay trong thư mục gốc của dự án (thư mục chứa `web_app.py`, `webcam_inference.py`, `docker-compose.yml`).

### Bước 1: Tạo và kích hoạt môi trường ảo `.venv`

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> Nếu PowerShell báo lỗi chặn chạy script (`ExecutionPolicy`), chạy lệnh sau rồi kích hoạt lại:
> ```powershell
> Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
> .\.venv\Scripts\Activate.ps1
> ```

### Bước 2: Cài đặt thư viện Python

Chọn **1 trong 2 cách** (tuyệt đối **không** cài cả `onnxruntime` và `onnxruntime-gpu` trong cùng một `.venv`):

**Cách A — Máy có GPU NVIDIA (khuyên dùng):**

```powershell
pip install -r requirements.txt
```

Kiểm tra GPU CUDA đã kích hoạt thành công chưa:

```powershell
.\.venv\Scripts\python.exe -c "import onnxruntime as ort; ort.preload_dlls(); print(ort.get_available_providers())"
```

Kết quả phải có `CUDAExecutionProvider`.

**Cách B — Máy không có GPU NVIDIA (chạy CPU debug):**

```powershell
pip install onnxruntime opencv-python numpy matplotlib "psycopg[binary,pool]" cryptography python-dotenv psutil pytest fastapi uvicorn python-multipart httpx
```

### Bước 3: Tạo file cấu hình `.env` và khóa mã hóa AES-256

1. Sao chép file mẫu:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Sinh khóa bí mật 256-bit (32 byte) ngẫu nhiên:
   ```powershell
   .\.venv\Scripts\python.exe -c "import os, base64; print(base64.b64encode(os.urandom(32)).decode())"
   ```
3. Mở file `.env`, thay giá trị chuỗi vừa sinh vào dòng `FACEID_AES_KEY=...`.

Các biến chính trong `.env`:

| Biến | Giá trị mặc định | Ý nghĩa |
| --- | --- | --- |
| `DATABASE_URL` | `postgresql://faceid:faceid_dev_pass@127.0.0.1:5432/faceid_db` | Chuỗi kết nối PostgreSQL 16 |
| `FACEID_ENCRYPT_VECTORS` | `true` | Bật/tắt mã hóa AES-256-GCM cho cột vector sinh trắc |
| `FACEID_AES_KEY` | *(khóa base64 32 byte)* | Khóa mã hóa ứng dụng (không đẩy lên Git) |
| `FACEID_VECTOR_FORMAT` | `fp32` | Định dạng lưu vector: `fp32` \| `fp16` \| `int8` |
| `FACEID_DOOR_ID` | `LAPTOP-DEV-01` | Mã trạm/cửa ghi vào bảng `access_logs` |

> **Lưu ý:** Nếu bạn đã chạy thiết lập sẵn trước đó và thư mục đã có sẵn file `.env` hợp lệ thì bỏ qua Bước 3. **Không đổi `FACEID_AES_KEY`** sau khi đã đăng ký người dùng, nếu không hệ thống sẽ không giải mã được các vector cũ.

### Bước 4: Khởi động PostgreSQL 16 bằng Docker

Mở **Docker Desktop**, sau đó chạy:

```powershell
docker compose up -d --wait
```

Kiểm tra container đã sẵn sàng (`healthy`):

```powershell
docker ps --filter "name=faceid_postgres"
```

**Cơ chế lưu dữ liệu của Docker:**
- Container `faceid_postgres` chạy máy chủ PostgreSQL 16 (giới hạn tối đa 256 MB RAM) và tự nạp lược đồ 5 bảng từ `storage/schema_pg.sql` ở lần đầu khởi tạo.
- Dữ liệu thật nằm trên ổ đĩa Windows tại thư mục `pgdata/`, nên tắt/xóa container **không làm mất dữ liệu đã đăng ký**.
- `docker-compose.yml` có sẵn `restart: unless-stopped`, nên những lần sau chỉ cần mở Docker Desktop là PostgreSQL tự chạy lại.
- Khi không dùng và muốn giải phóng RAM: `docker compose stop` (bật lại nhanh bằng `docker compose start`).

---

## 3. Kiểm tra hệ thống (tùy chọn)

Chạy toàn bộ 14 bài kiểm thử tự động (mã hóa AES-256-GCM, ước lượng góc yaw, ACID rollback, Right to Erasure và Web API):

```powershell
.\.venv\Scripts\pytest.exe -v
```

Tất cả đều báo `PASSED` là môi trường + PostgreSQL đã sẵn sàng 100%.

---

## 4. Chạy ứng dụng

### Cách 1: Giao diện Web tách biệt 2 luồng (Khuyên dùng)

Khởi chạy server backend:

```powershell
.\.venv\Scripts\python.exe web_app.py
```

*(Nếu máy không có GPU NVIDIA, chạy `.\.venv\Scripts\python.exe web_app.py --allow-cpu`. Có thể đổi cổng bằng `--port 8080`.)*

Mở trình duyệt **Chrome** hoặc **Edge** và truy cập (nhớ bấm **Allow / Cho phép** quyền camera khi trình duyệt hỏi):

| Đường dẫn | Mục đích |
| --- | --- |
| `http://127.0.0.1:8000/` | Trang tổng quan trạng thái hệ thống (GPU, PostgreSQL, AES, ngưỡng `τ`) và chọn luồng |
| `http://127.0.0.1:8000/enroll` | **Luồng Đăng ký khuôn mặt (FR-01)** |
| `http://127.0.0.1:8000/verify` | **Luồng Xác thực khuôn mặt 1:1 (FR-02)** |

#### Quy trình thao tác trên Web

1. **Đăng ký người dùng (`/enroll`):**
   - Nhập `Mã người dùng (MSSV / Mã CB)`, `Họ và tên`, chọn `Vai trò`, tick xác nhận **Đồng ý sinh trắc (Nghị định 13/2023/NĐ-CP)**.
   - Bấm **Bắt đầu quét 3 góc**.
   - Nhìn vào camera và xoay nhẹ đầu sang hai bên sao cho kim trên **Thước đo góc Yaw** lần lượt đi qua cả 3 vùng màu xanh: **`-15°`**, **`0°`**, **`+15°`**.
   - Khi đủ 3 góc, hệ thống tự động mã hóa AES-256-GCM và lưu nguyên tử (ACID) vào PostgreSQL.
   - Bảng bên dưới cho phép **Thu hồi / Kích hoạt lại** tài khoản hoặc **Xóa cứng (Right to Erasure)** toàn bộ dữ liệu sinh trắc của từng người dùng.

2. **Xác thực 1:1 (`/verify`):**
   - Nhập `Mã người dùng (Claimed ID)` và `Mã cửa (door_id)`.
   - Bấm **Xác thực ngay (Ghi log)** để đối chiếu 1 lượt và ghi kết quả vào bảng `access_logs` trong PostgreSQL, hoặc bấm **Bật quét liên tục (Live)** để xem điểm trực tiếp mà không làm đầy log.
   - Màn hình hiển thị kết quả (`ACCEPT` / `REJECT` / `SPOOF` / `USER_NOT_FOUND` / `USER_INACTIVE` / `FTA`), 3 thanh điểm Cosine của 3 góc (`-15°`, `0°`, `+15°`, lấy `max`), độ trễ chi tiết (`Detect + Embed + DB/AES`) và danh sách nhật ký mới nhất.

---

### Cách 2: Cửa sổ OpenCV Webcam trực tiếp (`webcam_inference.py`)

Dùng khi muốn đo FPS trực tiếp trên cửa sổ OpenCV hoặc thu thập file `local_webcam_eval.csv` cho Task 1:

```powershell
# Chế độ mặc định (kết nối PostgreSQL 16 + 3 góc)
.\.venv\Scripts\python.exe webcam_inference.py

# Tùy chọn thêm:
.\.venv\Scripts\python.exe webcam_inference.py --allow-cpu      # chạy CPU debug
.\.venv\Scripts\python.exe webcam_inference.py --camera 1       # đổi webcam khác
.\.venv\Scripts\python.exe webcam_inference.py --storage json   # không cần Docker/PostgreSQL
```

**Phím tắt (click vào cửa sổ camera, tắt Caps Lock và bộ gõ tiếng Việt; nhập chữ ở terminal):**

| Phím | Chức năng |
| --- | --- |
| `E` | Đăng ký người dùng mới (chụp đủ 3 góc `-15°`, `0°`, `+15°`) |
| `X` | Hủy phiên đăng ký đang chụp dở |
| `V` | Nhập `user_id` cần xác minh 1:1 |
| `C` | Bỏ `user_id` đang xác minh |
| `L` | Ghi nhận lượt thử vào cả `access_logs` (PostgreSQL) và `local_webcam_eval.csv` + lưu ảnh snapshot |
| `D` | Xóa cứng 1 người dùng (Right to Erasure) |
| `U` | In danh sách người dùng và các góc đã lưu ra terminal |
| `R` | Xóa sạch DB cục bộ (chỉ hoạt động ở chế độ `--storage json`) |
| `Q` | Thoát |

---

## 5. Chạy Benchmark & Phân tích báo cáo (tùy chọn)

- **Benchmark cơ sở dữ liệu PostgreSQL 16 (Task 3 — Thí nghiệm 1, 4, 5):**
  ```powershell
  .\.venv\Scripts\python.exe scripts/bench_pg_1to1.py --scales 100 5000 --queries 1000
  ```
  Kết quả được xuất ra `benchmark_result/db_benchmark_raw.csv` (dữ liệu giả lập benchmark được tự động dọn sạch sau khi chạy).

- **Phân tích kết quả đánh giá webcam (Task 1):**
  ```powershell
  .\.venv\Scripts\python.exe scripts/analyze_eval.py
  ```
  Đọc `local_webcam_eval.csv`, in TAR/FAR/FRR, độ trễ `p50/p95/p99` và xuất biểu đồ `eval_score_hist.png`.

---

## 6. Xử lý lỗi thường gặp

| Triệu chứng / Lỗi | Nguyên nhân & Cách khắc phục |
| --- | --- |
| `Failed to activate GPU!` hoặc `cudart64_13.dll not found` | Driver NVIDIA cũ (< 580) hoặc cài nhầm gói `onnxruntime` CPU. Cài lại `pip install -r requirements.txt` (không cài `nvidia-*-cu12`), hoặc chạy kèm `--allow-cpu`. |
| `FACEID_ENCRYPT_VECTORS=true requires a valid 32-byte base64 FACEID_AES_KEY` | Chưa tạo `.env` hoặc chưa thay dòng `FACEID_AES_KEY`. Làm lại Bước 3 ở Mục 2. |
| Không kết nối được PostgreSQL (`connection refused` cổng `5432`) | Docker Desktop chưa mở hoặc container chưa chạy. Mở Docker Desktop rồi chạy `docker compose up -d --wait`. |
| Trình duyệt không mở được camera | Phải truy cập đúng `http://127.0.0.1:8000` (hoặc `http://localhost:8000`), cấp quyền Camera cho trình duyệt và đóng các app đang chiếm webcam (Zoom, Teams, `webcam_inference.py`). |
| Cổng `8000` bị chiếm | Chạy trên cổng khác: `.\.venv\Scripts\python.exe web_app.py --port 8001`. |
| Quét 3 góc mãi chưa nhận | Đảm bảo chỉ có **1 khuôn mặt** trong khung, ngồi cách camera 50–90 cm, đủ sáng, giữ mặt ít rung để vượt ngưỡng độ nét và xoay nhẹ cho kim Yaw nằm trong khoảng `±6°` của `-15°`, `0°`, `+15°`. |

---

## 7. Lưu ý bảo mật & Quyền riêng tư (Nghị định 13/2023/NĐ-CP)

- Hệ thống **không lưu ảnh khuôn mặt gốc** trong PostgreSQL, chỉ lưu vector đặc trưng 512-D đã mã hóa AES-256-GCM.
- **Tuyệt đối không đẩy lên Git** các tệp/thư mục nhạy cảm (đã được cấu hình chặn sẵn trong `.gitignore`):
  - `.env` (chứa khóa AES-256 và mật khẩu DB)
  - `pgdata/` (dữ liệu PostgreSQL)
  - `local_db/`, `eval_snapshots/`, `demo_evidence/`
