# Tổng quan toàn bộ hệ thống đã xây dựng — Đồ án Intranet FaceID

Tài liệu này tổng hợp toàn bộ kiến trúc, mã nguồn, quyết định kỹ thuật, kết quả kiểm thử và benchmark của những gì đã triển khai trong đồ án **Intranet FaceID** tính đến thời điểm hiện tại.

---

## 1. Bài toán & Kiến trúc tổng thể

**Intranet FaceID** là hệ thống **xác minh khuôn mặt 1:1 (FR-02)** kết hợp **đăng ký khuôn mặt đa góc (FR-01)** dùng cho kiểm soát ra vào trong mạng nội bộ:

- **Đăng ký (FR-01):** Thu thập **3 vector đặc trưng theo 3 góc quay ngang `-15°`, `0°`, `+15°` (`K = 3`)**, kiểm tra chất lượng, mã hóa **AES-256-GCM** và lưu vào **PostgreSQL 16**. Không lưu ảnh mặt gốc (tuân thủ Nghị định 13/2023/NĐ-CP).
- **Xác thực 1:1 (FR-02):** Người dùng nhập `user_id` + quét mặt → hệ thống chỉ tải đúng 3 vector của người đó, tính tích vô hướng (`Cosine Similarity`), lấy **`max` trên 3 góc** rồi so với ngưỡng `τ = 0.3372` để trả về `ACCEPT` hoặc `REJECT`.
- **Chỉ tập trung 1:1 (không làm 1:N):** Loại bỏ hoàn toàn chỉ mục ANN/HNSW và Vector DB rời (FAISS/Qdrant), giúp tiết kiệm hàng trăm MB RAM và cho phép mã hóa ứng dụng AES-256-GCM trực tiếp trên cột vector.

```text
┌─────────────────────────────────────────────────────────────────────────┐
│  Giao diện người dùng (2 cách chạy)                                     │
│  [1] Web UI tách biệt (web/):   /enroll (FR-01)   |   /verify (FR-02)   │
│  [2] OpenCV Webcam trực tiếp:   webcam_inference.py                     │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ HTTP (FastAPI web_app.py) / gọi trực tiếp
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  AI Pipeline (ONNX Runtime GPU CUDA — không phụ thuộc insightface)      │
│  Khung hình ──► SCRFD-500M (mặt + 5 mốc) ──► Căn chỉnh 112×112 (LMEDS)  │
│             ──► MobileFaceNet w600k_mbf ──► Vector 512-D chuẩn hóa L2   │
│             ──► face_quality.py: Ước lượng góc Yaw + Độ nét Laplacian   │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ Storage Gate + AES-256-GCM (AAD)
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Tầng lưu trữ (storage/ — Hợp đồng FaceRepository)                      │
│  PostgresFaceRepository (ConnectionPool, ACID, hard delete, audit log)  │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ TCP localhost:5432
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  PostgreSQL 16 (Docker container faceid_postgres, mem_limit 256 MB)     │
│  5 bảng: model_registry | users | face_embeddings | access_logs | audit │
│  Dữ liệu bền vững lưu trên ổ đĩa Windows tại ./pgdata/                  │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Bản đồ cấu trúc mã nguồn

| Thư mục / Tệp | Vai trò |
| --- | --- |
| **AI Pipeline & Chất lượng mặt** | |
| `webcam_inference.py` | Engine `FaceIDPipeline` (SCRFD-500M + Alignment + MobileFaceNet), cổng kiểm tra chất lượng và ứng dụng OpenCV webcam (hỗ trợ cả PostgreSQL A2 lẫn JSON fallback) |
| `face_quality.py` | Ước lượng góc `yaw_deg` từ 5 landmark SCRFD (ánh xạ 3 mốc `-15° / 0° / +15°`) và đo độ nét `sharpness_score` (phương sai Laplacian) |
| `models/det_500m.onnx`, `models/w600k_mbf.onnx` | 2 mô hình ONNX đã chốt (2.52 MB + 13.62 MB = **16.14 MB**) |
| **Tầng lưu trữ PostgreSQL 16 (Task 3 — A2)** | |
| `docker-compose.yml` | Khởi chạy `postgres:16-alpine` tinh chỉnh bộ nhớ (`shared_buffers=128MB`, `work_mem=4MB`, `max_connections=50`, `mem_limit: 256m`) |
| `storage/schema_pg.sql` | Lược đồ 5 bảng chuẩn hóa, ràng buộc `CHECK`, chỉ mục 1:1, `ON DELETE CASCADE` và seed sẵn `model_registry` |
| `storage/config.py`, `.env.example` | Nạp cấu hình từ `.env` (`DATABASE_URL`, `FACEID_AES_KEY`, `FACEID_VECTOR_FORMAT`, `FACEID_DOOR_ID`) |
| `storage/models.py` | Các dataclass dùng chung (`ModelConfig`, `UserInfo`, `EmbeddingInput`, `StoredEmbedding`, `AccessLogEvent`, `VerificationResult`) |
| `storage/vector_codec.py` | `storage_gate` (512-D, hữu hạn, chuẩn L2 = 1), tuần tự hóa `fp32`/`fp16`/`int8`, mã hóa/giải mã **AES-256-GCM** gắn AAD |
| `storage/base_repo.py` | Lớp trừu tượng `FaceRepository` (hợp đồng tích hợp cho Task 4) + hàm chấm điểm `score_probe` (`max` / `centroid`) |
| `storage/pg_repo.py` | Hiện thực `PostgresFaceRepository` dùng `psycopg_pool`, truy vấn 1:1 trong 1 vòng SQL, transaction ACID, hard delete, đọc/ghi `access_logs` (hỗ trợ đồng bộ & bất đồng bộ) |
| **Backend API & Giao diện Web tách biệt** | |
| `web_app.py` | Server **FastAPI** phục vụ giao diện web và toàn bộ REST API (`/api/health`, `/api/enroll/*`, `/api/verify/frame`, `/api/users/*`, `/api/logs`) |
| `web/index.html` | Trang điều hướng chính hiển thị trạng thái GPU, PostgreSQL, AES, ngưỡng `τ` và 2 lối vào tách biệt |
| `web/enroll.html`, `web/enroll.js` | Giao diện **Luồng Đăng ký (FR-01)**: form thông tin + consent, thước đo góc Yaw, 3 thẻ góc `-15° / 0° / +15°` và bảng quản lý user |
| `web/verify.html`, `web/verify.js` | Giao diện **Luồng Xác thực 1:1 (FR-02)**: nhập `Claimed ID` + `door_id`, xác thực 1 lượt hoặc quét Live, 3 thanh điểm Cosine theo góc, độ trễ và bảng `access_logs` |
| `web/camera.js`, `web/styles.css` | Điều khiển webcam trình duyệt (gửi ảnh gốc chưa lật để đồng nhất embedding với OpenCV) và CSS nội bộ không phụ thuộc CDN |
| **Kiểm thử, Xác thực & Benchmark** | |
| `tests/test_storage_acid.py` | 12 bài test: `storage_gate`, `fp32/fp16/int8`, AES-256-GCM chống sửa đổi/đánh tráo AAD, ước lượng Yaw, độ nét và toàn bộ kịch bản ACID/CRUD trên PostgreSQL |
| `tests/test_web_api.py` | 2 bài test tích hợp vòng đời đầy đủ của `/enroll`, `/verify`, `consent`, trùng ID (409), `ACCEPT/REJECT/FTA/USER_INACTIVE` và xóa cứng |
| `validate_lfw.py` | Chạy lại đúng `FaceIDPipeline` tự viết trên 6.000 cặp ảnh LFW (`benchmark_dataset/pairs (1).txt`) |
| `scripts/bench_pg_1to1.py` | Benchmark Task 3 cho PostgreSQL 16 (Thí nghiệm 1, 4, 5) → xuất `benchmark_result/db_benchmark_raw.csv` |
| `analyze_eval.py` | Phân tích nhật ký thực nghiệm webcam (`local_webcam_eval.csv`): TAR/FAR/FRR, độ trễ p50/p95/p99, histogram `eval_score_hist.png` |
| **Tài liệu** | |
| `HUONG_DAN_CAI_DAT_VA_CHAY.md` | Hướng dẫn cài đặt từ đầu và chạy ứng dụng (Web UI, OpenCV, Docker, Benchmark, xử lý lỗi) |
| `README.md`, `HUONG_DAN.md`, `storage/README.md` | Tài liệu kỹ thuật Task 1 và tài liệu nhanh cho lớp `storage/` |
| `docs/giai_thich_task1.md`, `docs/giai_thich_toan_hoc.md` | Giải thích 11 quyết định kỹ thuật, cơ sở toán học từng bước và bộ Q&A bảo vệ trước giảng viên |

---

## 3. Chi tiết các phần đã hiện thực

### 3.1. Pipeline AI thời gian thực (Task 1)

#### Lựa chọn mô hình dựa trên benchmark LFW (6.000 cặp)
Từ kết quả đối chứng 6 tổ hợp trong `benchmark_result/lfw_benchmark_summary.csv`:

| Pipeline | Độ trễ CPU (Colab) | EER | TAR @ FAR ≤ 0.01% | Kích thước |
| --- | ---: | ---: | ---: | ---: |
| `yunet + mobilefacenet` | 46.08 ms | 3.90% | 93.87% | — |
| **`scrfd_500m + mobilefacenet` (đã chọn)** | **82.72 ms** | **0.40%** | **98.13%** | **16.14 MB** |
| `scrfd_500m + adaface_ir18` | 160.24 ms | 0.60% | 98.33% | — |
| `scrfd_500m + adaface_ir50` | 294.11 ms | 0.30% | 99.47% | 176.92 MB |
| `scrfd_2.5g + adaface_ir18` | 261.60 ms | 0.57% | 98.47% | — |
| `scrfd_2.5g + adaface_ir50` | 393.89 ms | 0.03% | 99.53% | — |

Nhóm chọn **`SCRFD-500M + MobileFaceNet`** vì nhanh gấp ~3.5× và nhỏ gấp ~11× so với `AdaFace-IR50`, EER tốt gấp ~10× so với `YuNet`, tiệm cận NFR kích thước mô hình ≤ 15 MB và vẫn đạt **TAR = 99.33%** tại NFR `FAR ≤ 0.1%`.

#### 4 bước suy luận tự viết (không dùng thư viện `insightface`)
Do thư viện `insightface` gặp lỗi biên dịch C++ trên Windows, nhóm tự cài đặt hoàn chỉnh bằng `onnxruntime-gpu` + `opencv-python` + `numpy`:
1. **Phát hiện mặt (`SCRFD-500M`):** Letterbox giữ tỉ lệ về `640×640`, chuẩn hóa `(x - 127.5) / 128.0`, giải mã 9 tensor qua 3 lưới stride `[8, 16, 32]` (16.800 anchor), lọc tin cậy `>= 0.45`, tự cài NMS với `IoU = 0.4`, chọn khuôn mặt lớn nhất (`pick_largest`).
2. **Căn chỉnh (Alignment):** Khớp 5 điểm mốc (2 mắt, mũi, 2 khóe miệng) về template ArcFace `112×112` bằng phép biến đổi đồng dạng 4 bậc tự do `cv2.estimateAffinePartial2D(..., method=cv2.LMEDS)` — giữ nguyên hình dạng khuôn mặt (không shear) và vững với điểm mốc nhiễu.
3. **Trích xuất đặc trưng (`MobileFaceNet w600k_mbf`):** Chuẩn hóa `(rgb - 127.5) / 127.5`, sinh vector 512 chiều rồi **chuẩn hóa L2** về độ dài bằng 1.
4. **Cơ chế an toàn GPU:** Tự gọi `ort.preload_dlls()`, cấu hình `CUDAExecutionProvider` (`EXHAUSTIVE`), chạy **3 vòng warm-up** lúc khởi động, và từ chối chạy ngầm trên CPU nếu không có cờ `--allow-cpu`.

#### Xác thực lại độ khớp trên 6.000 cặp LFW (`validate_lfw.py`, RTX 3050 Laptop)
- Tái tạo đúng **TAR = 98.13%** tại `τ = 0.3372` (FAR = 0.033%, tức 1/3.000 cặp impostor; EER = 0.47%).
- Tại điểm vận hành NFR `FAR ≤ 0.1%`: đạt **TAR = 99.33%** (`τ = 0.2370`), vượt yêu cầu `TAR ≥ 99%`.
- Độ trễ AI trên GPU laptop: **19.2 ms trung bình**, **33.9 ms p99** (nhanh hơn ~4.3× so với CPU).

---

### 3.2. Kiểm soát chất lượng & Multi-vector 3 góc (`face_quality.py`)

Thay vì chỉ gộp 1 vector trung bình (centroid), hệ thống đã nâng cấp sang lưu **multi-vector theo 3 góc `-15°`, `0°`, `+15°` (`K = 3`)**:

- **Ước lượng góc quay ngang (`estimate_yaw_deg`):** Chiếu độ lệch mũi so với trung điểm hai mắt lên trục đơn vị nối hai mắt:
  $$\text{yaw} = \arctan\!\left(\frac{63.0}{30.5} \cdot \frac{\langle \mathbf{p}_{\text{mũi}} - \mathbf{p}_{\text{giữa mắt}},\; \hat{\mathbf{u}}_{\text{mắt}} \rangle}{\|\mathbf{p}_{\text{mắt phải}} - \mathbf{p}_{\text{mắt trái}}\|}\right)$$
  Công thức này **bất biến với độ nghiêng đầu (roll), khoảng cách tới camera và tiêu cự**, chạy < 0.01 ms và không gặp lỗi lật góc như 5-point `solvePnP`.
- **3 vùng góc tách biệt (biên `±6°`, có vùng đệm 3° giữa các góc):**
  - Mốc `-15°`: nhận trong khoảng `[-21°, -9°]`
  - Mốc `0°`: nhận trong khoảng `[-6°, +6°]`
  - Mốc `+15°`: nhận trong khoảng `[+9°, +21°]`
- **Cổng chất lượng khi đăng ký (`enrollment_gate`):** Chấp nhận khung hình khi thỏa đồng thời: đúng **1 khuôn mặt**, `det_score >= 0.6`, kích thước mặt `>= 80 px`, độ nét Laplacian trên ảnh căn chỉnh `sharpness_score >= 20.0`, và cách lần chụp trước tối thiểu `0.35–0.4s`.
- **Chấm điểm xác thực (`aggregation_mode = 'max'`):** Tính tích vô hướng giữa vector live và cả 3 vector góc đã lưu, chọn giá trị lớn nhất (`max`) để so với `τ = 0.3372`, đồng thời trả về chính xác `matched_pose_bin` và `matched_emb_id`.

---

### 3.3. Thiết kế & Hiện thực Cơ sở dữ liệu PostgreSQL 16 (Task 3 — Phương án A2)

#### Lược đồ 5 bảng (`storage/schema_pg.sql`)
1. **`model_registry`**: Lưu `model_version` (`scrfd500m_mbf_w600k_v1`), tên detector/embedder, số chiều `512`, ngưỡng `threshold_tau = 0.3372`, chế độ gộp `max`, số góc kỳ vọng `expected_k = 3`. Đảm bảo không bao giờ so khớp nhầm vector giữa hai phiên bản mô hình khác nhau.
2. **`users`**: Lưu `user_id` (PK), `full_name`, `role` (`student | faculty | admin`), `department`, `status` (`active | suspended | revoked`), `consent_signed`, `consent_at`, `created_at`, `updated_at`.
3. **`face_embeddings`**: Lưu các vector 512-D quan hệ 1-N với `users` (`ON DELETE CASCADE`) và FK tới `model_registry`. Có cột `pose_bin ∈ {-15, 0, 15}` (kèm partial unique index chống trùng góc active), `vector_format`, `is_encrypted`, `vector_data BYTEA`, `encryption_nonce` (ràng buộc `CHECK` đúng 12 byte khi bật mã hóa), siêu dữ liệu chất lượng (`yaw_deg`, `sharpness_score`, `det_score`, `face_size_px`), và composite index `(user_id, model_version, is_active)` cho truy vấn 1:1 độ phức tạp `O(log N)`.
4. **`access_logs`**: Lưu lịch sử mở cửa (`door_id`, `claimed_user_id`, `matched_emb_id`, `model_version`, `cosine_score`, `threshold_used`, `verdict`, `latency_db_ms`, `latency_total_ms`). **Không gắn khóa ngoại cứng tới `users`** để giữ nguyên nhật ký an ninh kể cả khi người dùng bị xóa cứng.
5. **`admin_audit_logs`**: Lưu lịch sử thao tác quản trị (`CREATE_USER`, `ENROLL_FACE`, `UPDATE_USER`, `UPDATE_EMBEDDINGS`, `DELETE_USER`, `REVOKE`), tuyệt đối không ghi vector thô.

#### Bảo mật, Toàn vẹn & Hợp đồng `FaceRepository`
- **`storage_gate` (`storage/vector_codec.py`):** Chặn mọi vector sai kích thước `(512,)`, chứa `NaN/Inf`, hoặc chưa chuẩn hóa L2 (`|norm - 1| >= 1e-5`).
- **Mã hóa AES-256-GCM gắn AAD:** Mỗi embedding được mã hóa với nonce ngẫu nhiên 12 byte và chuỗi xác thực liên kết `AAD = "user_id|model_version|embedding_id"`. Nếu ai đó chỉnh sửa 1 bit dữ liệu hoặc tráo ciphertext giữa 2 người dùng trong CSDL, giải mã lập tức thất bại (`InvalidTag`).
- **Truy vấn 1:1 tối ưu (`PostgresFaceRepository.get_user_embeddings`):** Thực hiện trong **1 vòng SQL duy nhất (`LEFT JOIN`)**, đồng thời kiểm tra chặt `users.status = 'active'` và `users.consent_signed = TRUE` (chặn ngay tài khoản bị `suspended` hoặc `revoked`).
- **Giao dịch nguyên tử (ACID):** Đăng ký 3 góc, cập nhật template và xóa cứng (`delete_user` với `ON DELETE CASCADE`) đều bọc trong transaction; lỗi giữa chừng sẽ rollback hoàn toàn, không để lại user mồ côi.
- **Ghi log linh hoạt:** Hỗ trợ cả ghi `access_logs` đồng bộ và bất đồng bộ qua hàng đợi nền (`async_logging=True`) để tối ưu độ trễ dưới tải đồng thời cao.

---

### 3.4. Giao diện Web tách biệt 2 luồng (`web_app.py` & `web/`)

Để thay thế thao tác phím tắt trên cửa sổ OpenCV + gõ terminal vốn làm đứng hình camera, hệ thống đã xây dựng ứng dụng web cục bộ bằng **FastAPI** với 2 trang tách biệt hoàn toàn:

- **Luồng Đăng ký (`/enroll`):**
  - Biểu mẫu nhập thông tin người dùng, bắt buộc tick đồng ý sinh trắc (Nghị định 13/2023), tùy chọn ghi đè.
  - Camera trực tiếp + **thước đo góc Yaw trực quan (`-25°..+25°`)** với 3 vùng mục tiêu xanh và 3 thẻ trạng thái `-15° / 0° / +15°`; khi đủ 3 góc hệ thống tự động lưu nguyên tử vào PostgreSQL.
  - Bảng quản lý user bên dưới hỗ trợ **Thu hồi / Kích hoạt lại** và **Xóa cứng (Right to Erasure)** trực tiếp.
- **Luồng Xác thực 1:1 (`/verify`):**
  - Giao diện trạm mở cửa tối giản (không chứa tính năng đăng ký hay xóa user).
  - Nhập `Claimed ID` + `door_id`, chọn **Xác thực ngay (Ghi log)** hoặc **Quét liên tục (Live)**.
  - Hiển thị banner kết quả lớn (`ACCEPT` / `REJECT` / `USER_NOT_FOUND` / `USER_INACTIVE` / `FTA`), **3 thanh điểm Cosine theo từng góc (`-15°`, `0°`, `+15°`)** có vạch ngưỡng `τ`, bảng độ trễ chi tiết (`Det + Emb + DB/AES = Tổng ms`) và bảng `access_logs` mới nhất từ PostgreSQL.

**Các REST API đã cung cấp (sẵn sàng bàn giao cho Task 4):**
- `GET /api/health` — Thông tin GPU/CPU, PostgreSQL, định dạng/mã hóa, `model_version`, `threshold_tau`.
- `POST /api/enroll/start`, `POST /api/enroll/frame`, `DELETE /api/enroll/{session_id}` — Vòng đời phiên đăng ký 3 góc (có TTL 5 phút, tự dọn RAM khi hủy).
- `POST /api/verify/frame` — Xác thực 1:1 cho 1 khung hình + ghi `access_logs` tùy chọn.
- `GET /api/users`, `PATCH /api/users/{user_id}/status`, `DELETE /api/users/{user_id}` — Quản trị user & Right to Erasure.
- `GET /api/logs` — Tra cứu nhật ký xác thực gần nhất.
- `POST /api/reenroll/start` — Bắt đầu phiên cập nhật 3 góc bằng `reenroll_token` (xem mục 3.5).

### 3.5. Nhắc đăng ký lại khuôn mặt sau 6 tháng

**Mục đích:** khuôn mặt thay đổi theo thời gian (tóc, cân nặng, tuổi), nên mẫu cũ dần khớp kém hơn. Sau 6 tháng, hệ thống nhắc user chụp lại 3 góc để thay toàn bộ vector.

**Cách hoạt động:**
- **Tuổi của bộ mẫu** = thời điểm tạo (`face_embeddings.created_at`) của vector cũ nhất. Khi ghi đè, vector cũ bị xóa và vector mới được chèn với `created_at` mới, nên **không cần thêm cột hay sửa schema**.
- **Ngưỡng:** `TEMPLATE_MAX_AGE_DAYS = 180` ngày (`storage/config.py`).
- **Chỉ nhắc, không chặn:** khi xác thực **ACCEPT** mà bộ mẫu quá 180 ngày, kết quả vẫn là `ACCEPT` (vẫn mở cửa), chỉ bật thêm cờ `reenroll_required`. REJECT hay các kết quả khác không bao giờ có lời nhắc.
- **Trên web (`/verify`):** khung kết quả chuyển màu vàng, kèm thông báo "Khuôn mặt đã đăng ký quá 6 tháng, nên cập nhật lại 3 góc." và nút **"Cập nhật khuôn mặt"**.
- **Mã cập nhật (`reenroll_token`):** chỉ được cấp sau khi xác thực thành công, dùng **một lần**, hết hạn sau **300 giây**, gắn với đúng `user_id` đó. Nút dẫn tới `/enroll?reenroll=<token>`: form thông tin bị ẩn vì hồ sơ đã có; trang dùng lại toàn bộ cổng chất lượng và chống giả mạo của luồng đăng ký.
- **Chống tráo người:** trong phiên cập nhật, mỗi khung chụp phải **khớp với mẫu cũ** (cosine ≥ τ). Nếu không khớp, khung bị bỏ và hiện thông báo "Khuôn mặt không khớp với người đã xác thực". Người khác không thể chen vào thay mặt sau khi chủ tài khoản đã xác thực.
- **Ghi đè:** đủ 3 góc thì `update_user_embeddings(..., reason="periodic_reenroll")` thay 3 vector trong **một transaction**: khóa dòng user, xóa vector cũ, chèn vector mới. Hồ sơ (tên, vai trò, consent) giữ nguyên. Audit ghi `UPDATE_EMBEDDINGS` với `reason = periodic_reenroll`.
- **Ứng dụng OpenCV:** khi khớp mà mẫu đã cũ, hiện chữ vàng `MATCH ... - re-enroll due: press E`. Bấm E rồi nhập mã user: nếu mẫu đã quá 6 tháng, ứng dụng đề nghị chụp lại 3 góc **giữ nguyên hồ sơ**, áp dụng cùng quy tắc như web (mỗi khung phải khớp mẫu cũ, ghi đè bằng `update_user_embeddings`). Chế độ JSON không lưu thời điểm tạo nên không bao giờ nhắc.
- **Tài khoản bị khóa giữa chừng:** nếu user bị thu hồi hoặc tạm khóa trong lúc đang chụp lại, bước lưu bị từ chối (HTTP 409) và vector cũ được giữ nguyên.
- **Chế độ quét liên tục (Live):** khi có lời nhắc, trang `/verify` tự dừng quét để nút "Cập nhật khuôn mặt" không bị vẽ lại liên tục.

**Hạn chế:** nếu mặt thay đổi nhiều đến mức không còn khớp mẫu cũ (REJECT), user không tự cập nhật được và phải nhờ quản trị ghi đè ở `/enroll` (ô "Ghi đè template mới").

**Cách kiểm thử:**
1. Tự động: `.\.venv\Scripts\pytest.exe -v` (cần Docker). Hai test liên quan là `test_pg_reenroll_reminder_after_max_age` và `test_periodic_reenroll_reminder_and_replace`.
2. Bằng tay. Vì không thể đợi 6 tháng, ta "làm cũ" mẫu bằng SQL:
   - Đăng ký user thử `SV_TEST` ở `/enroll`.
   - Làm cũ mẫu: `docker exec faceid_postgres psql -U faceid -d faceid_db -c "UPDATE face_embeddings SET created_at = NOW() - INTERVAL '181 days' WHERE user_id = 'SV_TEST';"`
   - Vào `/verify`, nhập `SV_TEST`. Kết quả phải là ACCEPT màu vàng, có nút "Cập nhật khuôn mặt".
   - Bấm nút, chụp lại 3 góc, rồi xác thực lại: lời nhắc phải biến mất.
   - Thử tráo người: một người khác đứng trước camera khi đang chụp lại. Hệ thống không được lấy mẫu.
   - Kiểm tra `created_at` đã mới: `docker exec faceid_postgres psql -U faceid -d faceid_db -c "SELECT pose_bin, created_at FROM face_embeddings WHERE user_id = 'SV_TEST';"`
   - Dọn dẹp: bấm "Xóa cứng" `SV_TEST` trong danh sách người dùng ở `/enroll`.

---

## 4. Kết quả kiểm thử & Benchmark thực tế

### 4.1. Kiểm thử tự động (`pytest` — 14/14 PASSED)
- **5 bài unit test** (`tests/test_storage_acid.py`): `storage_gate`, định dạng `fp32/fp16/int8`, mã hóa/giải mã AES-256-GCM + phát hiện giả mạo ciphertext & AAD, ước lượng Yaw bất biến xoay đầu, độ nét Laplacian.
- **7 bài test tích hợp PostgreSQL 16 (Thí nghiệm 3 — ACID/CRUD):** Seed `model_registry`, đăng ký 3 góc + xác thực `max`, **rollback nguyên tử khi ngắt lỗi giữa vector 2/3**, chặn thiếu consent & tài khoản `revoked`, cập nhật thay thế 3 vector, cô lập `model_version`, và **xóa cứng Right to Erasure** (xóa sạch `face_embeddings`, giữ nguyên `access_logs` và ghi `DELETE_USER` vào `admin_audit_logs`).
- **2 bài test tích hợp Web API** (`tests/test_web_api.py`): Kiểm tra trang `/`, `/enroll`, `/verify`, `/api/health` và toàn bộ vòng đời đăng ký 3 góc → chống trùng 409 → `ACCEPT` / `REJECT` / `FTA` / `USER_INACTIVE` → xóa cứng qua HTTP.

### 4.2. Lượng tử hóa & Chi phí mã hóa AES-256-GCM (Thí nghiệm 4)

| Định dạng | Dung lượng / 1 vector | Sai số `\|Δs\|_max` | Tỉ lệ đảo quyết định | Giải mã 3 góc p99 |
| --- | ---: | ---: | ---: | ---: |
| V1 (`fp32`) | 2.048 bytes | `0.000000` | `0.000%` | 0.0052 ms |
| V2 (`fp16`) | 1.024 bytes | `0.000038` | `0.000%` | 0.0625 ms |
| V3 (`int8`) | 520 bytes | `0.001118` | `0.000%` | 0.0230 ms |
| **V4 (`fp32 + AES-256-GCM`)** | **2.076 bytes** | **`0.000000`** | **`0.000%`** | **0.0214 ms** |

→ Chọn mặc định **V4 (`fp32 + AES-256-GCM`)**: không mất độ chính xác (`|Δs| = 0`), chi phí giải mã 3 vector chỉ **0.0214 ms** (`<< 1 ms`).

### 4.3. Độ trễ 1:1 & Tài nguyên PostgreSQL 16 (Thí nghiệm 1 & 5)
Đo trên máy thực với `n = 1.000` truy vấn (sau 100 warm-up), **5.000 người dùng × 3 góc = 15.000 vector mã hóa AES-256-GCM** (chi tiết trong `benchmark_result/db_benchmark_raw.csv`):

| Chế độ ghi `access_logs` | Tải đồng thời | p50 (ms) | p95 (ms) | p99 (ms) | Lỗi lock | RAM Container | Kết quả (`p99 ≤ 20 ms`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Đồng bộ (`sync_log`) | 1 luồng | 5.90 | 9.65 | 13.25 | 0 | 134.5 MB | **PASS** |
| Đồng bộ (`sync_log`) | 10 luồng | 12.14 | 15.71 | 18.73 | 0 | 134.4 MB | **PASS** |
| **Bất đồng bộ (`async_log`)** | 1 luồng | 2.37 | 3.46 | **4.39** | 0 | 181.0 MB | **PASS** |
| **Bất đồng bộ (`async_log`)** | **10 luồng** | 7.97 | 11.42 | **13.69** | 0 | 182.3 MB | **PASS** |
| Bất đồng bộ (`async_log`) | 50 luồng *(stress)* | 44.54 | 60.41 | 69.33 | **0** | 185.9 MB | 0% lỗi lock *(xếp hàng trên pool 30 kết nối)* |

- **Dung lượng đĩa** (5.000 users × 3 góc, gồm cả index): **48.86 MB**.
- **Tổng RAM hệ thống:** Container PostgreSQL ~134–186 MB + pipeline AI (~150–200 MB) → nằm gọn trong ngân sách **≤ 500 MB**.

### 4.4. Bảng tổng hợp đối chiếu NFR

| Yêu cầu phi chức năng (NFR) | Kết quả đo được | Trạng thái |
| --- | --- | :---: |
| TAR ≥ 99% (tại FAR ≤ 0.1% trên LFW) | **99.33%** (`τ = 0.2370`); 98.13% tại `τ = 0.3372` (FAR 0.033%) | ✅ Đạt |
| EER < 1.5% | **0.40% – 0.47%** | ✅ Đạt |
| Độ trễ CSDL + giải mã + so khớp 1:1 (p99 ≤ 20 ms @ 10 luồng) | **13.69 ms** (`async_log`) / **18.73 ms** (`sync_log`) | ✅ Đạt |
| Tổng độ trễ đầu-cuối ≤ 300 ms | AI GPU ~19.2 ms + DB ~13.7 ms ≈ **33 ms** (`<< 300 ms`) | ✅ Đạt |
| Tổng RAM hệ thống ≤ 500 MB | PostgreSQL ~135–186 MB + AI ~150–200 MB (**≤ 390 MB**) | ✅ Đạt |
| Sai số lượng tử hóa `\|Δs\| < 10⁻³` | **`0.000000`** (`fp32 + AES-256-GCM`) | ✅ Đạt |
| Kích thước mô hình ≤ 15 MB | **16.14 MB** *(vượt nhẹ 1.14 MB — nhỏ nhất vẫn đạt độ chính xác)* | ⚠️ Chấp nhận |
| Tuân thủ Nghị định 13/2023/NĐ-CP | Consent, không lưu ảnh gốc, AES-256-GCM, Hard Delete, Audit Log | ✅ Đạt |

---

## 5. Những hạng mục còn lại / Hướng mở rộng (Phase 2)

1. **Hoàn thiện thực nghiệm webcam thực tế (Task 1):** Thu thập đủ tối thiểu **15 lượt genuine** (sáng/tối × 40/80/120 cm, đeo kính, nghiêng đầu) và **5 lượt impostor** vào `local_webcam_eval.csv`, chạy `python analyze_eval.py` để tạo `eval_score_hist.png`, điền bảng *Results* trong `README.md` và quay video demo 15–30 giây.
2. **Chống giả mạo (Liveness / Anti-spoofing):** Hiện hệ thống **chưa có liveness detection**, nên ảnh in hoặc màn hình điện thoại vẫn có thể vượt qua. Đây là hạn chế đã ghi nhận rõ để bổ sung ở Phase 2 (phát hiện chớp mắt, thử thách chuyển động đầu, camera IR/depth hoặc mô hình miniFASNet).
3. **Bảo mật triển khai Intranet thực tế:** Bổ sung đăng nhập & phân quyền (JWT/RBAC) cho cổng `/enroll` và API quản trị, bật HTTPS/TLS nội bộ để các thiết bị khác trong mạng LAN truy cập camera qua trình duyệt, quản lý khóa tập trung (KMS/Vault) và lịch sao lưu/phục hồi (backup/restore) định kỳ cho PostgreSQL.
