# Task 1: Hướng dẫn chạy

Prototype xác minh khuôn mặt **1:1** qua webcam laptop: nhập `user_id`, đưa mặt vào camera, hệ thống so với **đúng template của ID đó** rồi báo **MATCH** hoặc **REJECT**.

## 1. Trong thư mục có gì

| File | Dùng để |
| --- | --- |
| `webcam_inference.py` | Chương trình chính |
| `analyze_eval.py` | Tính TAR/FAR/FRR, độ trễ và vẽ histogram từ `local_webcam_eval.csv` |
| `validate_lfw.py` | Chạy lại pipeline trên 6.000 cặp ảnh LFW (không bắt buộc) |
| `models/` | 2 model ONNX: SCRFD-500M (phát hiện mặt) và MobileFaceNet (trích embedding) |
| `requirements.txt` | Thư viện cần cài cho máy có GPU NVIDIA |
| `benchmark_result/`, `benchmark_dataset/` | Kết quả benchmark và danh sách cặp LFW |
| `README.md` | Tài liệu kỹ thuật (tiếng Anh) |
| `docs/giai_thich_task1.md` | **Giải thích chi tiết**: khái niệm, lý do chọn từng quyết định, Q&A với giảng viên |
| `docs/giai_thich_toan_hoc.md` | Giải thích toán học từng bước |

Các file/thư mục `local_db/`, `eval_snapshots/`, `local_webcam_eval.csv` **tự sinh ra khi chạy**. Dữ liệu khuôn mặt đã đăng ký trên máy cũ không được gửi kèm, nên bạn cần đăng ký lại.

## 2. Cài đặt (Windows, Python 3.13)

Giải nén, mở PowerShell **ngay trong thư mục này** (thư mục chứa `webcam_inference.py`):

```powershell
python -m venv .venv
.venv\Scripts\activate
```

Nếu PowerShell chặn lệnh `activate`, chạy dòng này rồi thử lại:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Sau đó chọn **một** trong hai cách:

**Cách A: máy có GPU NVIDIA** (driver ≥ 580, xem bằng `nvidia-smi`). Gói CUDA khá nặng nên tải hơi lâu.

```powershell
pip install -r requirements.txt
python -c "import onnxruntime as ort; ort.preload_dlls(); print(ort.get_available_providers())"
```

Lệnh cuối phải in ra `CUDAExecutionProvider`.

**Cách B: máy không có GPU NVIDIA.** Chạy được nhưng chậm hơn; đừng lấy số độ trễ này để báo cáo.

```powershell
pip install onnxruntime opencv-python numpy matplotlib
```

Không cài cả `onnxruntime` và `onnxruntime-gpu` trong cùng một venv.

## 3. Chạy

```powershell
python webcam_inference.py               # Cách A (GPU)
python webcam_inference.py --allow-cpu   # Cách B (CPU)
```

Thêm `--camera 1` nếu muốn dùng webcam khác.

**Bấm phím trong cửa sổ camera** (tắt Caps Lock và bộ gõ tiếng Việt), còn **nhập chữ thì ở terminal**. Video đứng hình trong lúc chờ nhập là bình thường.

| Phím | Chức năng |
| --- | --- |
| `E` | Đăng ký khuôn mặt (chụp 5 khung hình) |
| `V` | Nhập ID cần xác minh |
| `C` | Bỏ ID đang xác minh |
| `L` | Ghi lượt thử vào CSV và lưu ảnh chụp |
| `R` | Xóa toàn bộ người đã đăng ký |
| `Q` | Thoát |

**Thử nhanh:**
1. Bấm `E`, qua terminal nhập ID (ví dụ `P01`) rồi Enter. Nhìn camera, xoay đầu nhẹ đến khi terminal báo `Enrolled 'P01'`.
2. Bấm `V`, nhập `P01`. Khung xanh **MATCH** là đúng.
3. Nhờ người khác ngồi vào, vẫn để ID `P01`. Phải ra khung đỏ **REJECT**.

## 4. Cách hoạt động (tóm tắt)

```
Khung hình → SCRFD-500M → Căn chỉnh → MobileFaceNet → So cosine với → ≥ 0.3372: MATCH
 webcam      mặt + 5 mốc   112×112     vector 512-D    template        < 0.3372: REJECT
```

- **Template:** trung bình 5 vector lúc đăng ký (centroid), chuẩn hóa L2, lưu trong `local_db/enrolled_faces.json`. Không lưu ảnh mặt làm template.
- **Ngưỡng 0.3372:** lấy từ benchmark LFW của nhóm tại FAR ≤ 0.01%.
- **Kết quả kiểm tra trên LFW với code này:** TAR 98.13%, FAR 0.033% (1/3000), trung bình 19.2 ms mỗi ảnh trên RTX 3050 Laptop.
- **Chưa có chống giả mạo (liveness):** ảnh in hoặc ảnh trên điện thoại có thể qua mặt hệ thống.

Đọc đầy đủ ở `docs/giai_thich_task1.md`.

## 5. Phần còn lại của Task 1

Code đã xong; **chưa có số liệu webcam thực tế**:

1. Đăng ký các thành viên (P01, P02, P03).
2. Ghi **≥ 15 lượt genuine** (dùng ID của chính mình): sáng/tối × 40/80/120 cm, thêm đeo kính, nghiêng đầu. Mỗi lượt bấm `L`, loại `genuine`.
3. Ghi **≥ 5 lượt impostor** (dùng ID của người khác): bấm `L`, loại `impostor`.
4. Chạy `python analyze_eval.py`, điền bảng *Results* trong `README.md`.
5. Quay video demo 15–30 giây: đăng ký → MATCH → REJECT.

## 6. Lỗi thường gặp

| Lỗi | Cách xử lý |
| --- | --- |
| `Failed to activate GPU!` | Chạy lại `pip install -r requirements.txt` trong venv và kiểm tra driver, hoặc thêm `--allow-cpu`. Thông báo có nhắc `nvidia-*-cu12` nhưng đó là thông tin cũ: bản này cần **CUDA 13**, đừng cài cu12 |
| `cudart64_13.dll not found` | Thiếu gói CUDA: chạy lại `pip install -r requirements.txt` |
| Không tìm thấy file `.onnx` | Đang đứng sai thư mục: `cd` vào thư mục chứa `webcam_inference.py` |
| `cannot open the laptop webcam!` | Đóng Zoom/Teams/Camera, kiểm tra quyền camera của Windows, hoặc thử `--camera 1` |
| Bấm phím không ăn | Click vào cửa sổ camera, tắt Caps Lock và bộ gõ tiếng Việt |
| Đăng ký mãi không đủ 5/5 | Chỉ để 1 người trong khung, ngồi gần hơn, đủ sáng |
| `analyze_eval.py` báo không có file CSV | Chưa ghi lượt thử nào, bấm `L` trước |

## 7. Quyền riêng tư

`local_db/`, `eval_snapshots/` và video demo là dữ liệu sinh trắc (Nghị định 13/2023/NĐ-CP): **không đẩy lên Git**, xóa sau khi nộp báo cáo.
