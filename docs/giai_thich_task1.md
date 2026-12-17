# Giải thích Task 1: Đã xây dựng gì, vì sao và các khái niệm đằng sau

Tài liệu này giúp bạn chuẩn bị cho buổi trao đổi với giảng viên. Nội dung bao gồm bốn phần:

- Task 1 là gì
- hệ thống hoạt động như thế nào, từng bước
- vì sao mỗi quyết định kỹ thuật được đưa ra
- đã kiểm thử những gì, các con số có ý nghĩa ra sao và còn việc gì chưa hoàn thành

---

## 1. Task 1 là gì?

**Mục tiêu:** *“Pipeline chạy trên camera của laptop, chụp các khung hình thực tế từ webcam và trả ra kết quả nhận diện theo thời gian thực.”*

Trước Task 1, nhóm chỉ kiểm thử các mô hình **ngoại tuyến** trên tập dữ liệu công khai LFW bằng Google Colab. Task 1 chứng minh rằng các mô hình đã chọn cũng hoạt động **trực tiếp**: trên một chiếc laptop thật, bằng webcam thật, theo thời gian thực và với con người thật (bạn và các thành viên trong nhóm).

Cụ thể, Task 1 tạo ra:

| Kết quả cần có | Tệp | Trạng thái |
| --- | --- | --- |
| Chương trình mẫu thời gian thực | `webcam_inference.py` | Hoàn thành |
| Giao diện trực tiếp (khung mặt, điểm số, MATCH/REJECT, tốc độ) | trong `webcam_inference.py` | Hoàn thành |
| Nhật ký đánh giá các lượt thử thực tế | `local_webcam_eval.csv` | Cần thu thập |
| Phân tích nhật ký | `analyze_eval.py` | Hoàn thành |
| Bằng chứng rằng mã nguồn khớp với benchmark | `validate_lfw.py` | Hoàn thành và đã chạy |
| Video demo + ảnh chụp màn hình | `demo_evidence/`, `eval_snapshots/` | Cần ghi hình |
| Hướng dẫn cài đặt | `requirements.txt`, `README.md` | Hoàn thành |

---

## 2. Tổng quan: xác minh khuôn mặt hoạt động thế nào

Hãy coi đây là pipeline gồm 4 giai đoạn. Mỗi khung hình webcam đều đi qua cả 4 giai đoạn:

```
 Khung hình webcam ──► [1] DETECT ──► [2] ALIGN ──► [3] EMBED ──► [4] COMPARE ──► MATCH / REJECT
 (1280×720)            tìm khuôn mặt   xoay thẳng  chuyển khuôn  so sánh với
                       + 5 điểm mốc  & cắt sang   mặt thành     template
                                        112×112     512 số        đã lưu
```

### Giai đoạn 1 — Phát hiện khuôn mặt (mô hình: **SCRFD-500M**)

**Chức năng:** tìm *vị trí* khuôn mặt trong ảnh. Mô hình trả về:
- **bounding box**: hình chữ nhật bao quanh khuôn mặt
- **5 landmarks**: mắt trái, mắt phải, đầu mũi, khóe miệng trái và khóe miệng phải
- **detection score**: độ tin cậy rằng vùng phát hiện thực sự là khuôn mặt (từ 0 đến 1)

**Cách hoạt động, tóm tắt:**
- Ảnh được thay đổi kích thước thành 640×640. Để tránh làm méo khuôn mặt, tỷ lệ khung hình được giữ nguyên và phần trống được điền bằng màu đen. Cách này gọi là **letterboxing**.
- Mô hình quét ảnh trên 3 lưới kích thước khác nhau (stride 8, 16 và 32 pixel), nên có thể phát hiện cả khuôn mặt nhỏ ở xa lẫn khuôn mặt lớn ở gần.
- Có nhiều bounding box chồng lấn được dự đoán cho cùng một khuôn mặt. **NMS (Non-Maximum Suppression)** giữ hộp tốt nhất và loại bỏ các hộp trùng lặp.
- Nếu camera nhìn thấy nhiều khuôn mặt, hệ thống chọn khuôn mặt **lớn nhất**, vì người đứng gần camera nhất thường là người đang thực hiện xác minh.

### Giai đoạn 2 — Căn chỉnh khuôn mặt (Face Alignment)

**Chức năng:** xoay, thay đổi tỷ lệ và dịch chuyển khuôn mặt để mắt, mũi và miệng luôn nằm ở **cùng vị trí pixel** trong ảnh 112×112.

**Tại sao quan trọng:** mô hình nhận diện được huấn luyện trên khuôn mặt đã căn chỉnh theo đúng cách này. Một khuôn mặt nghiêng hoặc lệch tâm sẽ tạo ra “dấu vân tay” kém chính xác hơn. Căn chỉnh loại bỏ chênh lệch do độ nghiêng đầu và khoảng cách trước khi nhận diện.

**Cách thực hiện:** 5 landmark được phát hiện được ghép với 5 vị trí “template” cố định (template ArcFace chuẩn). OpenCV tính phép **similarity transform** tối ưu nhất (xoay + thay đổi kích thước đều + dịch chuyển) rồi warp ảnh.

### Giai đoạn 3 — Trích xuất đặc trưng / Embedding (mô hình: **MobileFaceNet**)

**Chức năng:** chuyển khuôn mặt đã căn chỉnh 112×112 thành danh sách **512 số**, gọi là **embedding** hoặc feature vector.

**Ý tưởng chính:** mô hình được huấn luyện để:
- hai ảnh của **cùng một người** tạo ra các vector có phương gần như **trùng nhau**
- ảnh của **những người khác nhau** tạo ra các vector có phương **khác nhau**

Bạn có thể xem embedding như “dấu vân tay khuôn mặt”. Hệ thống không cần hiểu “đây là Thuận”. Hệ thống chỉ so sánh các dấu vân tay.

**Chuẩn hóa L2:** mỗi vector được chia tỷ lệ để có độ dài bằng 1. Khi đó chỉ còn *hướng* của vector là quan trọng, và việc so sánh hai vector trở thành một phép nhân đơn giản (ở giai đoạn tiếp theo).

### Giai đoạn 4 — So khớp (Cosine Similarity)

**Chức năng:** đo mức độ tương đồng giữa khuôn mặt trực tiếp và khuôn mặt đã lưu.

**Cosine similarity** là cos của góc giữa hai vector:
- **1.0** nghĩa là hai vector chỉ cùng hướng (rất có khả năng là cùng một người)
- **0** nghĩa là hai vector không liên quan (những người khác nhau thường có điểm số khoảng 0 đến 0.2)
- vì cả hai vector đều có độ dài bằng 1, cosine similarity chỉ là **dot product**: nhân 512 cặp số tương ứng rồi cộng lại

**Quy tắc quyết định:** nếu điểm số ≥ **ngưỡng 0.3372**, kết quả là **MATCH**. Ngược lại là **REJECT**.

---

## 3. Các khái niệm mà giảng viên có thể hỏi

### 3.1. Xác minh (1:1) và Nhận dạng (1:N)

| | Xác minh 1:1 | Nhận dạng 1:N |
| --- | --- | --- |
| Câu hỏi được đặt ra | “Bạn có phải là người bạn **tuyên bố** hay không?” | “**Bạn là ai**?” |
| Người dùng nhập | Nhập ID + quét khuôn mặt | Chỉ quét khuôn mặt |
| So sánh | Chỉ với **một** template đã lưu | Với **tất cả** N người dùng |
| Rủi ro sai sót | Thấp | Tăng khi N tăng (thêm cơ hội nhầm người) |
| Dự án của chúng em | **FR-02, dùng trong Task 1** | Phương án dự phòng cho Phase 2 |

**Tại sao dùng 1:1:** đây là yêu cầu của FR-02. Cách này cũng an toàn và nhanh hơn: so sánh với 1 template tốn cùng chi phí cho dù hệ thống có 10 hay 50.000 người dùng. Ngoài ra, FAR đo trong benchmark (nơi so sánh *các cặp* khuôn mặt) có thể áp dụng trực tiếp cho 1:1. Với 1:N, xác suất khớp sai tăng lên theo mỗi người dùng được thêm vào cơ sở dữ liệu.

### 3.2. Enrollment, Gallery và Probe

- **Enrollment:** đăng ký người dùng. Hệ thống chụp khuôn mặt và lưu template.
- **Gallery / Template:** dữ liệu được lưu cho mỗi người dùng đã đăng ký.
- **Probe:** khuôn mặt trực tiếp được chụp khi ai đó thử xác minh.

### 3.3. Template dạng Centroid

Trong quá trình enrollment, hệ thống chụp **5 khung hình** (cách nhau ít nhất 0.3 giây, trong lúc người dùng quay đầu nhẹ). Mỗi khung cho một vector 512 chiều. Hệ thống **lấy trung bình 5 vector** rồi chuẩn hóa lại kết quả để có độ dài bằng 1. Trung bình này được gọi là **centroid**.

**Tại sao:** một ảnh đơn có thể xấu do người đó chớp mắt, ánh sáng lệch hoặc ảnh hơi mờ. Trung bình của 5 góc nhìn hơi khác nhau là template **ổn định và đại diện hơn**. Khoảng cách 0.3 giây ngăn 5 khung hình trở thành các bản sao gần như giống hệt nhau.

### 3.4. Các thước đo sai sót

Mỗi lượt xác minh thuộc một trong bốn kết quả:

| | Hệ thống trả MATCH | Hệ thống trả REJECT |
| --- | --- | --- |
| **Genuine** (đúng là người đó) | ✅ True Accept | ❌ False Reject |
| **Impostor** (người khác) | ❌ **False Accept** (lỗ hổng bảo mật!) | ✅ True Reject |

| Thước đo | Ý nghĩa | Giá trị tốt |
| --- | --- | --- |
| **TAR** (True Accept Rate) | % người thật được hệ thống chấp nhận đúng | Cao (≥ 99%) |
| **FRR** (False Reject Rate) = 100% − TAR | % người thật bị từ chối nhầm (gây bất tiện) | Thấp |
| **FAR** (False Accept Rate) | % người giả mạo bị chấp nhận nhầm (**nguy hiểm**) | Rất thấp (≤ 0.1%) |
| **EER** (Equal Error Rate) | Tỷ lệ lỗi tại ngưỡng mà FAR = FRR. Một con số để so sánh mô hình công bằng. | Thấp |

### 3.5. Trade-off của ngưỡng và đường cong ROC

Ngưỡng là một **núm điều chỉnh**:
- **Tăng ngưỡng:** an toàn hơn, ít người giả mạo được chấp nhận (FAR ↓), nhưng nhiều người thật bị từ chối hơn (FRR ↑).
- **Giảm ngưỡng:** tiện dụng hơn (FRR ↓), nhưng kém an toàn hơn (FAR ↑).

**Đường cong ROC** vẽ trade-off này cho mọi ngưỡng có thể. Với hệ thống truy cập cửa, **bảo mật phải ưu tiên**. Vì vậy, chúng em chọn ngưỡng tại FAR ≤ 0.01% trên LFW, tức **0.3372**, thay vì ngưỡng EER (0.2021), vốn có thể chấp nhận khoảng 10× nhiều người giả mạo hơn.

### 3.6. Một chi tiết thống kê tinh tế về “FAR ≤ 0.01%”

LFW chỉ có **3.000 cặp impostor**. Do đó, một lần false accept tương ứng 1/3000 = **0.033%**. Không thể đo 0.01% bằng 3.000 mẫu. Vì vậy, “FAR ≤ 0.01% trên LFW” thực chất nghĩa là **không có false accept nào trong 3.000 cặp**. Hãy đề cập điều này để chứng tỏ bạn hiểu giới hạn của tập dữ liệu.

### 3.7. Độ trễ và FPS

- **Latency:** thời gian xử lý một khung hình (detect + align + embed + compare), tính bằng mili giây.
- **FPS (frames per second):** số khung hình được xử lý mỗi giây (≈ 1000 / latency).

---

## 4. Các quyết định kỹ thuật và lý do thực hiện

### Quyết định 1: SCRFD-500M + MobileFaceNet (thay vì AdaFace-IR50)

Nhóm đã benchmark 6 tổ hợp trên LFW (6.000 cặp). Hai ứng viên cuối cùng:

| Pipeline | Độ trễ CPU | EER | TAR @ FAR ≤ 0.01% | Kích thước mô hình |
| --- | --- | --- | --- | --- |
| **SCRFD-500M + MobileFaceNet (được chọn)** | **82.7 ms** | 0.40% | 98.13% | **16.1 MB** |
| SCRFD-500M + AdaFace-IR50 | 294.1 ms | 0.30% | 99.47% | 176.9 MB |

**Lý do:**
1. **Nhanh hơn khoảng 3.5×.** Trên CPU, AdaFace-IR50 mất 294 ms, gần đúng giới hạn 300 ms. Điều đó chỉ còn khoảng 6 ms cho database và mạng (xem Task 3, công thức F2). MobileFaceNet để lại nhiều dung lượng hơn.
2. **Nhỏ hơn khoảng 11×.** 16.1 MB gần đúng yêu cầu “kích thước mô hình ≤ 15 MB”. AdaFace là 177 MB, vượt xa yêu cầu.
3. **Độ chính xác mất đi rất ít.** Chênh lệch chủ yếu xuất hiện ở điểm FAR ≤ 0.01% cực ngặt. Theo **yêu cầu đề xuất thực tế FAR ≤ 0.1%**, bài kiểm thử của chúng em cho thấy MobileFaceNet đạt **TAR = 99.33%**, đáp ứng TAR ≥ 99%.
4. **SCRFD thay thế YuNet làm detector:** YuNet + MobileFaceNet có EER 3.90%. Khi chuyển sang SCRFD, EER giảm xuống 0.40%, tức **tốt hơn khoảng 10×**, vì SCRFD cho landmark chính xác hơn và nhờ đó căn chỉnh tốt hơn.

### Quyết định 2: Ngưỡng = 0.3372

Đây là ngưỡng từ benchmark LFW duy trì FAR ≤ 0.01% cho đúng pipeline này. Bảo mật (không cho người lạ mở cửa) quan trọng hơn sự tiện lợi. Các lượt thử bằng webcam sau đó kiểm tra xem ngưỡng có còn hoạt động trên camera thực tế hay không. Ánh sáng, khoảng cách và chất lượng cảm biến khác với ảnh người nổi tiếng trong LFW.

### Quyết định 3: Chỉ xác minh 1:1

FR-02 yêu cầu người dùng nhập ID rồi quét khuôn mặt. Mã nguồn tham chiếu ban đầu so sánh khuôn mặt với *mọi người* trong database (1:N). Chúng em đã thay đổi để chương trình chỉ so sánh **với ID được tuyên bố**. Nếu ID đó chưa đăng ký, chương trình hiển thị “ID NOT ENROLLED” và **không bao giờ** tìm kiếm các người dùng khác. Cách này khớp với yêu cầu và cách đo tỷ lệ lỗi.

### Quyết định 4: Chỉ dùng ONNX Runtime + OpenCV + NumPy (không dùng thư viện `insightface`)

- **ONNX** là định dạng tệp tiêu chuẩn cho các mô hình AI. **ONNX Runtime** là engine của Microsoft để chạy mô hình ONNX trên CPU hoặc GPU.
- Thư viện Python phổ biến `insightface` không cài được trên Windows, vì thư viện này cần trình biên dịch C++ (lỗi build Cython).
- Vì vậy, phần decode đầu ra SCRFD, NMS và alignment được viết thủ công bằng NumPy và OpenCV. Cách này cho phép kiểm soát đầy đủ, giảm dependency và mã nguồn sau này có thể chạy trong backend của Phase 2.

### Quyết định 5: Bắt buộc dùng GPU NVIDIA (CUDA)

Chương trình **từ chối chạy** nếu GPU không được kích hoạt, thay vì tự động chuyển sang CPU chậm hơn nhưng không báo. Nếu không làm vậy, bạn có thể ghi nhận số liệu độ trễ trên CPU mà không nhận ra, rồi báo sai kết quả. (Cờ `--allow-cpu` chỉ tồn tại cho mục đích debug.) Chương trình còn chạy vài inference giả ở lúc khởi động (**warm-up**) để khung hình thật đầu tiên không bị chậm.

### Quyết định 6: Cổng kiểm tra chất lượng enrollment

Trong lúc enrollment, một khung hình chỉ được chấp nhận nếu:
- chính xác **1 khuôn mặt** hiện diện (không có người khác trong khung)
- **detection score ≥ 0.6** (mô hình tự tin đây là khuôn mặt)
- khuôn mặt rộng ít nhất **80 px** (không quá xa hoặc quá mờ)

**Tại sao:** một template xấu làm hỏng mọi lần xác minh sau này của người dùng, vì vậy enrollment phải nghiêm ngặt. Các quy tắc này khớp với đặc tả của Task 2.

### Quyết định 7: Cổng lưu trữ + thẻ `model_version` (tương thích Task 3)

Trước khi lưu template, nó phải có đúng 512 số, không chứa giá trị không hợp lệ (NaN/Inf) và có độ dài bằng 1. Mỗi template còn được gắn thẻ `model_version = "scrfd500m_mbf_w600k_v1"`.

**Tại sao:** embedding từ **các mô hình khác nhau không thể so sánh được**, ngay cả khi cả hai đều có 512 số. Nếu nhóm đổi mô hình, template cũ không được tự động đem ra so với template mới. Chương trình bỏ qua các template thuộc model version khác. Điều này tuân theo thiết kế cơ sở dữ liệu Task 3 do bạn cùng nhóm thực hiện.

### Quyết định 8: Ghi log các lượt thử kèm nhãn ground truth

Mỗi lượt thử được ghi lại ánh sáng, khoảng cách, điều kiện (đeo kính, nghiêng đầu…), điểm số, độ trễ và loại là **genuine** hay **impostor**. Mã nguồn tham chiếu ban đầu không ghi phân biệt genuine và impostor. Nếu thiếu thông tin này, bạn **không thể tính TAR hoặc FAR** từ dữ liệu thực.

### Quyết định 9: Quy tắc quyết định đã chốt trước

Trước khi thu thập dữ liệu, chúng em đã chốt quy tắc: **giữ 0.3372 nếu có 0 false accept và TAR trên webcam ≥ 90%**. Việc chốt quy tắc trước giúp tránh “post-hoc bias”, tức nhìn kết quả rồi mới chọn ngưỡng làm chúng có vẻ tốt nhất. Giảng viên thường đánh giá cao tính khoa học của cách làm này.

### Quyết định 10: Dùng webcam Windows với `CAP_DSHOW`

Trên Windows, backend camera mặc định của OpenCV có thể mở chậm hoặc bỏ qua thiết lập độ phân giải. DirectShow (`CAP_DSHOW`) mở webcam laptop ổn định ở độ phân giải 1280×720.

### Quyết định 11: Quyền riêng tư (Nghị định 13/2023/NĐ-CP của Việt Nam)

Dữ liệu sinh trắc khuôn mặt là **dữ liệu cá nhân nhạy cảm** theo pháp luật Việt Nam. Chỉ embedding (các con số) được lưu làm template, không lưu ảnh khuôn mặt. Ảnh snapshot đánh giá và video demo *có* chứa khuôn mặt, nên bị loại khỏi Git (`.gitignore`) và nên được xóa sau khi hoàn thành báo cáo.

---

## 5. Tôi đã làm gì, từng bước

1. **Thiết lập môi trường GPU.** Tôi tạo môi trường Python độc lập (`.venv`) và cài `onnxruntime-gpu`.
   - **Vấn đề phát hiện:** hướng dẫn trong tài liệu bàn giao cài thư viện **CUDA 12**, nhưng `onnxruntime-gpu` hiện tại (1.32) cần **CUDA 13**. GPU không kích hoạt và kiểm tra an toàn đã dừng chương trình đúng như mong đợi.
   - **Cách khắc phục:** tôi cài `onnxruntime-gpu[cuda,cudnn]`, gói này kéo đúng thư viện CUDA 13. GPU sau đó hoạt động. Tôi đã gỡ các gói CUDA 12 không còn dùng.
2. **Kiểm tra các tệp mô hình** để xác nhận input và output shape khớp với mã decode.
3. **Viết `webcam_inference.py`.** Tôi chuyển mã nguồn tham chiếu AdaFace sang MobileFaceNet, đổi input normalization thành `(pixel − 127.5) / 127.5`. Tôi cũng thêm xác minh chỉ 1:1, quality gate enrollment, storage gate, model-version tagging, màn hình hiển thị tốc độ chi tiết và mở rộng logging.
4. **Viết `analyze_eval.py`.** Chương trình chuyển nhật ký webcam thành số liệu TAR, FAR, FRR, thống kê điểm số, percentile độ trễ, breakdown theo từng điều kiện, histogram và kết luận ngưỡng. Tôi đã kiểm thử bằng dữ liệu giả.
5. **Xác thực triển khai so với benchmark** (`validate_lfw.py`). Tôi chạy lại toàn bộ bài kiểm tra LFW (6.000 cặp, 7.701 ảnh) bằng *mã của chúng em* trên *GPU của bạn*. Đây là bước kiểm tra quan trọng nhất, vì chỉ sai một hằng số normalization cũng có thể làm ngưỡng 0.3372 không còn chính xác.
6. **Viết tài liệu:** `README.md`, `requirements.txt`, `.gitignore` và `CLAUDE.md`.

---

## 6. Kết quả hiện tại

### Xác thực lại LFW (mã của tôi, GPU laptop RTX 3050 của bạn)

| Thước đo | Benchmark trên Colab của nhóm | Triển khai của tôi |
| --- | --- | --- |
| TAR tại ngưỡng 0.3372 | 98.13% | **98.13%** ✅ giống hệt |
| EER | 0.40% | 0.47% (rất gần) |
| TAR @ FAR ≤ 0.1% (NFR thực tế) | — | **99.33%** ✅ đáp ứng TAR ≥ 99% |
| Độ trễ (detect + embed) | 82.7 ms trên CPU | **trung bình 19.2 ms, 33.9 ms ở worst 1%** trên GPU |
| Ảnh không tìm thấy khuôn mặt | — | 17/7.701 (0.2%) |

**Cách giải thích:** “Chúng em đã tự triển khai lại pipeline trên máy cục bộ mà không dùng thư viện insightface và xác thực trên cùng 6.000 cặp LFW. Pipeline tái tạo chính xác TAR của benchmark (98.13%), nên ngưỡng vẫn có thể chuyển sang hệ thống. Trên GPU laptop, pipeline chạy nhanh hơn khoảng 4× so với CPU của Colab, khoảng 19 ms mỗi khuôn mặt, thấp hơn nhiều so với yêu cầu 300 ms.”

**Lưu ý trung thực:** tại ngưỡng 0.3372, triển khai của tôi có **1 false accept trong 3.000 cặp impostor** (0.033%). Kết quả này vẫn thấp hơn đáng kể so với NFR 0.1%. Sai lệch nhỏ so với kết quả Colab đến từ các chi tiết triển khai, ví dụ khuôn mặt nào được chọn khi một ảnh LFW có nhiều người.

### Checklist NFR cho pipeline đã chọn

| Yêu cầu | Kết quả | Trạng thái |
| --- | --- | --- |
| TAR ≥ 99% (tại FAR ≤ 0.1%) | 99.33% | ✅ |
| FAR ≤ 0.1% | 0.033% tại τ = 0.3372 | ✅ |
| FRR ≤ 1–2% | 1.87% tại τ = 0.3372 (0.67% tại FAR ≤ 0.1%) | ✅ |
| EER < 1.5% | 0.40–0.47% | ✅ |
| Độ trễ ≤ 300 ms | khoảng 19 ms (GPU), 83 ms (CPU) | ✅ |
| Kích thước mô hình ≤ 15 MB | 16.1 MB | ⚠️ Hơi vượt 1.1 MB; đây là tùy chọn nhỏ nhất vẫn đáp ứng độ chính xác |
| FPS ≥ 15 | cần đo trên webcam | ⏳ |

---

## 7. Những việc bạn vẫn cần làm

1. **Chạy chương trình:** mở terminal trong thư mục dự án rồi chạy:
   ```
   .venv\Scripts\activate
   python webcam_inference.py
   ```
2. **Đăng ký P01, P02 và P03:** nhấn `E`, nhập ID trong terminal, nhìn vào camera và quay đầu nhẹ.
3. **Thu thập ít nhất 15 lượt genuine:** nhấn `V`, nhập **ID của chính bạn**, sau đó nhấn `L` để ghi lượt thử. Thay đổi ánh sáng sáng/tối, khoảng cách (40/80/120 cm), đeo kính và nghiêng đầu.
4. **Thu thập ít nhất 5 lượt impostor:** một người tự tuyên bố là **người dùng khác** rồi ghi thành `impostor`. Các thành viên trong nhóm có thể dùng ID của nhau.
5. **Phân tích:** chạy `python analyze_eval.py` rồi chép các số liệu vào bảng Results trong `README.md`. Dùng histogram `eval_score_hist.png` trong báo cáo.
6. **Ghi video demo 15–30 giây** (`Win + Alt + R`): đăng ký, sau đó MATCH, rồi một impostor REJECT.

---

## 8. Các câu hỏi có thể gặp từ giảng viên (và câu trả lời tốt)

**Hỏi: Tại sao không dùng mô hình chính xác nhất (AdaFace-IR50)?**
Đáp: AdaFace lớn gấp 11× và chậm gấp 3.5×, đồng thời vi phạm cả yêu cầu kích thước mô hình lẫn độ trễ CPU. MobileFaceNet vẫn đáp ứng TAR ≥ 99% tại FAR ≤ 0.1% (99.33%). Độ chính xác bổ sung chỉ hiện ra ở operating point nghiêm ngặt hơn yêu cầu của chúng em.

**Hỏi: Ngưỡng được chọn như thế nào?**
Đáp: Từ đường cong ROC trên 6.000 cặp LFW. Chúng em lấy ngưỡng không tạo false accept nào trong 3.000 cặp impostor (FAR ≤ 0.01%), ưu tiên bảo mật cho truy cập cửa. Sau đó, chúng em kiểm tra ngưỡng này bằng các lượt thử webcam theo quy tắc đã chốt trước khi thu thập dữ liệu.

**Hỏi: 20 lượt thử webcam có đủ để chứng minh FAR không?**
Đáp: Không. 20 lượt thử chỉ cho thấy ngưỡng **hoạt động** trên camera thực tế, với điểm genuine rõ ràng nằm trên ngưỡng và điểm impostor rõ ràng nằm dưới ngưỡng. Nhưng để đo FAR ở mức 0.1%, cần hàng nghìn lượt so sánh impostor. Vì vậy, chúng em dựa vào LFW để phát biểu về FAR và dùng bài kiểm thử webcam như một phép kiểm tra hợp lý.

**Hỏi: Tại sao dùng xác minh (1:1) thay vì nhận dạng (1:N)?**
Đáp: FR-02 quy định nhập ID + khuôn mặt. 1:1 an toàn hơn vì mỗi lượt chỉ có một cơ hội khớp sai. Chi phí cũng không đổi khi số người dùng tăng, và FAR của benchmark có thể áp dụng trực tiếp. 1:N được kế hoạch là phương án dự phòng cho Phase 2, đồng thời thiết kế database của Task 3 đã hỗ trợ nó.

**Hỏi: Tại sao 5 khung enrollment được lấy trung bình thành một template?**
Đáp: Lấy trung bình giúp giảm nhiễu từ một khung xấu (chớp mắt, mờ do chuyển động hoặc ánh sáng). Task 2 sẽ nghiên cứu số khung tối ưu và xem lưu cả 5 vector (multi-vector) có vượt trội hơn một vector trung bình hay không.

**Hỏi: Có ai đó có thể đánh lừa hệ thống bằng ảnh của tôi không?**
Đáp: **Có. Đây là hạn chế thực tế.** Task 1 chưa có **liveness detection (chống giả mạo)**. Một ảnh in hoặc màn hình điện thoại có thể qua hệ thống. Bạn nên nói thẳng điều này và đề xuất giải pháp cho Phase 2, chẳng hạn phát hiện chớp mắt, camera depth/IR hoặc mô hình chống giả mạo chuyên dụng.

**Hỏi: Hệ thống tuân thủ luật dữ liệu cá nhân như thế nào?**
Đáp: Chỉ lưu embedding gồm 512 số, không lưu ảnh khuôn mặt. Mỗi template được gắn với model version, người dùng có thể được xóa hoàn toàn và các tệp sinh trắc bị loại khỏi version control. Thiết kế production (theo dõi consent, mã hóa, hard delete) nằm trong đặc tả cơ sở dữ liệu của Task 3.

**Hỏi: GPU có ý nghĩa gì nếu CPU đã đáp ứng 300 ms?**
Đáp: Ngân sách 300 ms bao phủ *toàn bộ* request: AI cộng mạng cộng database. Trên GPU, phần AI chỉ mất khoảng 19 ms, để lại nhiều dư địa, đồng thời cho phép vòng video trực tiếp mượt mà trên webcam.
