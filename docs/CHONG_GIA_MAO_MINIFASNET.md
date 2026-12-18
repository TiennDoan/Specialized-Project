# Chống giả mạo khuôn mặt (anti-spoofing) bằng MiniFASNet

Tài liệu này gồm 2 phần:
- **Phần A:** model được gắn vào hệ thống thế nào (luồng xử lý, ngưỡng, kết quả `SPOOF`, cách tự đo).
- **Phần B:** vì sao nhóm chọn MiniFASNet (so sánh với các model khác, có dẫn nguồn).

Thuật ngữ:
- **Tấn công trình diễn (presentation attack):** đưa ảnh in, ảnh/video trên màn hình điện thoại, laptop... ra trước camera để giả làm người khác.
- **APCER:** tỉ lệ ảnh giả bị nhận nhầm là thật (giả lọt qua).
- **BPCER:** tỉ lệ người thật bị nhận nhầm là giả (chặn nhầm).
- **ACER** = (APCER + BPCER) / 2. Cả ba càng thấp càng tốt.

---

# Phần A. Tích hợp vào hệ thống

## A1. File model

| Mục | Giá trị |
|---|---|
| File | `models/MiniFASNet.onnx` (thư mục `models/` bị gitignore, phải tự chép vào) |
| Nguồn | Facenox `face-antispoof-onnx`, commit `2f8dd93` [2], giấy phép Apache-2.0 |
| Đầu vào | `input`, dạng `[N, 3, 128, 128]`, float32, RGB, giá trị 0–1 |
| Đầu ra | `output`, dạng `[N, 2]`, logit thô: chỉ số 0 = **thật**, chỉ số 1 = **giả** |
| SHA-256 file đang dùng | `c7752c4c6315e7779fc6f3124e8d352e7583b0a55bcd1497a4162b0a54150c2c` |

> **Lưu ý quan trọng:** file đang dùng (1.912.594 byte, git blob `810af58e…`) trùng với `models/best/97.80/best_model.onnx` trong Facenox commit `2f8dd93`, tức là **checkpoint cũ 97.80**, không phải bản lượng tử hóa. File nhóm đã đếm tham số ở mục B1 (SHA-256 `af2381b8…a42b6`) là checkpoint **98.20** (`models/best/98.20/best_model.onnx`). Vì vậy các số APCER/BPCER/ACER ở mục B2 (lấy từ `current_best/metrics.json`) **nhiều khả năng không mô tả file đang chạy**. Muốn dùng đúng các số đó thì thay file bằng bản 98.20; nếu giữ bản 97.80 thì không được trích dẫn số ở B2 cho hệ thống.

## A2. Vị trí trong luồng xử lý

```
Khung hình (BGR, không lật)
  → SCRFD-500M: tìm khuôn mặt, chọn mặt lớn nhất
  → MiniFASNet: chấm điểm "thật"            ← BƯỚC MỚI
       ├─ giả  → dừng: verify trả SPOOF / enroll không lấy mẫu
       └─ thật → căn chỉnh 5 điểm → MobileFaceNet → so khớp 1:1 như cũ
```

Kiểm tra chạy **trước** bước trích đặc trưng, nên khung hình giả không tốn thời gian tính embedding và không bao giờ được lưu thành template.

## A3. Tiền xử lý (giống hệt Facenox)

Cài trong `anti_spoof.py`, hàm `crop_for_liveness`. Làm đúng theo `src/inference/preprocess.py` của [2]:
1. Lấy khung vuông, tâm trùng tâm bbox, cạnh = cạnh dài nhất của bbox × **1,5**. Model cần thấy cả vùng quanh mặt (viền giấy, viền màn hình).
2. Phần vượt ra ngoài ảnh được bù bằng **phản chiếu** (`cv2.BORDER_REFLECT_101`).
3. Đổi kích thước về **128×128** (`INTER_AREA` khi thu nhỏ, `INTER_LANCZOS4` khi phóng to).
4. Đổi BGR → **RGB**, chia **255**, không trừ trung bình, xếp kênh CHW.

Nếu bbox nằm hoàn toàn ngoài ảnh, hàm báo lỗi `ValueError`.

**Điều kiện vị trí trước khi chấm điểm** (`liveness_input_ok`): giống bộ phát hiện của Facenox (`src/detection/face.py`), chỉ chấm mặt có cạnh ngắn **≥ 60 px** và cách mọi mép ảnh **≥ 5 px**. Mặt quá nhỏ hoặc bị cắt ở mép nằm ngoài phân bố dữ liệu huấn luyện và dễ bị nhận nhầm là giả. Khi không đạt, hệ thống trả `FTA` với thông báo "Hãy lại gần và đưa khuôn mặt vào giữa khung hình." thay vì `SPOOF`, để không ghi nhầm người thật thành tấn công.

## A4. Ngưỡng quyết định

- Điểm `liveness_score` = xác suất softmax của lớp "thật" = `1 / (1 + e^(logit_giả − logit_thật))`.
- **Thật** khi `liveness_score ≥ LIVENESS_THRESHOLD = 0,5` (khai báo trong `anti_spoof.py`). Ngưỡng 0,5 tương đương "logit thật ≥ logit giả", là mặc định của Facenox.
- Ngưỡng này **chưa hiệu chỉnh** trên webcam của nhóm. Tăng ngưỡng thì chặn được nhiều ảnh giả hơn (APCER giảm) nhưng chặn nhầm người thật nhiều hơn (BPCER tăng).

## A5. Hành vi theo từng chức năng

| Chức năng | Khi phát hiện giả mạo |
|---|---|
| `/api/verify/frame` | Trả `verdict = "SPOOF"`, thông báo "Phát hiện khuôn mặt giả mạo (ảnh in / màn hình)". Không tính embedding, không so khớp. Nếu `log_event = true` thì ghi một dòng `SPOOF` vào `access_logs` |
| `/api/enroll/frame` | `gate_reason` = "Nghi ngờ giả mạo, hãy dùng khuôn mặt thật", không lấp góc nào |
| Ứng dụng OpenCV (`webcam_inference.py`) | Hiện chữ đỏ `SPOOF (live=…)`. Không lấy mẫu đăng ký, không so khớp. Phím [L] ghi lần thử với trạng thái `SPOOF` vào `local_webcam_eval.csv` và `access_logs`, nên các lần người thật bị chặn nhầm vẫn được tính vào FRR |
| Trang `/verify` | Hộp kết quả màu đỏ `SPOOF (live 0.xx)`; nhật ký hiện nhãn đỏ |

Mọi phản hồi của `/api/verify/frame` có thêm hai trường: `liveness_score` (null khi không thấy mặt) và `latency_liv_ms` (thời gian chạy MiniFASNet).

## A6. Cơ sở dữ liệu

Ràng buộc `CHECK` của cột `access_logs.verdict` được mở rộng thêm `'SPOOF'`. Dự án không có migration, nên `storage/schema_pg.sql` có thêm lệnh `ALTER TABLE ... DROP CONSTRAINT IF EXISTS` rồi `ADD CONSTRAINT`. Lệnh này chạy lại mỗi lần khởi động, nên CSDL cũ trong `pgdata/` cũng được cập nhật mà không mất dữ liệu.

## A7. Cách tự đo APCER / BPCER trên webcam

Các số ở Phần B do tác giả tự công bố trên CelebA-Spoof. Model có thể kém đi nhiều khi đổi camera hoặc ánh sáng (mục B4), nên nhóm phải tự đo:
1. Mở `/verify`, nhập một mã người dùng đã đăng ký, bật ghi nhật ký.
2. **Người thật:** mỗi thành viên thử khoảng 50 lần, ở 3 mức sáng (đủ sáng, tối, ngược sáng) và 3 góc (−15°, 0°, +15°).
3. **Tấn công:** khoảng 50 lần cho mỗi loại: ảnh in giấy A4, ảnh trên điện thoại, video phát trên laptop.
4. Đếm trong `access_logs`:
   - BPCER = số lần người thật bị `SPOOF` / tổng số lần thử người thật.
   - APCER = số lần tấn công **không** bị `SPOOF` / tổng số lần tấn công.
5. Nếu BPCER cao trong điều kiện tối, cân nhắc hạ ngưỡng hoặc yêu cầu đủ sáng; ghi lại ngưỡng đã chọn vào báo cáo.

## A8. Kiểm thử tự động

- `tests/test_anti_spoof.py`: kích thước và kiểu tensor, mặt sát mép ảnh, BGR → RGB, bbox ngoài ảnh, ý nghĩa chỉ số 0 = thật, chạy model thật trên CPU (bỏ qua nếu thiếu file).
- `tests/test_web_api.py::test_spoof_frame_rejected_in_verify_and_enroll`: khung giả bị trả `SPOOF`, được ghi log, không tính embedding, không lấp góc đăng ký; khung thật đi tiếp bình thường.

Các test này **không** chứng minh model phân biệt đúng thật/giả trên webcam; việc đó phải đo theo mục A7.

---

# Phần B. Vì sao chọn MiniFASNet

Ngày đối chiếu nguồn: 17/12/2026. Mã `[1]`...`[7]` trỏ tới danh sách nguồn ở mục B6.

**Tóm tắt:** nhóm chọn MiniFASNet (bản ONNX của Facenox) vì nhẹ, có sẵn ONNX, mã nguồn dùng giấy phép Apache-2.0 và chỉ cần webcam thường. Nhóm **không** chọn vì nó chính xác nhất: chưa có nguồn nào đo cả 4 model trong cùng điều kiện. Model đã được tích hợp (Phần A) nhưng **chưa được đo trên webcam của nhóm**.

## B1. Độ nặng

| Model | Tham số | GFLOPs | Nguồn |
|---|---|---|---|
| MiniFASNetV2 (bản gốc Minivision) | 0,435M | 0,081 | [1], bảng trong README |
| **MiniFASNetV2-SE (Facenox, bản nhóm chọn)** | **0,468M** (a) | ~0,104 (a) | Nhóm tự đếm trên file ONNX của [2] |
| MobileNetV3, `MN3_large` | 3,02M | 0,15 | [3], bảng trong README |
| MobileNetV3, `MN3_small_075` | 0,6M | 0,03 | [3], bảng trong README |
| MobileNetV3 (bản của bài CVPRW) | 4,75M | 0,38 | [4], Table 7 |
| AENet | 11,22M (b) | 3,64 | [3]; GFLOPs trùng với [4], Table 7 |
| CDCN | 2,25M | 48 | [7], Table 1 |

**(a)** Nhóm tự đếm vì tài liệu của Facenox không thống nhất: `ARCHITECTURE.md` ghi khoảng 1,8M, còn `metrics.json` ghi 695.971. File `models/best/98.20/best_model.onnx` (SHA-256 `af2381b8…a42b6`) có 468.435 tham số. Số 0,104 là số phép nhân-cộng (GMAC) của các lớp Conv và MatMul với ảnh 128×128. Các nguồn khác có thể đếm FLOPs theo quy ước khác. Xem lưu ý ở mục A1: file đang dùng trong dự án có SHA-256 khác.

**(b)** Table 7 của [4] ghi AENet có "42.70" triệu tham số. Table 5 của bài gốc [5] ghi 42.7 nhưng đơn vị là **MB**. 11,2 triệu tham số × 4 byte ≈ 42,7 MB, nên nhiều khả năng [4] ghi nhầm đơn vị. Đây là suy luận của nhóm.

## B2. Sai số trên CelebA-Spoof (%)

| Model | APCER | BPCER | ACER | Nguồn |
|---|---|---|---|---|
| **MiniFASNetV2-SE (Facenox)** | 1,27 (c) | 2,42 (c) | 1,85 (c) | [2], `metrics.json` |
| MobileNetV3, `MN3_large` | 0,69 | 6,92 | 3,80 | [3], bảng trong README |
| MobileNetV3 | 5,46 | 0,96 | 3,21 | [4], Table 1 |
| AENet (do repo MN3 báo cáo) | 0,23 | 6,27 | 3,25 | [3], bảng trong README |
| AENet C,S,G | 2,29 | 0,96 | 1,63 | [5], Table 5 |
| CDCN | – | – | – | Không tìm thấy |

**(c)** Facenox không công bố trực tiếp ba số này. Nhóm tính từ ma trận nhầm lẫn:
- APCER = 493 / (493 + 38.296) = 1,27%
- BPCER = 789 / (31.760 + 789) = 2,42%
- ACER = (1,27 + 2,42) / 2 ≈ 1,85%

### Không được dùng bảng này để xếp hạng
1. **Khác tập ảnh đo.** Facenox ghi `validation_samples: 71338`. Đây là tập *validation*, không có bằng chứng là tập test chuẩn. Nếu tập này cũng được dùng để chọn phiên bản tốt nhất thì kết quả có thể đẹp hơn thực tế.
2. **Khác người đo, khác cách huấn luyện.** Cùng là MobileNetV3 nhưng APCER là 0,69% ở [3] và 5,46% ở [4].
3. **Số của MiniFASNet là tự công bố.** Nhóm không tìm thấy bài báo bình duyệt hay đánh giá độc lập nào cho đúng model này.
4. **Cẩn thận với dòng "AENet" trong [4].** Table 1 của [4] ghi AENet là 6,10 / 1,60 / 3,80, trùng với dòng **Baseline** (6,1 / 1,6 / 3,8) trong Table 3 của bài gốc [5], không phải AENet đầy đủ. Vì vậy nhóm không đưa dòng này vào bảng, và không nên dẫn câu "MobileNetV3 tốt hơn AENet" từ [4].

## B3. CDCN được đo trên tập khác

| Phép thử | Kết quả | Nguồn |
|---|---|---|
| OULU-NPU, giao thức 1 | APCER 0,4 / BPCER 1,7 / ACER 1,0 (%) | [6], Table 4 |
| Học trên CASIA-MFSD, thử trên Replay-Attack | HTER 15,5% | [6], Table 7 |
| Học trên Replay-Attack, thử trên CASIA-MFSD | HTER 32,6% | [6], Table 7 |

Không so các số này với mục B2 vì khác tập dữ liệu.

## B4. Model có thể kém đi khi đổi dữ liệu

Số của `MN3_large` trong [3]:

| Tập thử | APCER | BPCER | ACER |
|---|---|---|---|
| CelebA-Spoof | 0,69 | 6,92 | 3,80 |
| LCC_FASD | 17,26 | 15,40 | 16,33 |

Kết quả của CDCN ở mục B3 cũng cho thấy lỗi khi thử chéo tập dữ liệu cao hơn nhiều. Chưa có số tương tự cho MiniFASNet, nhưng nhóm phải giả định nó cũng có rủi ro này và **tự đo trên webcam** (mục A7).

## B5. Vì sao chọn MiniFASNet

### Lý do có bằng chứng
1. **Nhẹ.** Khoảng 0,47M tham số, ít hơn `MN3_large` khoảng 6 lần và AENet khoảng 24 lần. Số phép tính thấp hơn CDCN vài trăm lần.
2. **Dễ tích hợp.** Facenox có sẵn file ONNX, đúng với `onnxruntime` nhóm đang dùng, không cần cài PyTorch.
3. **Làm riêng cho chống giả mạo.** Model được huấn luyện với nhánh phụ dùng phổ Fourier để học khác biệt tần số giữa mặt thật và mặt giả [1]. Nhánh này bị bỏ khi chạy nên không tốn thêm thời gian [2].
4. **Mã nguồn mở thoáng.** [1] và [2] dùng Apache-2.0.
5. **Chỉ cần ảnh RGB**, không phải mua camera hồng ngoại hay đo độ sâu.

### Vì sao không chọn model khác

| Model | Lý do |
|---|---|
| MobileNetV3 [3] | **Đối thủ sát nhất**: giấy phép MIT, có hỗ trợ xuất ONNX. Bản `MN3_large` nặng hơn. Bản `MN3_small_075` cần ít phép tính hơn MiniFASNet, nhưng ACER do tác giả công bố là 6,09%. Nên đo cùng MiniFASNet nếu có thời gian |
| AENet [5] | Nặng hơn nhiều. Mã nguồn chỉ cho nghiên cứu và giáo dục phi thương mại |
| CDCN [6] | Khoảng 48 GFLOPs. Tác giả ghi dùng cho nghiên cứu, dùng thương mại phải liên hệ |

### Hạn chế phải nói rõ
- Tác giả khuyên dùng với mặt nhìn tương đối thẳng (±30°) và đủ sáng; thiếu sáng hoặc ngược sáng dễ sai [2]. Các góc đăng ký ±15° của hệ thống nằm trong giới hạn này.
- Không được huấn luyện với mặt nạ silicone 3D [2].
- Không bảo vệ được trước deepfake bơm qua camera ảo hoặc gửi thẳng vào API. Đây là nhận định của nhóm: model tìm dấu vết giấy và màn hình, mà cách tấn công này không tạo ra các dấu vết đó.
- Chỉ kiểm tra **từng khung hình riêng lẻ**, không dùng chuyển động (chớp mắt, quay đầu) như một lớp bảo vệ thêm. Ở chế độ xem trực tiếp, kẻ tấn công có thể thử lại nhiều lần cho tới khi một khung lọt qua, nên tỉ lệ lọt thực tế cao hơn APCER của một khung.
- **Giấy phép dữ liệu:** CelebA-Spoof chỉ cho nghiên cứu phi thương mại [5]. Facenox báo kết quả và hướng dẫn chuẩn bị dữ liệu theo định dạng của tập này. Đồ án học thuật phù hợp mục đích đó, nhưng cần xem lại nếu dùng thương mại.

### Câu nói với thầy
> "Nhóm chọn MiniFASNet vì nhẹ, có sẵn ONNX và chạy được với webcam thường. Sai số do tác giả công bố ở mức vài phần trăm trên CelebA-Spoof, nhưng các nguồn đo khác điều kiện nên nhóm không khẳng định nó chính xác nhất. Nhóm sẽ tự đo APCER và BPCER trên webcam."

## B6. Nguồn

### Bài báo
- **[4]** Y. Martínez-Díaz, H. Méndez-Vázquez, L. S. Luevano, M. Gonzalez-Mendoza. "Exploring the Effectiveness of Lightweight Architectures for Face Anti-Spoofing". *CVPR Workshops*, 2023, tr. 6392–6402. DOI: [10.1109/CVPRW59228.2023.00680](https://doi.org/10.1109/CVPRW59228.2023.00680). [PDF](https://openaccess.thecvf.com/content/CVPR2023W/FAS/papers/Martinez-Diaz_Exploring_the_Effectiveness_of_Lightweight_Architectures_for_Face_Anti-Spoofing_CVPRW_2023_paper.pdf)
- **[5]** Y. Zhang, Z. Yin, Y. Li, G. Yin, J. Yan, J. Shao, Z. Liu. "CelebA-Spoof: Large-Scale Face Anti-Spoofing Dataset with Rich Annotations". *ECCV*, 2020, tr. 70–85. DOI: [10.1007/978-3-030-58610-2_5](https://doi.org/10.1007/978-3-030-58610-2_5). [arXiv:2007.12342](https://arxiv.org/abs/2007.12342). Giấy phép: [repo chính thức](https://github.com/ZhangYuanhan-AI/CelebA-Spoof). *(Bài đề xuất AENet.)*
- **[6]** Z. Yu, C. Zhao, Z. Wang, Y. Qin, Z. Su, X. Li, F. Zhou, G. Zhao. "Searching Central Difference Convolutional Networks for Face Anti-Spoofing". *CVPR*, 2020, tr. 5294–5304. DOI: [10.1109/CVPR42600.2020.00534](https://doi.org/10.1109/CVPR42600.2020.00534). [arXiv:2003.04092](https://arxiv.org/abs/2003.04092). Giấy phép: [repo chính thức](https://github.com/ZitongYu/CDCN). *(Bài đề xuất CDCN.)*
- **[7]** Z. Yu, Y. Qin, H. Zhao, X. Li, G. Zhao. "Dual-Cross Central Difference Network for Face Anti-Spoofing". *IJCAI*, 2021, tr. 1281–1287. DOI: [10.24963/ijcai.2021/177](https://doi.org/10.24963/ijcai.2021/177). [arXiv:2105.01290](https://arxiv.org/abs/2105.01290). *(Chỉ dùng cho số tham số và FLOPs của CDCN.)*

### Mã nguồn (không phải bài báo, số liệu do tác giả tự công bố)
- **[1]** Minivision AI. *Silent-Face-Anti-Spoofing*. [GitHub, commit `b6d5f04`](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing/tree/b6d5f04ad78778917853b25c778acef6d5626d15). Apache-2.0.
- **[2]** Facenox. *face-antispoof-onnx*. [GitHub, commit `2f8dd93`](https://github.com/facenox/face-antispoof-onnx/tree/2f8dd93dd0fd9d120f08e83d9020719f67ffdb68). Apache-2.0. Đã đọc `README.md`, `demo.py`, `src/inference/preprocess.py`, `src/inference/inference.py`, `src/detection/face.py`, `docs/ARCHITECTURE.md`, `docs/LIMITATIONS.md`, `docs/DATA_PREPARATION.md` và `assets/results/metrics/current_best/metrics.json`.
- **[3]** K. Prokofev. *light-weight-face-anti-spoofing*. [GitHub, commit `82a2c26`](https://github.com/kprokofi/light-weight-face-anti-spoofing/tree/82a2c26bacff5462c6f9320c34ae0363ccbed497). MIT.

### Phạm vi kiểm chứng
- Các số trong bảng được đối chiếu với PDF hoặc file trong repo. Nhóm **chưa chạy lại** model nào để kiểm tra sai số.
- Thứ tự lớp (0 = thật, 1 = giả) lấy từ mã suy luận `src/inference/inference.py` của [2]; chưa đối chiếu với mã huấn luyện.
- Các tập OULU-NPU, CASIA-MFSD, Replay-Attack và LCC_FASD chỉ được dẫn lại qua [3] và [6]; chưa đọc bài gốc của chúng.
