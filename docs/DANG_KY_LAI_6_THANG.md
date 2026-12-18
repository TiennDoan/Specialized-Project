# Nhắc đăng ký lại khuôn mặt sau 6 tháng

Tài liệu này gồm 4 phần:
- **Phần A. Cơ chế:** hệ thống làm gì, khi nào, vì sao.
- **Phần B. Giải thích code:** thay đổi trong từng file.
- **Phần C. Cách kiểm thử:** test tự động và thử bằng tay.
- **Phần D. Quyết định thiết kế và hạn chế.**

---

# Phần A. Cơ chế

## A1. Mục đích

Khuôn mặt thay đổi theo thời gian (tóc, cân nặng, tuổi, kính...), nên vector đăng ký từ lâu dần khớp kém hơn và user dễ bị REJECT nhầm. Sau **6 tháng**, hệ thống nhắc user chụp lại 3 góc (−15°, 0°, +15°), rồi **ghi đè toàn bộ** 3 vector cũ bằng 3 vector mới.

## A2. Quy tắc chính

| Quy tắc | Giá trị |
|---|---|
| Ngưỡng tuổi mẫu | `TEMPLATE_MAX_AGE_DAYS = 180` ngày (`storage/config.py`). Quy ước: "6 tháng" = 180 ngày |
| Tuổi của bộ mẫu | Thời điểm tạo (`face_embeddings.created_at`) của vector **cũ nhất** trong 3 vector |
| Khi nào nhắc | **Chỉ khi xác thực ra `ACCEPT`** và bộ mẫu quá 180 ngày |
| Có chặn cửa không | **Không.** Kết quả vẫn là `ACCEPT`, chỉ bật thêm cờ `reenroll_required = true` |
| REJECT, FTA, SPOOF... | Không bao giờ có lời nhắc |
| Chế độ JSON (OpenCV `--storage json`) | Không lưu thời điểm tạo nên không bao giờ nhắc |

**Vì sao chỉ nhắc khi ACCEPT?** Chỉ khi chính chủ đã chứng minh danh tính (khớp mẫu cũ, qua chống giả mạo) thì mới được phép thay mẫu. Nếu nhắc cả khi REJECT, người lạ có thể lợi dụng để thay mặt mình vào tài khoản người khác.

## A3. Không cần sửa schema

Khi ghi đè, code **xóa** 3 vector cũ và **chèn** 3 vector mới, nên `created_at` của vector mới tự nhận giá trị `NOW()` (mặc định của cột). Vì thế tuổi mẫu tự "đặt lại về 0" sau mỗi lần cập nhật, và không cần thêm cột `last_reenroll_at` nào. Điều này quan trọng vì dự án **không có migration**: sửa bảng sẽ không áp dụng cho CSDL cũ trong `pgdata/`.

## A4. Luồng trên web

```
/verify  ──xác thực──► ACCEPT + mẫu > 180 ngày
                          │
                          ├─ vẫn mở cửa (verdict ACCEPT, ghi access_logs như thường)
                          ├─ khung kết quả màu vàng + thông báo nhắc
                          └─ nút "Cập nhật khuôn mặt" → /enroll?reenroll=<token>
                                                            │
/enroll (chế độ cập nhật, ẩn form thông tin)                │
   POST /api/reenroll/start {token} ◄───────────────────────┘
        │  token hợp lệ? còn hạn? user còn active?
        ▼
   phiên đăng ký mới (giữ 3 mẫu cũ để so sánh)
        │
   POST /api/enroll/frame  (lặp lại, mỗi lần 1 khung)
        │  phát hiện mặt → vị trí → chống giả mạo → chất lượng
        │  → **khớp mẫu cũ? (cosine ≥ τ)**  ← chống tráo người
        ▼
   đủ 3 góc → update_user_embeddings(reason="periodic_reenroll")
        │  một transaction: khóa user, kiểm tra active + consent,
        │  xóa 3 vector cũ, chèn 3 vector mới, ghi audit
        ▼
   lần xác thực sau: mẫu mới → hết lời nhắc
```

## A5. Mã cập nhật (`reenroll_token`)

- Chỉ được cấp **sau một lần xác thực ACCEPT** có lời nhắc, cho đúng `user_id` đó.
- **Dùng một lần:** bị xóa khỏi bộ nhớ ngay khi gọi `/api/reenroll/start`.
- **Hết hạn sau 300 giây.**
- Lưu trong bộ nhớ của server (giống phiên đăng ký), nên tắt server thì token mất. Đây là giả định "chạy một worker" sẵn có của dự án.

Nhờ token, trang đăng ký lại **không cần nhập lại** họ tên, vai trò, consent: hồ sơ đã có trong CSDL và được giữ nguyên.

## A6. Chống tráo người

Tình huống cần chặn: chủ tài khoản xác thực xong, bấm "Cập nhật khuôn mặt", rồi **người khác** đứng vào camera để thay mặt mình vào tài khoản đó.

Cách chặn: trong phiên cập nhật, **mỗi khung** phải khớp với **mẫu cũ** bằng đúng ngưỡng τ và cách tổng hợp (`max`/`centroid`) dùng để mở cửa. Khung không khớp bị bỏ, kèm thông báo "Khuôn mặt không khớp với người đã xác thực". Như vậy người nào không qua được xác thực thì cũng không thêm được khung nào.

## A7. Tài khoản bị khóa giữa chừng

Nếu admin thu hồi hoặc tạm khóa user **trong lúc** user đang chụp lại, bước lưu cuối cùng bị từ chối với HTTP 409 "Tài khoản không còn hoạt động, không thể cập nhật khuôn mặt." và **3 vector cũ được giữ nguyên**. Lý do: theo Nghị định 13/2023/NĐ-CP, không được tự thu thập dữ liệu sinh trắc mới cho tài khoản đã bị khóa.

## A8. Ứng dụng OpenCV (`webcam_inference.py`)

- Khi khớp mà mẫu đã cũ: hiện chữ vàng `MATCH: <id> (...) - re-enroll due: press E`.
- Bấm **E** rồi nhập mã user. Nếu mẫu đã quá 6 tháng, ứng dụng hỏi: "templates are older than 6 months. Re-capture 3 angles, keeping the profile? (y/n)".
  - Chọn **y**: chụp lại 3 góc **giữ nguyên hồ sơ**, mỗi khung phải khớp mẫu cũ, lưu bằng `update_user_embeddings(reason="periodic_reenroll")`, giống hệt web.
  - Chọn **n**: đi tiếp luồng đăng ký/ghi đè cũ (hỏi họ tên, vai trò, consent) dành cho người vận hành.

---

# Phần B. Giải thích code

## B1. `storage/config.py`: hằng số ngưỡng

```python
TEMPLATE_MAX_AGE_DAYS = 180
```
Đổi số này là đổi chu kỳ nhắc cho cả web lẫn OpenCV (cả hai đều đọc từ đây qua `FaceRepository`).

## B2. `storage/models.py`: thêm 2 trường

- `StoredEmbedding.created_at: datetime | None = None`: thời điểm tạo vector, đọc từ CSDL. Chế độ JSON để `None`.
- `VerificationResult.reenroll_required: bool = False`: cờ nhắc, chỉ có thể là `True` khi `verdict == "ACCEPT"`.

Cả hai có giá trị mặc định, nên các chỗ tạo đối tượng cũ không phải sửa.

## B3. `storage/pg_repo.py`: đọc `created_at`

`get_user_embeddings` chọn thêm cột `e.created_at` và gán vào `StoredEmbedding.created_at`. Vẫn **một lần truy vấn** như trước, nên không tăng độ trễ xác thực.

## B4. `storage/base_repo.py`: quyết định có nhắc hay không

Hàm mới:
```python
@staticmethod
def templates_due_for_reenroll(templates, now=None) -> bool:
    ages = [t.created_at for t in templates if t.created_at is not None]
    if not ages:
        return False                                   # JSON mode / không rõ tuổi
    now = now or datetime.now(timezone.utc)
    return now - min(ages) > timedelta(days=TEMPLATE_MAX_AGE_DAYS)
```
- Lấy vector **cũ nhất** (`min`) làm tuổi của cả bộ.
- `created_at` từ PostgreSQL là `timestamptz` (có múi giờ), nên so được trực tiếp với giờ UTC hiện tại.

Trong `verify_1to1`, sau khi tính điểm:
```python
reenroll_required = verdict == "ACCEPT" and self.templates_due_for_reenroll(templates)
```
Hàm nằm ở lớp cơ sở `FaceRepository`, nên OpenCV app dùng lại được mà không cần CSDL.

## B5. `storage/pg_repo.py`: `update_user_embeddings` (hàm ghi đè)

Hàm này **có từ trước** và đã có test chứng minh tính nguyên tử. Thay đổi:
1. Thêm tham số `reason: str | None = None`, ghi vào `detail_json` của audit (`UPDATE_EMBEDDINGS`). Đăng ký lại định kỳ ghi `"reason": "periodic_reenroll"` để phân biệt với admin cập nhật.
2. `SELECT consent_signed, status FROM users WHERE user_id = %s FOR UPDATE`: **khóa dòng user** trong transaction, nên hai phiên cập nhật cùng lúc cho một user sẽ chạy lần lượt, không chèn lẫn vector.
3. Nếu `reason == "periodic_reenroll"` mà `status != "active"` thì báo lỗi, **không xóa gì** (transaction rollback). Luồng admin (không có `reason`) giữ hành vi cũ.

Hàm **không đụng** tới họ tên, vai trò, khoa, consent: chỉ xóa và chèn vector, cập nhật `users.updated_at`.

## B6. `web_app.py`: API

**Hằng số và trạng thái mới:**
- `REENROLL_MISMATCH_REASON = "Khuôn mặt không khớp với người đã xác thực"`
- `REENROLL_TOKEN_TTL_S = 300.0`
- `state["reenroll_tokens"]`: từ điển `token → (user_id, thời điểm hết hạn)`. Token hết hạn được dọn trong `_cleanup_expired_sessions()`, hàm này chạy cả khi cấp token mới.
- `EnrollSession.reenroll_templates`: `None` với đăng ký thường; danh sách 3 mẫu cũ với phiên cập nhật.

**`POST /api/verify/frame`:** khi `res.reenroll_required` là `True`:
- tạo token `uuid4().hex`, lưu kèm hạn 300 s;
- nối thêm vào thông báo: ". Khuôn mặt đã đăng ký quá 6 tháng, nên cập nhật lại 3 góc.";
- phản hồi luôn có 2 trường mới: `reenroll_required` (bool) và `reenroll_token` (chuỗi hoặc `null`).

**`POST /api/reenroll/start`** (mới), body `{"token": "..."}`:
1. Lấy và **xóa** token khỏi bộ nhớ (dưới khóa `session_lock`, nên không thể dùng 2 lần kể cả khi gửi đồng thời).
2. Token không có hoặc hết hạn → **403** "Mã cập nhật khuôn mặt không hợp lệ hoặc đã hết hạn."
3. Đọc lại mẫu của user; nếu user không còn `OK` (bị khóa, bị xóa, rút consent) → **409**.
4. Tạo `EnrollSession` với `reenroll_templates = <3 mẫu cũ>`, trả `session_id`, `user_id`, `target_bins`, `tolerance_deg`.

**`POST /api/enroll/frame`** (dùng chung cho cả đăng ký thường và cập nhật). Thêm một bước sau cổng chất lượng:
```python
if gate_reason is None and sess.reenroll_templates is not None:
    score, _, _ = FaceRepository.score_probe(emb, sess.reenroll_templates, aggregation_mode=cfg.aggregation_mode)
    if score < cfg.threshold_tau:
        gate_reason = REENROLL_MISMATCH_REASON
```
Khi đủ 3 góc:
- phiên cập nhật gọi `update_user_embeddings(..., admin_id="web_reenroll", reason="periodic_reenroll")`; nếu user không còn active → **409**, giữ vector cũ;
- phiên thường vẫn gọi `enroll_user(...)` như trước.

## B7. `web/verify.js`: hiển thị lời nhắc

- `ACCEPT` kèm `reenroll_required` → khung kết quả màu **vàng** (lớp `WARN`) thay vì xanh.
- Có `reenroll_token` → thêm nút "Cập nhật khuôn mặt" trỏ tới `/enroll?reenroll=<token>`. Nút được tạo bằng `createElement` + `encodeURIComponent` + `textContent`, nên không có nguy cơ chèn mã (XSS).
- Đang ở chế độ quét liên tục (Live) thì **tự dừng**, để nút không bị vẽ lại mỗi khung (vẽ lại liên tục làm mất cú bấm).

## B8. `web/enroll.js`: chế độ cập nhật

- Đọc `?reenroll=` trên URL. Nếu có: ẩn các ô thông tin và ô consent, bỏ thuộc tính `required`, đổi nút thành "Bắt đầu cập nhật 3 góc".
- Khi bấm nút: gọi `/api/reenroll/start` với token thay cho `/api/enroll/start`. Phần còn lại (gửi khung, vẽ khung mặt, thẻ 3 góc, thông báo) dùng chung với đăng ký thường.

## B9. `webcam_inference.py`: ứng dụng OpenCV

- Biến mới `reenroll_templates` (giống `EnrollSession.reenroll_templates` của web).
- Nhánh xác thực: nếu `score >= threshold` và `templates_due_for_reenroll(cached_templates)` → chữ vàng "re-enroll due: press E".
- Phím E: nếu user đã có mẫu quá 6 tháng, đề nghị chụp lại giữ hồ sơ (xem A8).
- Nhánh chụp: thêm kiểm tra khớp mẫu cũ, lý do "face does not match the verified user".
- Lưu: `repo.update_user_embeddings(..., admin_id="webcam_reenroll", reason="periodic_reenroll")`.
- Phím X (hủy) và cuối phiên đều đặt lại `reenroll_templates = None`.

Theo `CLAUDE.md`, logic đăng ký tồn tại ở **hai nơi** (web và OpenCV), nên cả hai đều được sửa.

## B10. Test mới

| Test | Kiểm tra gì |
|---|---|
| `tests/test_storage_acid.py::test_pg_reenroll_reminder_after_max_age` | 179 ngày → không nhắc; 181 ngày → ACCEPT + nhắc; người lạ → REJECT, không nhắc; sau khi ghi đè → hết nhắc; audit có `reason = periodic_reenroll` |
| `tests/test_storage_acid.py::test_pg_periodic_reenroll_rejects_inactive_user` | User bị thu hồi → ghi đè định kỳ bị từ chối, vector cũ còn nguyên |
| `tests/test_web_api.py::test_periodic_reenroll_reminder_and_replace` | Luồng web đầy đủ: nhắc + token, token sai/dùng lại → 403, khung người khác bị bỏ, chụp 3 góc → vector được thay, hết nhắc, họ tên giữ nguyên |
| `tests/test_web_api.py::test_reenroll_commit_rejected_if_user_revoked_mid_session` | Bị thu hồi giữa phiên → bước lưu trả 409 |

Test "làm cũ" mẫu bằng cách `UPDATE face_embeddings SET created_at = NOW() - INTERVAL '181 days'`, nên không phải giả lập đồng hồ.

---

# Phần C. Cách kiểm thử

## C1. Test tự động

Cần Docker (PostgreSQL) đang chạy:
```powershell
docker compose up -d --wait
.\.venv\Scripts\pytest.exe -v
```
Tất cả phải PASS (28 test tại thời điểm viết).

## C2. Thử bằng tay trên web

Vì không thể đợi 6 tháng, ta "làm cũ" mẫu bằng SQL.

1. **Chạy lại server** sau khi lấy code mới: `.\.venv\Scripts\python.exe web_app.py`.
2. **Đăng ký** user thử `SV_TEST` ở `http://127.0.0.1:8000/enroll`.
3. **Làm cũ mẫu.** Phải chạy **sau** bước 2:
   ```powershell
   docker exec faceid_postgres psql -U faceid -d faceid_db -c "UPDATE face_embeddings SET created_at = NOW() - INTERVAL '181 days' WHERE user_id = 'SV_TEST';"
   ```
   Kết quả phải là **`UPDATE 3`**. Nếu ra `UPDATE 0`: sai `user_id` (phân biệt hoa thường) hoặc user chưa được đăng ký.
4. **Kiểm tra** ngày đã lùi (phải khoảng 181 ngày trước):
   ```powershell
   docker exec faceid_postgres psql -U faceid -d faceid_db -c "SELECT pose_bin, created_at FROM face_embeddings WHERE user_id = 'SV_TEST';"
   ```
5. **Xác thực** `SV_TEST` ở `/verify`: kết quả phải là **ACCEPT màu vàng**, có thông báo nhắc và nút "Cập nhật khuôn mặt".
6. **Bấm nút**, chụp lại 3 góc. Khi xong, chạy lại lệnh ở bước 4: `created_at` phải trở về giờ hiện tại.
7. **Xác thực lại**: ACCEPT màu xanh, không còn lời nhắc.
8. **Thử tráo người:** làm lại bước 3 và 5, bấm nút, rồi cho một người khác đứng trước camera. Khung hình phải hiện "Khuôn mặt không khớp với người đã xác thực" và không lấy được góc nào.
9. **Thử token dùng lại:** sau khi xong bước 6, tải lại trang `/enroll?reenroll=...` cũ và bấm bắt đầu. Phải báo "Mã cập nhật khuôn mặt không hợp lệ hoặc đã hết hạn."
10. **Xem nhật ký quản trị:**
    ```powershell
    docker exec faceid_postgres psql -U faceid -d faceid_db -c "SELECT admin_id, action, detail_json FROM admin_audit_logs WHERE target_user_id = 'SV_TEST' ORDER BY created_at;"
    ```
    Phải có dòng `web_reenroll | UPDATE_EMBEDDINGS | {... "reason": "periodic_reenroll"}`.
11. **Dọn dẹp:** bấm "Xóa cứng" `SV_TEST` trong danh sách người dùng ở `/enroll`.

## C3. Thử bằng tay trên ứng dụng OpenCV

1. Làm cũ mẫu như bước C2.3.
2. Chạy `.\.venv\Scripts\python.exe webcam_inference.py`, bấm **V**, nhập `SV_TEST`: phải thấy chữ vàng "re-enroll due: press E".
3. Bấm **E**, nhập `SV_TEST`, trả lời **y** ở câu hỏi "Re-capture 3 angles, keeping the profile?", rồi xoay mặt đủ 3 góc.
4. Terminal phải in "Re-enrolled 'SV_TEST' (3 templates, profile kept)." và họ tên trong `/enroll` không đổi.

---

# Phần D. Quyết định thiết kế và hạn chế

## D1. Các quyết định

| Quyết định | Lý do | Nếu sai thì sao |
|---|---|---|
| Chỉ nhắc, vẫn mở cửa | Yêu cầu của nhóm | User có thể bỏ qua lời nhắc mãi |
| 6 tháng = 180 ngày | Đơn giản, dễ kiểm thử | Lệch vài ngày so với "6 tháng lịch", không ảnh hưởng thực tế |
| Tuổi mẫu lấy từ `created_at` có sẵn | Không cần migration | Không có |
| Dùng lại `update_user_embeddings` | Đã có và đã có test nguyên tử | Không có |
| So với giờ máy chạy app (UTC), không dùng `NOW()` của PostgreSQL | Kiểm tra nằm ở lớp cơ sở, OpenCV dùng chung | Nhắc sai nếu đồng hồ app và CSDL lệch nhau nhiều ngày (hiện chạy chung một máy) |
| Dùng lại trang `/enroll` với `?reenroll=` | Không thêm trang mới | Không có |
| Chế độ Live: mỗi khung ACCEPT có nhắc tạo 1 token | Đơn giản; token sống 300 s và được dọn | Nhiều token ngắn hạn trong bộ nhớ (tối đa khoảng vài nghìn mục nhỏ) |

## D2. Hạn chế còn lại

- **Mặt thay đổi quá nhiều** đến mức bị REJECT: user không tự cập nhật được, phải nhờ admin ghi đè ở `/enroll` (ô "Ghi đè template mới").
- **Admin ghi đè đúng lúc** user đang chụp lại: lần lưu của user sẽ thay mẫu admin vừa tạo (hiếm gặp).
- Ở chế độ cập nhật, `enroll.js` vẫn hiện chữ "Đăng ký thành công"; bấm "Bắt đầu" lần nữa sẽ báo token hết hạn; bảng quản trị user vẫn hiện.
- Token vẫn nằm trên thanh địa chỉ sau khi dùng (vô hại vì chỉ dùng một lần).
- Mỗi khung chụp lại gọi `get_model_config` một lần.
- Trang `/enroll` **chưa có đăng nhập** (có từ trước, ngoài phạm vi tính năng này): ai mở được `/enroll` với ô "Ghi đè" đều thay được mẫu của người khác. Token đăng ký lại không phải điểm yếu nhất.
- Phần hiển thị trong ứng dụng OpenCV và hành vi trên trình duyệt **chưa có test tự động**; cần thử bằng tay theo C2 và C3.
