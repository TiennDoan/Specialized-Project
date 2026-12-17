# Giải thích toán học của pipeline Intranet FaceID (Task 1)

> Tài liệu này giải thích **từng bước tính toán** trong `webcam_inference.py`, kèm lý do chọn tham số, để bảo vệ thiết kế trước giảng viên.
> Pipeline: **SCRFD-500M** (phát hiện khuôn mặt + 5 điểm mốc) → **căn chỉnh affine** → **MobileFaceNet (w600k_mbf)** → vector 512 chiều chuẩn hóa L2 → **cosine 1:1** với template của `user_id` đã khai báo → so với ngưỡng **τ = 0.3372**.

Ký hiệu: $\mathbf{u}, \mathbf{v}$ là vector, $\|\cdot\|$ là chuẩn Euclid (L2), $\langle \mathbf{u},\mathbf{v}\rangle = \mathbf{u}^\top\mathbf{v}$ là tích vô hướng.

---

## 0. Tổng quan luồng dữ liệu

```
Khung hình 1280×720 (BGR, uint8)
  │ (1) Letterbox → 640×640, chuẩn hóa (x−127.5)/128
  ▼
SCRFD-500M ──► 9 tensor đầu ra (score, bbox, keypoint × 3 stride)
  │ (2) Giải mã anchor, lọc score ≥ 0.45, NMS IoU 0.4, chọn mặt lớn nhất
  ▼
bbox + 5 điểm mốc (2 mắt, mũi, 2 khóe miệng)
  │ (3) Ước lượng phép biến đổi đồng dạng (LMEDS) → warp 112×112
  ▼
Ảnh mặt đã căn chỉnh 112×112 RGB, chuẩn hóa (x−127.5)/127.5
  │ (4) MobileFaceNet
  ▼
f ∈ R^512  ──(5) chuẩn hóa L2──►  e = f/‖f‖
  │ (6) s = ⟨e, c_user⟩  (c_user là template centroid)
  ▼
s ≥ 0.3372 ? MATCH : REJECT        (7) lý thuyết quyết định, FAR/TAR
```

---

## 1. Tiền xử lý cho bộ phát hiện (letterbox + chuẩn hóa)

### 1.1 Letterbox (giữ tỉ lệ khung hình)

Mạng SCRFD nhận đầu vào cố định $640\times640$. Nếu kéo giãn thẳng ảnh $1280\times720$ thì khuôn mặt bị méo (bẹt theo chiều ngang), làm sai lệch điểm mốc. Vì vậy ta **co ảnh theo một hệ số duy nhất** rồi đệm số 0 phần còn thiếu.

Với ảnh cao $H$, rộng $W$, đặt $r = H/W$:

$$
\begin{cases}
r > 1 \;(\text{ảnh dọc}) : & h' = 640,\; w' = \lfloor 640/r \rfloor\\
r \le 1 \;(\text{ảnh ngang}) : & w' = 640,\; h' = \lfloor 640\cdot r \rfloor
\end{cases}
\qquad
\text{det\_scale} = \frac{h'}{H}
$$

**Ví dụ cụ thể với webcam:** $H=720, W=1280 \Rightarrow r = 0.5625$, nên $w'=640$, $h'=360$, $\text{det\_scale} = 360/720 = 0.5$. Ảnh được đặt ở góc trên-trái, 280 hàng phía dưới là 0 (đen).

Mọi tọa độ mà mạng trả về nằm trong hệ $640\times640$; để quay về ảnh gốc chỉ cần **chia cho det\_scale** (vì chỉ có phép co, không có dịch chuyển do ảnh đặt ở góc (0,0)):

$$
x_{\text{gốc}} = \frac{x_{640}}{\text{det\_scale}}
$$

### 1.2 Chuẩn hóa điểm ảnh

$$
\tilde{x} = \frac{x - 127.5}{128}, \qquad x\in[0,255] \;\Rightarrow\; \tilde{x}\in[-0.996,\, 0.996]
$$

- Trừ 127.5 để dữ liệu **có trung bình xấp xỉ 0**, chia 128 để biên độ xấp xỉ $[-1,1]$. Gradient descent hội tụ tốt hơn khi đầu vào có tâm 0 và phương sai cỡ 1; khi suy luận ta **bắt buộc phải lặp lại đúng phép chuẩn hóa lúc huấn luyện**, nếu không phân phối đầu vào lệch đi và độ chính xác giảm.
- Đảo kênh BGR→RGB (`[:, :, ::-1]`) vì OpenCV đọc ảnh theo BGR còn mô hình được huấn luyện với RGB.
- Đổi trục HWC→NCHW: tensor có dạng $(1, 3, 640, 640)$.

---

## 2. Mạng nơ-ron tích chập – nền tảng chung

### 2.1 Phép tích chập

Với ảnh đầu vào $X$ có $C_{in}$ kênh và bộ lọc $K$ kích thước $k\times k$:

$$
Y_{o}(i,j) = b_o + \sum_{c=1}^{C_{in}} \sum_{p=0}^{k-1}\sum_{q=0}^{k-1} K_{o,c}(p,q)\; X_c(i\cdot S + p,\; j\cdot S + q)
$$

$S$ là bước trượt (stride). Sau mỗi tích chập thường có **Batch Normalization** $\hat{y} = \gamma\frac{y-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta$ và hàm kích hoạt phi tuyến (ReLU $\max(0,y)$ hoặc PReLU $\max(0,y) + a\min(0,y)$).

### 2.2 Tích chập tách biệt theo chiều sâu (depthwise separable) – lý do mô hình nhẹ

Cả SCRFD-500M và MobileFaceNet đều dựa vào kỹ thuật này. Chi phí phép nhân trên bản đồ đặc trưng $H\times W$:

| Loại | Số phép nhân |
|---|---|
| Tích chập chuẩn | $k^2 \cdot C_{in}\cdot C_{out}\cdot H W$ |
| Depthwise ($k\times k$, mỗi kênh riêng) + Pointwise ($1\times1$) | $k^2 \cdot C_{in}\cdot HW \;+\; C_{in}\cdot C_{out}\cdot HW$ |

Tỉ lệ:

$$
\frac{\text{depthwise separable}}{\text{chuẩn}} = \frac{1}{C_{out}} + \frac{1}{k^2}
$$

Với $k=3, C_{out}=128$: tỉ lệ $\approx 0.119$, tức **ít hơn khoảng 8.4 lần** phép tính. Đây là lý do pipeline chạy được thời gian thực trên GPU laptop RTX 3050 và cả trên CPU (82.7 ms/ảnh trong benchmark LFW).

---

## 3. SCRFD-500M: phát hiện khuôn mặt

SCRFD (*Sample and Computation Redistribution for Efficient Face Detection*, Guo et al., 2021) là bộ phát hiện một giai đoạn. "500M" nghĩa là khoảng **500 MFLOPs** ở đầu vào VGA. Mạng dùng **FPN** (Feature Pyramid Network) để dự đoán trên 3 mức độ phân giải.

### 3.1 Lưới điểm neo (anchor) theo stride

Với stride $S\in\{8,16,32\}$, bản đồ đặc trưng có kích thước $\frac{640}{S}\times\frac{640}{S}$:

| Stride | Lưới | Số vị trí | × 2 anchor/vị trí | Phù hợp với |
|---|---|---|---|---|
| 8 | 80×80 | 6 400 | 12 800 | mặt nhỏ (xa camera) |
| 16 | 40×40 | 1 600 | 3 200 | mặt trung bình |
| 32 | 20×20 | 400 | 800 | mặt lớn (gần camera) |
| **Tổng** | | | **16 800** ứng viên | |

Tâm anchor tại ô $(i,j)$ (hàng $i$, cột $j$):

$$
\mathbf{a} = (c_x, c_y) = (j\cdot S,\; i\cdot S)
$$

Trong code: `np.mgrid[:h, :w][::-1] * stride`, rồi nhân đôi mỗi tâm (`np.stack([...]*2)`) vì mô hình có 2 anchor tại mỗi vị trí.

### 3.2 Đầu ra của mạng (9 tensor)

Với mỗi stride, mạng xuất:
1. **score** $p\in[0,1]$: xác suất anchor này chứa khuôn mặt (đã qua sigmoid $\sigma(z)=1/(1+e^{-z})$ bên trong mô hình).
2. **bbox** $(l, t, r, b)$: **khoảng cách** từ tâm anchor tới 4 cạnh hộp, đơn vị là "số stride".
3. **keypoints** $(\delta x_k, \delta y_k)_{k=1..5}$: độ lệch của 5 điểm mốc so với tâm, cũng theo đơn vị stride.

### 3.3 Giải mã (decode)

Nhân với stride để ra pixel, rồi cộng/trừ với tâm:

$$
\begin{aligned}
x_1 &= c_x - l\cdot S, & y_1 &= c_y - t\cdot S,\\
x_2 &= c_x + r\cdot S, & y_2 &= c_y + b\cdot S,\\
x^{kp}_k &= c_x + \delta x_k\cdot S, & y^{kp}_k &= c_y + \delta y_k\cdot S
\end{aligned}
$$

Sau đó chia cho `det_scale` để về ảnh gốc 1280×720 (mục 1.1).

Cách biểu diễn hộp bằng khoảng cách tới 4 cạnh (giống FCOS) luôn cho hộp hợp lệ ($x_2 > x_1$ khi $l,r>0$) và độc lập với kích thước anchor.

### 3.4 Ngưỡng điểm tin cậy

Chỉ giữ ứng viên có $p \ge 0.45$. Ngưỡng thấp quá thì nhiều phát hiện giả; cao quá thì bỏ sót mặt mờ/nghiêng. 0.45 là mặc định hợp lý của InsightFace cho mô hình này. Lưu ý **cổng chất lượng lúc đăng ký** chặt hơn: `det_score ≥ 0.6` (mục 6.3).

### 3.5 Non-Maximum Suppression (NMS)

Một khuôn mặt kích hoạt nhiều anchor lân cận → nhiều hộp chồng nhau. NMS giữ lại hộp tốt nhất.

**IoU (Intersection over Union)** giữa hai hộp $A, B$:

$$
\text{IoU}(A,B) = \frac{|A\cap B|}{|A\cup B|} = \frac{|A\cap B|}{|A| + |B| - |A\cap B|}
$$

với phần giao:

$$
|A\cap B| = \max(0,\, \min(x_2^A,x_2^B) - \max(x_1^A,x_1^B) + 1)\cdot \max(0,\, \min(y_2^A,y_2^B) - \max(y_1^A,y_1^B) + 1)
$$

(+1 là quy ước pixel rời rạc: hộp từ pixel 0 đến pixel 9 có rộng 10.)

**Thuật toán tham lam:**
1. Sắp xếp các hộp theo score giảm dần.
2. Lấy hộp $i$ có score cao nhất, đưa vào danh sách giữ.
3. Loại mọi hộp còn lại có $\text{IoU} > 0.4$ với hộp $i$.
4. Lặp lại tới khi hết hộp.

Độ phức tạp $O(n^2)$ trong trường hợp xấu nhất, nhưng sau khi lọc score chỉ còn vài chục ứng viên nên rất nhanh.

### 3.6 Chọn khuôn mặt lớn nhất

Hệ thống là **xác thực 1:1** nên chỉ một người đứng trước camera. Chọn hộp có diện tích lớn nhất $\arg\max_i (x_2-x_1)(y_2-y_1)$ – thường là người gần camera nhất, tức là người đang xác thực.

---

## 4. Căn chỉnh khuôn mặt (face alignment)

### 4.1 Tại sao phải căn chỉnh

Mô hình nhận dạng được huấn luyện trên ảnh mặt đã căn chỉnh sao cho **mắt, mũi, miệng luôn nằm ở vị trí cố định** trong khung $112\times112$. Nếu đưa vào ảnh mặt nghiêng/lệch, mạng phải "học thêm" sự bất biến xoay – làm giảm đáng kể độ chính xác. Căn chỉnh là phép **chuẩn hóa hình học**.

Vị trí chuẩn (template ArcFace, `ARCFACE_DST`) trong ảnh $112\times112$:

| Điểm | Mắt trái | Mắt phải | Mũi | Khóe miệng trái | Khóe miệng phải |
|---|---|---|---|---|---|
| $(x,y)$ | (38.29, 51.70) | (73.53, 51.50) | (56.03, 71.74) | (41.55, 92.36) | (70.73, 92.20) |

### 4.2 Phép biến đổi đồng dạng (similarity transform) – 4 bậc tự do

`cv2.estimateAffinePartial2D` ước lượng phép **đồng dạng**: co giãn đều $s$, xoay $\theta$, tịnh tiến $(t_x,t_y)$:

$$
\begin{bmatrix} x' \\ y' \end{bmatrix}
= s\begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}
\begin{bmatrix} x \\ y \end{bmatrix} + \begin{bmatrix} t_x \\ t_y \end{bmatrix}
= \underbrace{\begin{bmatrix} a & -b & t_x \\ b & a & t_y \end{bmatrix}}_{M\;(2\times3)}
\begin{bmatrix} x \\ y \\ 1 \end{bmatrix}
$$

với $a = s\cos\theta,\; b = s\sin\theta$. Chỉ có **4 ẩn** $(a, b, t_x, t_y)$.

**Tại sao không dùng affine đầy đủ (6 bậc tự do)?** Affine đầy đủ cho phép **trượt (shear)** và co giãn khác nhau theo 2 trục → có thể bóp méo hình dạng khuôn mặt (ví dụ kéo dài mặt ra) – chính là thông tin nhận dạng. Phép đồng dạng **bảo toàn tỉ lệ và góc** nên giữ nguyên hình dạng thật của khuôn mặt.

### 4.3 Bình phương tối thiểu

Mỗi cặp điểm $(x_k, y_k)\to(x'_k, y'_k)$ cho 2 phương trình tuyến tính:

$$
\begin{bmatrix} x_k & -y_k & 1 & 0 \\ y_k & x_k & 0 & 1 \end{bmatrix}
\begin{bmatrix} a \\ b \\ t_x \\ t_y \end{bmatrix} = \begin{bmatrix} x'_k \\ y'_k \end{bmatrix}
$$

5 điểm → 10 phương trình, 4 ẩn → hệ **quá xác định** $A\boldsymbol{\beta} = \mathbf{y}$. Nghiệm bình phương tối thiểu:

$$
\boldsymbol{\beta}^* = \arg\min_{\boldsymbol\beta} \sum_{k=1}^{5} \left\| \mathbf{p}'_k - M\,\tilde{\mathbf{p}}_k \right\|^2 = (A^\top A)^{-1}A^\top\mathbf{y}
$$

### 4.4 LMEDS – ước lượng vững (robust)

Nếu một điểm mốc bị phát hiện sai (ví dụ khóe miệng bị tay che), bình phương tối thiểu bị kéo lệch vì sai số bình phương phạt điểm ngoại lai rất nặng. **LMEDS (Least Median of Squares)** thay tổng bằng **trung vị**:

$$
\boldsymbol\beta^* = \arg\min_{\boldsymbol\beta}\; \operatorname{median}_k\, \left\| \mathbf{p}'_k - M\,\tilde{\mathbf{p}}_k \right\|^2
$$

Cách làm: lấy ngẫu nhiên nhiều tập con tối thiểu (2 điểm đủ xác định 4 ẩn), tính $M$ cho mỗi tập, chọn $M$ có trung vị sai số nhỏ nhất, rồi tinh chỉnh trên các điểm "lành". Ưu điểm so với RANSAC: **không cần chọn ngưỡng sai số**; điểm gãy (breakdown point) lý thuyết là 50%, tức chịu được tới gần một nửa số điểm bị sai.

### 4.5 Warp ảnh và nội suy song tuyến tính

`cv2.warpAffine` dùng **ánh xạ ngược**: với mỗi pixel đích $(u,v)$ trong ảnh $112\times112$, tính vị trí nguồn $(x,y) = M^{-1}(u,v)$ (thường là số thực), rồi nội suy song tuyến tính từ 4 pixel lân cận. Với $x = x_0 + \alpha$, $y = y_0+\beta$, $\alpha,\beta\in[0,1)$:

$$
I(x,y) = (1-\alpha)(1-\beta)I_{00} + \alpha(1-\beta)I_{10} + (1-\alpha)\beta I_{01} + \alpha\beta I_{11}
$$

Ánh xạ ngược đảm bảo mọi pixel đích đều có giá trị (không bị lỗ). Pixel nằm ngoài ảnh gốc được tô 0 (`borderValue=0`).

---

## 5. MobileFaceNet: trích xuất đặc trưng (embedding)

### 5.1 Chuẩn hóa đầu vào

$$
\tilde{x} = \frac{x - 127.5}{127.5} \in [-1, 1]
$$

Lưu ý khác với SCRFD (chia 128) – mỗi mô hình phải dùng **đúng quy ước lúc huấn luyện** của nó. (AdaFace dùng quy ước khác; khi đổi mô hình mà quên đổi chuẩn hóa sẽ làm giảm độ chính xác mà không báo lỗi.)

### 5.2 Kiến trúc

MobileFaceNet (Chen et al., 2018) gồm:
- **Khối bottleneck đảo ngược (inverted residual)** của MobileNetV2: mở rộng kênh bằng $1\times1$ → depthwise $3\times3$ → thu hẹp bằng $1\times1$, cộng skip-connection $\mathbf{y} = \mathbf{x} + \mathcal{F}(\mathbf{x})$ khi cùng kích thước.
- **GDConv (Global Depthwise Convolution)** thay cho Global Average Pooling ở cuối. GAP coi mọi vị trí không gian như nhau: $\frac{1}{HW}\sum_{i,j} X(i,j)$. Nhưng với mặt đã căn chỉnh, vùng trung tâm (mắt, mũi) quan trọng hơn vùng biên. GDConv **học trọng số riêng cho từng vị trí**: $y_c = \sum_{i,j} K_c(i,j)\,X_c(i,j)$ – đây là cải tiến chính của MobileFaceNet so với MobileNet thông thường.
- Lớp tuyến tính cuối cho ra $\mathbf{f}\in\mathbb{R}^{512}$.

"w600k" nghĩa là trọng số được InsightFace huấn luyện trên **WebFace600K** (khoảng 600 nghìn danh tính, tập con của WebFace42M).

### 5.3 Hàm mất mát ArcFace – vì sao cosine lại có ý nghĩa

Đây là phần **quan trọng nhất để tranh luận**. Mô hình nhận dạng được huấn luyện như bài toán phân loại với $N$ lớp (mỗi lớp là một người), nhưng với **hàm mất mát góc có biên (additive angular margin, ArcFace – Deng et al., 2019)**. Họ mô hình InsightFace (gồm w600k_mbf) dùng loại loss này hoặc biến thể gần với nó.

Chuẩn hóa cả đặc trưng $\mathbf{x}$ và trọng số lớp $\mathbf{W}_j$ về độ dài 1, khi đó logit chính là cosine góc giữa chúng: $\mathbf{W}_j^\top\mathbf{x} = \cos\theta_j$. Loss cho mẫu thuộc lớp $y$:

$$
\mathcal{L} = -\log \frac{e^{s\cos(\theta_y + m)}}{e^{s\cos(\theta_y+m)} + \sum_{j\ne y} e^{s\cos\theta_j}}
$$

với $s$ (thường 64) là hệ số tỉ lệ, $m$ (thường 0.5 rad ≈ 28.6°) là **biên góc**.

**Ý nghĩa hình học:** Mọi embedding nằm trên **mặt cầu đơn vị 511 chiều**. Biên $m$ buộc mỗi ảnh của người $y$ phải gần tâm lớp $\mathbf{W}_y$ hơn $m$ radian so với mức cần thiết để phân loại đúng. Kết quả:
- **Nội lớp gọn (intra-class compact):** các ảnh cùng một người tụ thành cụm hẹp về góc.
- **Liên lớp tách biệt (inter-class separable):** cụm của người khác nhau cách nhau xa về góc.

Vì mô hình được tối ưu **trực tiếp trên góc**, khi suy luận **đo cosine là đúng thước đo** mà mô hình được huấn luyện. Sau huấn luyện ta **bỏ lớp phân loại** $\mathbf{W}$ và chỉ dùng backbone làm hàm ánh xạ $\phi: \text{ảnh}\to\mathbb{S}^{511}$. Nhờ vậy hệ thống là **tập mở (open-set)**: người mới chỉ cần đăng ký embedding, **không cần huấn luyện lại**.

---

## 6. Chuẩn hóa L2, cosine similarity và template

### 6.1 Chuẩn hóa L2

$$
\mathbf{e} = \frac{\mathbf{f}}{\|\mathbf{f}\|_2},\qquad \|\mathbf{f}\|_2 = \sqrt{\textstyle\sum_{i=1}^{512} f_i^2}
$$

Độ dài $\|\mathbf{f}\|$ phản ánh phần nào chất lượng ảnh (ý tưởng của AdaFace/MagFace) nhưng **không mang thông tin danh tính**; danh tính nằm ở **hướng** của vector. Hàm `storage_gate` kiểm tra bất biến: shape $(512,)$, mọi phần tử hữu hạn, $\big|\|\mathbf{e}\| - 1\big| < 10^{-5}$.

### 6.2 Cosine similarity = tích vô hướng

$$
\cos(\mathbf{u},\mathbf{v}) = \frac{\langle\mathbf{u},\mathbf{v}\rangle}{\|\mathbf{u}\|\,\|\mathbf{v}\|} \overset{\|\mathbf{u}\|=\|\mathbf{v}\|=1}{=} \sum_{i=1}^{512} u_i v_i
$$

Giá trị trong $[-1, 1]$. Code chỉ cần `np.dot(emb, template)`: 512 phép nhân + 512 phép cộng – gần như tức thì.

**Liên hệ với khoảng cách Euclid** (với vector đơn vị):

$$
\|\mathbf{u}-\mathbf{v}\|^2 = \|\mathbf{u}\|^2 + \|\mathbf{v}\|^2 - 2\langle\mathbf{u},\mathbf{v}\rangle = 2 - 2\cos(\mathbf{u},\mathbf{v})
$$

→ Cosine và Euclid **tương đương hoàn toàn** về thứ tự xếp hạng; chọn cái nào cũng cho cùng quyết định nếu đổi ngưỡng tương ứng. Ngưỡng $\tau=0.3372$ tương đương:
- Khoảng cách Euclid $d = \sqrt{2-2(0.3372)} = \sqrt{1.3256} \approx 1.151$
- Góc $\theta = \arccos(0.3372) \approx 70.3^\circ$

(Tính chất này cũng là lý do cơ sở dữ liệu vector ở Task 3 có thể dùng chỉ mục inner-product hay L2 đều được.)

### 6.3 Đăng ký: template centroid từ 5 khung hình

**Cổng chất lượng** (`enrollment_gate`) trước khi nhận một khung: đúng 1 khuôn mặt, `det_score ≥ 0.6`, cạnh ngắn của bbox ≥ 80 px, và cách khung trước ≥ 0.3 s (tránh 5 khung gần như giống hệt nhau, để thu được biến thiên nhỏ về tư thế).

**Template:**

$$
\mathbf{c} = \frac{\sum_{i=1}^{5}\mathbf{e}_i}{\left\|\sum_{i=1}^{5}\mathbf{e}_i\right\|}
$$

**Mệnh đề:** $\mathbf{c}$ là vector đơn vị **cực đại hóa tổng cosine** với các mẫu:

$$
\mathbf{c} = \arg\max_{\|\mathbf{w}\|=1} \sum_{i=1}^{5}\langle\mathbf{w},\mathbf{e}_i\rangle
$$

*Chứng minh:* $\sum_i\langle\mathbf{w},\mathbf{e}_i\rangle = \langle\mathbf{w},\sum_i\mathbf{e}_i\rangle \le \|\mathbf{w}\|\,\|\sum_i\mathbf{e}_i\| = \|\sum_i\mathbf{e}_i\|$ (bất đẳng thức Cauchy–Schwarz), dấu bằng xảy ra khi $\mathbf{w}$ cùng hướng với $\sum_i\mathbf{e}_i$. ∎

Tức là centroid là **"hướng trung bình"** (mean direction trên mặt cầu) – ước lượng tự nhiên nhất cho danh tính.

**Giảm nhiễu:** mô hình hóa $\mathbf{e}_i = \boldsymbol\mu + \mathbf{n}_i$ với nhiễu độc lập phương sai $\sigma^2$ (do ánh sáng, tư thế, nhòe). Trung bình $N$ mẫu có phương sai nhiễu $\sigma^2/N$ → với $N=5$, độ lệch chuẩn nhiễu giảm $\sqrt5\approx2.24$ lần.

**Một hệ quả tinh tế (nên biết khi bị hỏi):** đặt $\bar{\mathbf{e}} = \frac1N\sum\mathbf{e}_i$ và $R = \|\bar{\mathbf{e}}\|\le1$. Khi đó với ảnh thử $\mathbf{p}$:

$$
\langle\mathbf{p},\mathbf{c}\rangle = \frac{1}{R}\cdot\frac1N\sum_{i=1}^{N}\langle\mathbf{p},\mathbf{e}_i\rangle \;\ge\; \frac1N\sum_{i}\langle\mathbf{p},\mathbf{e}_i\rangle \quad(\text{nếu tổng} \ge 0)
$$

Nghĩa là điểm so với centroid **được khuếch đại theo hệ số $1/R$** so với điểm trung bình theo từng ảnh. Ngưỡng 0.3372 được hiệu chỉnh trên LFW với cặp **ảnh–ảnh**, không phải **ảnh–centroid**, nên phân phối điểm trên webcam có thể dịch lên một chút (cả genuine lẫn impostor). Đây chính là lý do Task 1 phải **kiểm chứng lại ngưỡng** bằng `local_webcam_eval.csv` và `analyze_eval.py`. Khi đăng ký, chương trình in `sample-to-centroid cosine min/mean` – cho biết độ gọn của cụm 5 mẫu.

**Phương án thay thế (Task 2/3):** multi-vector, điểm là $\max_i\langle\mathbf{p},\mathbf{e}_i\rangle$. Cách này chịu được biến thiên tư thế tốt hơn, nhưng tăng FAR vì kẻ giả mạo có $N$ cơ hội khớp thay vì 1.

### 6.4 Tại sao ngưỡng 0.3372 "trông thấp" mà vẫn an toàn

Hay bị hỏi: "Cosine chỉ 0.34 mà đã coi là cùng người?" Trong không gian **512 chiều**, hai vector đơn vị ngẫu nhiên gần như **vuông góc**: cosine của chúng xấp xỉ phân phối chuẩn $\mathcal{N}(0, 1/d)$ với $d=512$, độ lệch chuẩn

$$
\sigma = \frac{1}{\sqrt{512}} \approx 0.044
$$

Ngưỡng 0.3372 cách 0 khoảng $0.3372/0.044 \approx 7.6\sigma$. Thực tế embedding khuôn mặt không phân bố ngẫu nhiên đều (khuôn mặt người khác nhau vẫn có điểm chung), nên điểm impostor thực tế cao hơn 0 một chút, nhưng trực giác vẫn đúng: **trong chiều cao, cosine 0.34 là rất xa so với "không liên quan"**. Bằng chứng thực nghiệm: trên LFW, tại ngưỡng này **không có cặp impostor nào trong 3 000 cặp bị chấp nhận**.

---

## 7. Lý thuyết quyết định và các chỉ số đánh giá

### 7.1 Bài toán kiểm định giả thuyết

Với user khai báo `user_id`, điểm $s = \langle\mathbf{p},\mathbf{c}_{\text{user}}\rangle$:
- $H_0$ (impostor): người đứng trước camera **không phải** `user_id`.
- $H_1$ (genuine): **đúng** là `user_id`.

Quy tắc quyết định: chấp nhận $H_1$ (MATCH) khi $s\ge\tau$.

| | Thực tế: genuine | Thực tế: impostor |
|---|---|---|
| **MATCH** | Đúng (True Accept) | **Chấp nhận nhầm** – lỗi loại I |
| **REJECT** | **Từ chối nhầm** – lỗi loại II | Đúng (True Reject) |

$$
\text{FAR}(\tau) = P(s\ge\tau \mid H_0),\qquad
\text{FRR}(\tau) = P(s<\tau\mid H_1),\qquad
\text{TAR}(\tau) = 1 - \text{FRR}(\tau)
$$

(FAR còn gọi là FPR/FMR; TAR còn gọi là TPR.)

Tăng $\tau$ → FAR giảm, FRR tăng: **đánh đổi không tránh khỏi**. Đường cong ROC vẽ TAR theo FAR khi $\tau$ chạy.

### 7.2 Hai ngưỡng khác nhau trên LFW – đừng nhầm

Từ `benchmark_result/lfw_benchmark_summary.csv` cho pipeline `scrfd_500m + mobilefacenet`:

| Chỉ số | Giá trị | Ý nghĩa |
|---|---|---|
| EER | 0.40% | Điểm mà FAR = FRR |
| Ngưỡng tại EER ("Best Threshold") | 0.2021 | Cân bằng hai loại lỗi |
| **Ngưỡng mục tiêu FAR ≤ 0.01%** | **0.3372** | **Ngưỡng đang dùng** |
| TAR tại ngưỡng đó | 98.13% | |
| Độ trễ (CPU, benchmark) | 82.7 ms | |

**Vì sao dùng 0.3372 thay vì 0.2021?** Hệ thống kiểm soát ra vào: **chấp nhận nhầm** (người lạ vào được) nghiêm trọng hơn nhiều so với **từ chối nhầm** (người dùng thử lại lần nữa). Vì vậy ta chọn điểm vận hành ưu tiên FAR thấp và chấp nhận đánh đổi mất khoảng 1.87% TAR.

Cách tính ngưỡng theo FAR mục tiêu: sắp xếp điểm của các cặp impostor, chọn $\tau$ nhỏ nhất sao cho tỉ lệ impostor có $s\ge\tau$ không vượt quá mục tiêu.

### 7.3 Giới hạn thống kê – điểm phải trung thực khi tranh luận

LFW có **3 000 cặp impostor**. Bước FAR nhỏ nhất khác 0 là $1/3000 = 0.033\%$. Vậy "FAR ≤ 0.01%" trên LFW thực chất có nghĩa là **0 lần chấp nhận nhầm trên 3 000 cặp**.

Với 0 lỗi trên $n$ phép thử, cận trên khoảng tin cậy 95% của FAR thật (Clopper–Pearson một phía, xấp xỉ "quy tắc số 3"):

$$
\text{FAR}_{95\%} = 1 - 0.05^{1/n} \approx \frac{3}{n} = \frac{3}{3000} = 0.1\%
$$

→ Phát biểu **chính xác về mặt thống kê**: *"Trên LFW, không có lần chấp nhận nhầm nào trong 3 000 cặp; với độ tin cậy 95%, FAR thật < 0.1%."* Không nên khẳng định FAR thật đã được chứng minh ≤ 0.01% – muốn vậy cần khoảng $3/0.0001 = 30\,000$ cặp impostor không có lỗi.

Khoảng tin cậy cho TAR (xấp xỉ chuẩn, $n = 3000$ cặp genuine):

$$
\hat p \pm 1.96\sqrt{\frac{\hat p(1-\hat p)}{n}} = 98.13\% \pm 1.96\sqrt{\frac{0.9813\times0.0187}{3000}} \approx 98.13\% \pm 0.49\%
$$

**Với đánh giá webcam (Task 1):** chỉ có khoảng 15 genuine + 5 impostor. 0 lỗi trên 5 impostor chỉ cho cận trên FAR $\approx 3/5 = 60\%$ → **không chứng minh được gì về FAR**. Mục đích của 20 phép thử là **kiểm tra sơ bộ (sanity check)**: phân phối điểm genuine có nằm trên ngưỡng và impostor dưới ngưỡng ở các điều kiện ánh sáng/khoảng cách 40/80/120 cm hay không, chứ không phải đo FAR chính xác. Nói rõ điều này trước sẽ tránh bị bắt bẻ.

### 7.4 Vì sao 1:1 an toàn hơn 1:N

Với 1:N (so với cả $N$ người trong DB, nhận ai có điểm cao nhất vượt ngưỡng), xác suất ít nhất một lần chấp nhận nhầm:

$$
\text{FAR}_{1:N} = 1 - (1-\text{FAR}_{1:1})^N \approx N\cdot\text{FAR}_{1:1}\quad(\text{khi FAR nhỏ})
$$

Với $N=1000$ người và FAR$_{1:1}$ = 0.1% → FAR$_{1:N}\approx 63\%$. Chế độ 1:1 (FR-02) giữ FAR ở đúng mức của một phép so sánh duy nhất. Vì vậy Task 1 **không bao giờ** dự phòng sang 1:N.

---

## 8. Đo hiệu năng trên HUD

- **Độ trễ** đo bằng `time.perf_counter()`: $t_{\text{det}}$ (letterbox + SCRFD + decode + NMS) và $t_{\text{emb}}$ (align + MobileFaceNet + L2).
- **FPS làm mượt bằng trung bình động hàm mũ (EMA):**

$$
\text{FPS}_t = 0.9\cdot\text{FPS}_{t-1} + 0.1\cdot\frac{1000}{\text{loop\_ms}_t}
$$

  Trọng số của khung cách đây $k$ bước là $0.1\times0.9^k$; "bộ nhớ hiệu dụng" khoảng $1/(1-0.9) = 10$ khung. Giúp số FPS không nhảy loạn mỗi khung.
- **Warm-up** 3 lần với tensor 0: lần chạy đầu tiên trên CUDA phải cấp phát bộ nhớ và (với `cudnn_conv_algo_search = EXHAUSTIVE`) **thử mọi thuật toán tích chập của cuDNN để chọn cái nhanh nhất**. Nếu không warm-up, những khung đầu sẽ có độ trễ rất cao, làm sai số liệu đo.
- **Bộ nhớ template:** $512\times4$ byte (float32) = **2 KB/người**; 10 000 người chỉ khoảng 20 MB.

---

## 9. Câu hỏi giảng viên có thể đặt và cách trả lời ngắn

| Câu hỏi | Trả lời |
|---|---|
| Tại sao dùng cosine mà không dùng Euclid? | Mô hình được huấn luyện bằng ArcFace trên góc; với vector đơn vị, $\|\mathbf u-\mathbf v\|^2 = 2-2\cos$ nên hai thước đo tương đương về thứ tự. Cosine = dot product, rẻ nhất. |
| Tại sao 0.3372? | Ngưỡng nhỏ nhất trên LFW cho 0 chấp nhận nhầm/3 000 cặp impostor (mục tiêu FAR ≤ 0.01%), TAR 98.13%. Ưu tiên FAR vì là hệ thống kiểm soát ra vào. Đang kiểm chứng lại trên webcam. |
| 0.34 có quá thấp không? | Trong 512 chiều, cosine giữa vector ngẫu nhiên có σ ≈ 0.044; 0.34 ≈ 7.6σ. (Mục 6.4) |
| FAR 0.01% có đáng tin không? | Thành thật: 0/3 000 ⇒ cận trên 95% ≈ 0.1%. Cần dữ liệu lớn hơn để khẳng định 0.01%. (Mục 7.3) |
| Tại sao không chọn AdaFace-IR50 (TAR 99.47%)? | Trễ 294 ms so với 82.7 ms (chậm hơn khoảng 3.6 lần), 3.4 FPS so với 12.1 FPS trên CPU; nặng hơn nhiều. Chấp nhận mất 1.34 điểm TAR để có thời gian thực và chạy được trên máy yếu. |
| Tại sao không dùng YuNet (nhanh hơn)? | YuNet + MBF: EER 3.9%, TAR 93.87% – kém hơn hẳn; điểm mốc kém chính xác làm căn chỉnh tệ hơn. |
| Tại sao căn chỉnh đồng dạng, không affine đầy đủ? | Affine có shear, có thể làm méo hình dạng mặt – chính là thông tin nhận dạng. (Mục 4.2) |
| Tại sao LMEDS? | Vững với điểm mốc sai (bị che), không cần chọn ngưỡng như RANSAC. (Mục 4.4) |
| Centroid có tốt hơn 1 ảnh? | Centroid là hướng cực đại hóa tổng cosine, giảm nhiễu √N lần; nhưng làm điểm tăng theo hệ số 1/R → phải kiểm chứng ngưỡng. Multi-vector sẽ so sánh ở Task 2/3. |
| Thêm người mới có phải huấn luyện lại? | Không. Metric learning cho tập mở: chỉ cần tính và lưu embedding. |
| Có lưu ảnh mặt không? | Không, chỉ lưu embedding (Nghị định 13/2023/NĐ-CP: dữ liệu sinh trắc là dữ liệu cá nhân nhạy cảm). |
| Có chống giả mạo (ảnh in, màn hình) không? | Chưa – đây là giới hạn của Task 1; cần thêm liveness/anti-spoofing ở giai đoạn sau. |

---

## 10. Có nên fine-tune mô hình không?

**Kết luận: không nên fine-tune ở giai đoạn này.** Lý do:

1. **Không cần về mặt bài toán.** Mô hình được huấn luyện để tạo không gian embedding **tổng quát** cho ~600 nghìn danh tính. Người dùng mới chỉ cần đăng ký embedding (tập mở). Fine-tune không phải là cách "thêm người".
2. **Dữ liệu quá ít → hại nhiều hơn lợi.** Với vài chục người trong nhóm/lớp, fine-tune gần như chắc chắn **quá khớp (overfitting)** và gây **quên thảm họa (catastrophic forgetting)**: mô hình tách tốt vài chục người đó nhưng không gian embedding cho người khác bị co méo, FAR với người lạ có thể **tăng**. Huấn luyện metric learning ổn định thường cần hàng nghìn danh tính trở lên.
3. **Làm mất giá trị toàn bộ benchmark.** Mọi số liệu (TAR 98.13%, EER 0.40%, ngưỡng 0.3372) gắn với trọng số hiện tại. Fine-tune ⇒ phải đổi `MODEL_VERSION`, đăng ký lại mọi template (Task 3 đã thiết kế quy tắc này), chạy lại LFW, tìm lại ngưỡng.
4. **Vấn đề pháp lý/riêng tư.** Huấn luyện cần **lưu ảnh khuôn mặt thô** – trái với nguyên tắc "chỉ lưu embedding" và đòi hỏi đồng ý rõ ràng theo Nghị định 13/2023.
5. **Vướng kỹ thuật.** Ta chỉ có file ONNX để suy luận; fine-tune cần trọng số PyTorch gốc, mã huấn luyện ArcFace và GPU mạnh hơn RTX 3050 4 GB.

**Nên làm gì thay vì fine-tune (theo thứ tự ưu tiên):**
1. **Hiệu chỉnh ngưỡng** trên dữ liệu webcam thật (đang làm ở Task 1). Nếu điểm genuine ở điều kiện tối/xa rơi gần ngưỡng, điều chỉnh $\tau$ là đủ – đây là "thích nghi miền" rẻ nhất và đúng nhất.
2. **Cải thiện chất lượng đầu vào:** cổng chất lượng chặt hơn (yaw, độ nét, kích thước mặt – metadata của Task 2), ánh sáng ổn định khi đăng ký.
3. **Cải thiện template:** thử multi-vector so với centroid, đăng ký ở nhiều điều kiện ánh sáng (Task 2/3).
4. **Đổi backbone nếu thật sự cần:** nếu webcam cho thấy MBF không đủ, chuyển sang AdaFace-IR18 (TAR 98.33%, 160 ms) – đã có số liệu benchmark sẵn.

**Khi nào fine-tune mới hợp lý?** Chỉ khi có **bằng chứng định lượng** về khoảng cách miền (ví dụ phân phối genuine và impostor trên camera thật chồng lấn nhau mà đổi ngưỡng không cứu được), có **hàng nghìn danh tính** với đồng ý hợp lệ, và có **tập kiểm tra tách biệt** để chứng minh không làm hỏng khả năng tổng quát. Ngay cả khi đó, phương án an toàn hơn là giữ nguyên backbone và chỉ học một **phép chiếu tuyến tính nhỏ** hoặc **hiệu chỉnh điểm** (ví dụ hồi quy logistic trên cosine) – ít tham số, khó quá khớp.

---

## Tài liệu tham khảo

- J. Guo et al., *Sample and Computation Redistribution for Efficient Face Detection* (SCRFD), 2021.
- S. Chen et al., *MobileFaceNets: Efficient CNNs for Accurate Real-Time Face Verification on Mobile Devices*, 2018.
- J. Deng et al., *ArcFace: Additive Angular Margin Loss for Deep Face Recognition*, CVPR 2019.
- M. Kim et al., *AdaFace: Quality Adaptive Margin for Face Recognition*, CVPR 2022.
- Z. Zhu et al., *WebFace260M: A Benchmark Unveiling the Power of Million-Scale Deep Face Recognition*, CVPR 2021.
- P. J. Rousseeuw, *Least Median of Squares Regression*, JASA 1984.
- G. B. Huang et al., *Labeled Faces in the Wild*, 2007.
- Số liệu benchmark: `benchmark_result/lfw_benchmark_summary.csv`.
