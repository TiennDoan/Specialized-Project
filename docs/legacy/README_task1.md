# Intranet FaceID — Task 1: Real-Time Webcam Prototype

A real-time **1:1 face verification** prototype (FR-02) that runs on a laptop webcam with an NVIDIA GPU. The user enters a claimed `user_id`, the system compares the live face only against that user's stored template, and it shows **MATCH** or **REJECT**.

## Pipeline

| Stage | Model | File | Size |
| --- | --- | --- | --- |
| Face detection + 5 landmarks | SCRFD-500M | `models/det_500m.onnx` | 2.5 MB |
| Alignment | 5-point similarity transform → 112×112 (ArcFace template) | — | — |
| Embedding | MobileFaceNet (InsightFace w600k_mbf) | `models/w600k_mbf.onnx` | 13.6 MB |
| Matching | Cosine similarity vs. the claimed user's 5-frame centroid | — | — |

**Decision rule:** cosine ≥ **0.3372** → MATCH. This is the LFW threshold for FAR ≤ 0.01%.

**Why this pipeline:** these are the LFW results (6,000 pairs, Colab CPU):

| Pipeline | Latency | EER | TAR @ FAR ≤ 0.01% | Size |
| --- | --- | --- | --- | --- |
| **scrfd_500m + mobilefacenet** | 82.72 ms | 0.40% | 98.13% | 16.14 MB |
| scrfd_500m + adaface_ir50 | 294.11 ms | 0.30% | 99.47% | 176.92 MB |

MobileFaceNet is about 3.5× faster than AdaFace-IR50 and about 11× smaller, so it nearly meets the ≤ 15 MB model-size NFR. The cost is a small accuracy drop at the strict FAR ≤ 0.01% point. At the proposed NFR of FAR ≤ 0.1%, TAR is expected to exceed 99%.

## Setup (Windows 11, NVIDIA GPU)

```powershell
nvidia-smi                                   # check the driver
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt              # onnxruntime-gpu 1.32 + CUDA 13 / cuDNN 9 runtime DLLs
python -c "import onnxruntime as ort; ort.preload_dlls(); print(ort.get_available_providers())"
```

The last command must list `CUDAExecutionProvider`. `onnxruntime-gpu` ≥ 1.32 is built against **CUDA 13**, so the old `nvidia-*-cu12` packages do not work with it. Errors such as `cudart64_13.dll not found` mean that the `[cuda,cudnn]` extras are missing. A warning like `No registered plugin EP device found for 'CUDAExecutionProvider'` is harmless as long as the HUD shows `NVIDIA GPU (CUDA)`. Do **not** install the CPU `onnxruntime` package in the same venv, because it conflicts with `onnxruntime-gpu`. Put the two `.onnx` files in `models/`.

## Run

```powershell
python webcam_inference.py              # GPU required; raises an error if CUDA is not active
python webcam_inference.py --camera 1   # use another webcam
python webcam_inference.py --allow-cpu  # debugging only
```

| Key | Action |
| --- | --- |
| `E` | Enroll: type an ID in the terminal, then 5 gated frames are captured (≥ 0.3 s apart) and averaged into an L2-normalized centroid |
| `V` | Set the claimed `user_id` (1:1 verification) |
| `C` | Clear the claimed ID |
| `L` | Log the current trial to `local_webcam_eval.csv` and save a snapshot |
| `R` | Delete all enrolled profiles |
| `Q` | Quit |

The terminal prompts pause the video until you press Enter.

- **Enrollment quality gate:** each frame needs exactly 1 face, `det_score ≥ 0.6`, and a face of at least 80 px.
- **Storage gate:** the centroid must be 512-D, finite and unit-norm.
- **Stored record:** templates are saved to `local_db/enrolled_faces.json` with `model_version = scrfd500m_mbf_w600k_v1`. Records from another model version are ignored when the file loads.

## Real-world evaluation protocol

1. **Enroll** P01–P03 in bright light at 60–80 cm.
2. **Genuine trials (≥ 15):** the person claims their own ID. Cover bright and dim light × 40, 80 and 120 cm, plus glasses and head tilt. Log each trial with `L` and set the trial type to `genuine`.
3. **Impostor trials (≥ 5):** an unenrolled person, or another member, claims an enrolled ID. Log with type `impostor`. The 3×2 cross-claims between members give 6 more impostor trials cheaply.
4. **Analyze:**
   ```powershell
   python analyze_eval.py
   ```
   It prints the genuine and impostor score distributions, TAR, FAR and FRR at 0.3372, the genuine/impostor margin, latency p50/p95/p99, and a per-condition breakdown. It also saves `eval_score_hist.png`.

**Pre-committed threshold rule:** keep 0.3372 if there are 0 false accepts and webcam TAR ≥ 90%. Otherwise report the empirical separating interval and investigate. About 20 trials cannot certify a FAR value, so any change to the threshold must be checked against the LFW result.

## Offline validation on LFW (this implementation, RTX 3050 Laptop GPU)

`validate_lfw.py` runs the exact `FaceIDPipeline` from `webcam_inference.py` on the 6,000 LFW pairs:

```powershell
python validate_lfw.py . <lfw-deepfunneled image root> "benchmark_dataset/pairs (1).txt"
```

| Metric | Colab benchmark | This implementation |
| --- | --- | --- |
| EER | 0.40% | 0.47% |
| TAR at τ = 0.3372 | 98.13% | **98.13%** (FAR 0.033%, 1/3000) |
| TAR @ FAR ≤ 0.1% | — | 99.33% (τ = 0.2370) |
| Latency det + emb | 82.72 ms (CPU) | **19.2 ms mean, 33.9 ms p99 (GPU)** |
| Images with no face detected | — | 17 / 7,701 |

This confirms that the hand-written SCRFD decoder, the alignment and the MBF normalization reproduce the benchmark, so the 0.3372 threshold carries over. At the proposed NFR operating point (FAR ≤ 0.1%) the pipeline reaches TAR 99.33%, which meets TAR ≥ 99%.

## Results

_(Fill in after running `analyze_eval.py`.)_

| Metric | Value |
| --- | --- |
| Device | |
| Latency p50 / p99 (det + emb) | |
| Mean FPS | |
| Genuine score min / mean | |
| Impostor score max / mean | |
| TAR / FAR at 0.3372 | |
| Threshold decision | |

## Privacy (Decree 13/2023/ND-CP)

Only embeddings are stored as templates. `eval_snapshots/`, `demo_evidence/` and `local_db/` hold biometric data. They are listed in `.gitignore` and must never be committed. Delete them once the report is submitted.
