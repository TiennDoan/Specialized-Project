"""Validate webcam_inference.FaceIDPipeline on the 6,000 LFW pairs.

Checks that the local implementation (SCRFD decoder + alignment + MBF normalization)
reproduces the team's benchmark (EER ~0.40%, target-FPR threshold ~0.3372).
Usage: python scripts/validate_lfw.py <project_dir> <lfw_img_root> <pairs.txt> [--allow-cpu]
"""
import os
import sys
import time

import cv2
import numpy as np

proj, img_root, pairs_path = sys.argv[1:4]
allow_cpu = "--allow-cpu" in sys.argv
sys.path.insert(0, proj)
os.chdir(proj)
import webcam_inference as w  # noqa: E402

pipe = w.FaceIDPipeline(w.DET_MODEL_PATH, w.EMB_MODEL_PATH, allow_cpu=allow_cpu)
print("Device:", pipe.active_device)


def path(name, n):
    return os.path.join(img_root, name, f"{name}_{int(n):04d}.jpg")


pairs = []
with open(pairs_path) as f:
    next(f)
    for line in f:
        p = line.split()
        if len(p) == 3:
            pairs.append((path(p[0], p[1]), path(p[0], p[2]), 1))
        elif len(p) == 4:
            pairs.append((path(p[0], p[1]), path(p[2], p[3]), 0))
print(f"{len(pairs)} pairs ({sum(l for *_, l in pairs)} genuine)")

uniq = sorted({a for a, _, _ in pairs} | {b for _, b, _ in pairs})
emb, no_face, lat = {}, 0, []
for i, pth in enumerate(uniq):
    img = cv2.imread(pth)
    t0 = time.perf_counter()
    bboxes, kpss, scores = pipe.detect_faces(img)
    if len(bboxes):
        # LFW: the subject is the face closest to the image center, not necessarily the largest
        cx, cy = img.shape[1] / 2, img.shape[0] / 2
        centers = np.stack([(bboxes[:, 0] + bboxes[:, 2]) / 2, (bboxes[:, 1] + bboxes[:, 3]) / 2], 1)
        j = int(np.argmin(((centers - [cx, cy]) ** 2).sum(1)))
        v = pipe.extract_embedding(img, kpss[j])
    else:
        no_face += 1
        v = None
    if v is None:  # fallback: center crop resize, no alignment
        c = cv2.resize(img[47:203, 47:203], (112, 112))
        rgb = cv2.cvtColor(c, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = ((rgb - 127.5) / 127.5).transpose(2, 0, 1)[None]
        v = pipe.emb_session.run(None, {pipe.emb_input_name: blob})[0][0]
        v = v / np.linalg.norm(v)
    lat.append((time.perf_counter() - t0) * 1000)
    emb[pth] = v
    if (i + 1) % 1000 == 0:
        print(f"  {i + 1}/{len(uniq)}")

y = np.array([l for *_, l in pairs])
s = np.array([float(np.dot(emb[a], emb[b])) for a, b, _ in pairs])
gen, imp = s[y == 1], s[y == 0]

ths = np.sort(np.unique(s))[::-1]
far = np.array([(imp >= t).mean() for t in ths])
frr = np.array([(gen < t).mean() for t in ths])
k = int(np.argmin(np.abs(far - frr)))
ok = np.where(far <= 1e-4)[0]
kt = ok[-1]
print(f"\nImages: {len(uniq)}, no face detected: {no_face}")
print(f"Latency det+emb: mean {np.mean(lat):.2f} ms, p99 {np.percentile(lat, 99):.2f} ms")
print(f"EER = {(far[k] + frr[k]) / 2 * 100:.2f}% at threshold {ths[k]:.4f}")
print(f"Threshold @ FAR<=0.01%: {ths[kt]:.4f}  TAR = {(1 - frr[kt]) * 100:.2f}%")
for tau in (0.3372, 0.2021):
    print(f"At tau={tau}: TAR={(gen >= tau).mean() * 100:.2f}%  FAR={(imp >= tau).mean() * 100:.3f}% "
          f"({int((imp >= tau).sum())}/{len(imp)} false accepts)")
i01 = np.where(far <= 1e-3)[0][-1]
print(f"Threshold @ FAR<=0.1%: {ths[i01]:.4f}  TAR = {(1 - frr[i01]) * 100:.2f}%")
