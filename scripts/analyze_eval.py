"""Analyze local_webcam_eval.csv: score distributions, TAR/FAR/FRR at the threshold,
latency percentiles, and a pre-committed threshold decision.

Usage:  python scripts/analyze_eval.py [--csv local_webcam_eval.csv] [--threshold 0.3372]
"""
import argparse
import csv

import numpy as np

DEFAULT_THRESHOLD = 0.3372
MIN_WEBCAM_TAR = 0.90  # pre-committed: keep threshold if TAR >= 90% and 0 false accepts


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def describe(name, arr):
    if len(arr) == 0:
        print(f"  {name:9s}: n=0")
        return
    print(f"  {name:9s}: n={len(arr):3d}  min={arr.min():.4f}  mean={arr.mean():.4f}  "
          f"max={arr.max():.4f}  std={arr.std():.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="local_webcam_eval.csv")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--plot", default="eval_score_hist.png")
    args = ap.parse_args()
    tau = args.threshold

    rows = load(args.csv)
    gen = np.array([float(r["Cosine_Score"]) for r in rows if r["Trial_Type"] == "genuine"])
    imp = np.array([float(r["Cosine_Score"]) for r in rows if r["Trial_Type"] == "impostor"])
    print(f"Loaded {len(rows)} trials from {args.csv} (threshold tau = {tau})\n")

    print("Score distributions:")
    describe("genuine", gen)
    describe("impostor", imp)

    tar = float((gen >= tau).mean()) if len(gen) else float("nan")
    far = float((imp >= tau).mean()) if len(imp) else float("nan")
    print(f"\nAt tau = {tau}:")
    print(f"  TAR = {tar * 100:.2f}%  ({int((gen >= tau).sum())}/{len(gen)})")
    print(f"  FRR = {(1 - tar) * 100:.2f}%")
    print(f"  FAR = {far * 100:.2f}%  ({int((imp >= tau).sum())}/{len(imp)})")

    if len(gen) and len(imp):
        margin = gen.min() - imp.max()
        print(f"  Margin (min genuine - max impostor) = {margin:.4f}"
              + ("  -> classes separable" if margin > 0 else "  -> classes OVERLAP"))

    print("\nBreakdown of genuine scores by condition:")
    groups = {}
    for r in rows:
        if r["Trial_Type"] == "genuine":
            key = f"{r['Lighting']}/{r['Distance_cm']}cm/{r['Condition']}"
            groups.setdefault(key, []).append(float(r["Cosine_Score"]))
    for key in sorted(groups):
        s = np.array(groups[key])
        print(f"  {key:30s} n={len(s):2d} mean={s.mean():.4f} min={s.min():.4f} "
              f"accepted={int((s >= tau).sum())}/{len(s)}")

    lat = np.array([float(r["Latency_total_ms"]) for r in rows])
    det = np.array([float(r["Latency_det_ms"]) for r in rows])
    emb = np.array([float(r["Latency_emb_ms"]) for r in rows])
    fps = np.array([float(r["FPS"]) for r in rows])
    if len(lat):
        p50, p95, p99 = np.percentile(lat, [50, 95, 99])
        print(f"\nLatency (det+emb): p50={p50:.2f} ms  p95={p95:.2f} ms  p99={p99:.2f} ms  "
              f"(det mean {det.mean():.2f}, emb mean {emb.mean():.2f})  mean loop FPS={fps.mean():.1f}")
        print(f"  NFR latency <= 300 ms: {'PASS' if p99 <= 300 else 'FAIL'} | "
              f"FPS >= 15: {'PASS' if fps.mean() >= 15 else 'FAIL'}")

    print("\nThreshold decision (pre-committed rule):")
    if len(gen) == 0 or len(imp) == 0:
        print("  Need both genuine and impostor trials.")
    elif far == 0 and tar >= MIN_WEBCAM_TAR:
        print(f"  KEEP tau = {tau}: 0 false accepts and TAR {tar * 100:.1f}% >= {MIN_WEBCAM_TAR * 100:.0f}%.")
    else:
        lo, hi = imp.max(), gen.min()
        print(f"  tau = {tau} does not satisfy the rule (FAR {far * 100:.1f}%, TAR {tar * 100:.1f}%).")
        if hi > lo:
            print(f"  Empirical separating interval: ({lo:.4f}, {hi:.4f}); midpoint {((lo + hi) / 2):.4f}.")
        else:
            print("  Genuine/impostor scores overlap; investigate failing conditions before retuning.")
        print(f"  Note: with {len(imp)} impostor trials the webcam test cannot certify FAR; "
              "any change must be re-checked against the LFW FAR <= 0.01% result.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        bins = np.linspace(min(-0.2, *(gen.tolist() + imp.tolist())), 1.0, 41)
        plt.figure(figsize=(8, 5))
        plt.hist(imp, bins=bins, alpha=0.6, color="tab:red", label=f"Impostor (n={len(imp)})")
        plt.hist(gen, bins=bins, alpha=0.6, color="tab:green", label=f"Genuine (n={len(gen)})")
        plt.axvline(tau, color="black", linestyle="--", label=f"tau = {tau}")
        plt.xlabel("Cosine similarity")
        plt.ylabel("Trials")
        plt.title("Webcam 1:1 verification scores - SCRFD-500M + MobileFaceNet")
        plt.legend()
        plt.tight_layout()
        plt.savefig(args.plot, dpi=150)
        print(f"\nHistogram saved to {args.plot}")
    except ImportError:
        print("\n(matplotlib not installed - skipping histogram)")


if __name__ == "__main__":
    main()
