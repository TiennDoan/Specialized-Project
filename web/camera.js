// Shared browser webcam & overlay helpers (sends unflipped raw JPEG frames to backend)
export class WebcamController {
  constructor(videoEl, overlayCanvasEl, mirrored = true) {
    this.video = videoEl;
    this.overlay = overlayCanvasEl;
    this.mirrored = mirrored;
    this.captureCanvas = document.createElement("canvas");
    this.stream = null;
  }

  async start() {
    if (this.stream) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Trình duyệt không hỗ trợ camera (hãy mở bằng http://127.0.0.1:8000 trên Chrome/Edge).");
    }
    this.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false,
    });
    this.video.srcObject = this.stream;
    if (this.mirrored) this.video.classList.add("mirrored");
    await this.video.play();
  }

  stop() {
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    this.video.srcObject = null;
    this.clearOverlay();
  }

  async captureJpegBlob(quality = 0.88) {
    const w = this.video.videoWidth;
    const h = this.video.videoHeight;
    if (!w || !h) return null;
    this.captureCanvas.width = w;
    this.captureCanvas.height = h;
    const ctx = this.captureCanvas.getContext("2d");
    // Draw RAW unflipped frame so embeddings match webcam_inference.py identically
    ctx.drawImage(this.video, 0, 0, w, h);
    return new Promise((resolve) => this.captureCanvas.toBlob(resolve, "image/jpeg", quality));
  }

  clearOverlay() {
    const ctx = this.overlay.getContext("2d");
    ctx.clearRect(0, 0, this.overlay.width, this.overlay.height);
  }

  drawFaceOverlay({ bbox, kps, img_w, img_h, label, color = "#22c55e" }) {
    const rect = this.overlay.getBoundingClientRect();
    const cw = Math.max(1, Math.round(rect.width));
    const ch = Math.max(1, Math.round(rect.height));
    if (this.overlay.width !== cw || this.overlay.height !== ch) {
      this.overlay.width = cw;
      this.overlay.height = ch;
    }
    const ctx = this.overlay.getContext("2d");
    ctx.clearRect(0, 0, cw, ch);
    if (!bbox || !img_w || !img_h) return;

    // Match CSS object-fit: cover scaling
    const scale = Math.max(cw / img_w, ch / img_h);
    const drawnW = img_w * scale;
    const drawnH = img_h * scale;
    const offX = (cw - drawnW) / 2;
    const offY = (ch - drawnH) / 2;

    const mapX = (x) => {
      const px = this.mirrored ? img_w - x : x;
      return px * scale + offX;
    };
    const mapY = (y) => y * scale + offY;

    const xA = mapX(bbox[0]);
    const xB = mapX(bbox[2]);
    const x1 = Math.min(xA, xB);
    const x2 = Math.max(xA, xB);
    const y1 = mapY(bbox[1]);
    const y2 = mapY(bbox[3]);

    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    if (Array.isArray(kps)) {
      ctx.fillStyle = "#facc15";
      for (const pt of kps) {
        ctx.beginPath();
        ctx.arc(mapX(pt[0]), mapY(pt[1]), 3.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    if (label) {
      ctx.font = "600 14px 'Segoe UI', sans-serif";
      const tw = ctx.measureText(label).width;
      const ly = Math.max(24, y1 - 8);
      ctx.fillStyle = "rgba(15, 23, 42, 0.82)";
      ctx.fillRect(x1, ly - 18, tw + 14, 24);
      ctx.fillStyle = color;
      ctx.fillText(label, x1 + 7, ly - 1);
    }
  }
}
