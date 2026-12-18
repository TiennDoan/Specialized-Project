import { WebcamController } from "/static/camera.js";

const cam = new WebcamController(
  document.getElementById("video"),
  document.getElementById("overlay"),
  true
);

const claimedIdEl = document.getElementById("claimedId");
const doorIdEl = document.getElementById("doorId");
const camStatus = document.getElementById("camStatus");
const hudMsg = document.getElementById("hudMsg");
const hudYaw = document.getElementById("hudYaw");
const alertBox = document.getElementById("verifyAlert");
const btnVerifyOnce = document.getElementById("btnVerifyOnce");
const btnToggleLive = document.getElementById("btnToggleLive");
const verdictBox = document.getElementById("verdictBox");
const verdictTitle = document.getElementById("verdictTitle");
const verdictSub = document.getElementById("verdictSub");
const threshLabel = document.getElementById("threshLabel");
const logsBody = document.getElementById("logsBody");

let liveMode = false;
let busy = false;
let timerId = null;

function showAlert(kind, msg) {
  alertBox.className = `alert show ${kind}`;
  alertBox.textContent = msg;
}

function clearAlert() {
  alertBox.className = "alert";
}

async function initCameraAndConfig() {
  try {
    const h = await fetch("/api/health").then((r) => r.json());
    if (h.door_id) doorIdEl.value = h.door_id;
    if (h.threshold_tau) setThresholdTicks(h.threshold_tau);
  } catch (_) {}

  try {
    await cam.start();
    camStatus.className = "badge green";
    camStatus.textContent = "Camera sẵn sàng";
  } catch (err) {
    camStatus.className = "badge red";
    camStatus.textContent = "Lỗi camera";
    showAlert("error", err.message);
  }
}

function setThresholdTicks(tau) {
  threshLabel.textContent = `Ngưỡng τ = ${Number(tau).toFixed(4)}`;
  const pct = Math.max(0, Math.min(100, Number(tau) * 100));
  for (const id of ["th-m15", "th-0", "th-p15"]) {
    document.getElementById(id).style.left = `${pct}%`;
  }
}

function updateScoreBars(perPose, tau, matchedBin) {
  const mapping = [["-15", "m15"], ["0", "0"], ["15", "p15"]];
  for (const [key, id] of mapping) {
    const val = perPose ? perPose[key] : undefined;
    const lbl = document.getElementById(`score-${id}`);
    const bar = document.getElementById(`bar-${id}`);
    if (val === undefined || val === null) {
      lbl.textContent = "--";
      bar.style.width = "0%";
      bar.className = "score-fill";
    } else {
      const isBest = matchedBin !== null && String(matchedBin) === key;
      lbl.textContent = `${val.toFixed(4)}${isBest ? " ★" : ""}`;
      bar.style.width = `${Math.max(0, Math.min(100, val * 100))}%`;
      bar.className = `score-fill ${val >= tau ? "pass" : "fail"}`;
    }
  }
}

function renderResult(d) {
  setThresholdTicks(d.threshold_used);
  hudYaw.textContent = d.yaw_deg !== null && d.yaw_deg !== undefined
    ? `Yaw: ${d.yaw_deg >= 0 ? "+" : ""}${d.yaw_deg.toFixed(1)}°`
    : "Yaw: -- °";

  document.getElementById("mDet").textContent = `${d.latency_det_ms} ms`;
  document.getElementById("mEmb").textContent = `${d.latency_emb_ms} ms`;
  document.getElementById("mDb").textContent = `${d.latency_db_ms} ms`;
  const totalEl = document.getElementById("mTotal");
  totalEl.textContent = `${d.latency_total_ms} ms`;
  totalEl.style.color = d.latency_total_ms <= 300 ? "var(--green)" : "var(--red)";

  updateScoreBars(d.per_pose_scores, d.threshold_used, d.matched_pose_bin);

  let boxCls = "WARN";
  let drawColor = "#f59e0b";
  let headline = d.verdict;
  if (d.verdict === "ACCEPT") {
    boxCls = "ACCEPT";
    drawColor = "#22c55e";
    const poseTxt = d.matched_pose_bin !== null ? ` @ ${d.matched_pose_bin > 0 ? "+" : ""}${d.matched_pose_bin}°` : "";
    headline = `ACCEPT (${d.cosine_score.toFixed(4)}${poseTxt})`;
    if (d.reenroll_required) {
      boxCls = "WARN";  // access granted, but templates are older than 6 months
      drawColor = "#f59e0b";
    }
  } else if (d.verdict === "REJECT") {
    boxCls = "REJECT";
    drawColor = "#ef4444";
    headline = `REJECT (${d.cosine_score.toFixed(4)})`;
  } else if (d.verdict === "SPOOF") {
    boxCls = "REJECT";
    drawColor = "#ef4444";
    headline = `SPOOF (live ${d.liveness_score.toFixed(2)})`;
  }

  verdictBox.className = `verdict-box ${boxCls}`;
  verdictTitle.textContent = headline;
  verdictSub.textContent = d.message + (d.logged ? " · Đã ghi access_logs" : " · Chế độ xem trực tiếp");
  if (d.reenroll_token) {
    // Stop live mode so the link is not re-rendered every frame (a click would be lost).
    if (liveMode) stopLive();
    const link = document.createElement("a");
    link.href = `/enroll?reenroll=${encodeURIComponent(d.reenroll_token)}`;
    link.className = "btn btn-primary btn-sm";
    link.style.marginLeft = "8px";
    link.textContent = "Cập nhật khuôn mặt";
    verdictSub.appendChild(link);
  }
  hudMsg.textContent = d.message;

  if (d.face_detected && d.bbox) {
    cam.drawFaceOverlay({
      bbox: d.bbox,
      kps: d.kps,
      img_w: d.img_w,
      img_h: d.img_h,
      label: headline,
      color: drawColor,
    });
  } else {
    cam.clearOverlay();
  }
}

async function runVerify(logEvent) {
  const uid = claimedIdEl.value.trim();
  if (!uid) {
    showAlert("warn", "Vui lòng nhập Mã người dùng (Claimed ID) trước khi xác thực.");
    return false;
  }
  clearAlert();
  if (busy) return true;
  busy = true;
  try {
    const blob = await cam.captureJpegBlob(0.88);
    if (!blob) {
      showAlert("warn", "Camera chưa sẵn sàng.");
      return false;
    }
    const fd = new FormData();
    fd.append("claimed_user_id", uid);
    fd.append("door_id", doorIdEl.value.trim() || "LAPTOP-DEV-01");
    fd.append("log_event", logEvent ? "true" : "false");
    fd.append("file", blob, "probe.jpg");

    const res = await fetch("/api/verify/frame", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) {
      showAlert("error", data.detail || "Lỗi xác thực.");
      return false;
    }
    renderResult(data);
    if (logEvent) {
      await loadLogs();
    }
    return true;
  } catch (err) {
    showAlert("error", `Mất kết nối backend: ${err.message}`);
    return false;
  } finally {
    busy = false;
  }
}

btnVerifyOnce.addEventListener("click", async () => {
  btnVerifyOnce.disabled = true;
  await runVerify(true);
  btnVerifyOnce.disabled = false;
});

function stopLive() {
  liveMode = false;
  if (timerId) {
    clearTimeout(timerId);
    timerId = null;
  }
  btnToggleLive.textContent = "Bật quét liên tục (Live)";
  btnToggleLive.className = "btn btn-secondary";
}

async function liveLoop() {
  if (!liveMode) return;
  const ok = await runVerify(false);
  if (!ok) {
    stopLive();
    return;
  }
  if (liveMode) {
    timerId = setTimeout(liveLoop, 180);
  }
}

btnToggleLive.addEventListener("click", () => {
  if (liveMode) {
    stopLive();
    return;
  }
  if (!claimedIdEl.value.trim()) {
    showAlert("warn", "Nhập Mã người dùng trước khi bật quét liên tục.");
    return;
  }
  liveMode = true;
  btnToggleLive.textContent = "Dừng quét liên tục";
  btnToggleLive.className = "btn btn-danger";
  liveLoop();
});

claimedIdEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    btnVerifyOnce.click();
  }
});

async function loadLogs() {
  try {
    const res = await fetch("/api/logs?limit=12");
    const data = await res.json();
    const logs = data.logs || [];
    if (logs.length === 0) {
      logsBody.innerHTML = `<tr><td colspan="8" class="muted">Chưa có lượt xác thực nào được ghi.</td></tr>`;
      return;
    }
    logsBody.innerHTML = logs
      .map((l) => {
        const cls = l.verdict === "ACCEPT" ? "green" : l.verdict === "REJECT" || l.verdict === "SPOOF" ? "red" : "amber";
        const ts = l.created_at ? new Date(l.created_at).toLocaleString("vi-VN") : "--";
        return `
          <tr>
            <td>${escapeHtml(ts)}</td>
            <td>${escapeHtml(l.door_id)}</td>
            <td><strong>${escapeHtml(l.claimed_user_id || "--")}</strong></td>
            <td>${l.cosine_score !== null ? l.cosine_score.toFixed(4) : "--"}</td>
            <td>${l.threshold_used.toFixed(4)}</td>
            <td><span class="badge ${cls}">${escapeHtml(l.verdict)}</span></td>
            <td>${l.latency_db_ms !== null ? l.latency_db_ms.toFixed(2) : "--"}</td>
            <td>${l.latency_total_ms !== null ? l.latency_total_ms.toFixed(2) : "--"}</td>
          </tr>`;
      })
      .join("");
  } catch (_) {
    logsBody.innerHTML = `<tr><td colspan="8" class="muted">Không tải được access_logs.</td></tr>`;
  }
}

document.getElementById("btnRefreshLogs").addEventListener("click", loadLogs);

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

initCameraAndConfig();
loadLogs();
window.addEventListener("beforeunload", () => {
  stopLive();
  cam.stop();
});
