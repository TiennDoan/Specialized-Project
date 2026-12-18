import { WebcamController } from "/static/camera.js";

const cam = new WebcamController(
  document.getElementById("video"),
  document.getElementById("overlay"),
  true
);

const form = document.getElementById("enrollForm");
const btnStart = document.getElementById("btnStart");
const btnCancel = document.getElementById("btnCancel");
const alertBox = document.getElementById("enrollAlert");
const camStatus = document.getElementById("camStatus");
const hudGuide = document.getElementById("hudGuide");
const hudTelemetry = document.getElementById("hudTelemetry");
const yawValue = document.getElementById("yawValue");
const yawNeedle = document.getElementById("yawNeedle");
const usersBody = document.getElementById("usersBody");

let activeSessionId = null;
// Periodic re-enrollment link from /verify: the profile already exists, only the 3 angles are re-captured.
const reenrollToken = new URLSearchParams(location.search).get("reenroll");
if (reenrollToken) {
  form.querySelectorAll(".field, .check-row").forEach((el) => (el.style.display = "none"));
  form.querySelectorAll("input, select").forEach((el) => (el.required = false));
  btnStart.textContent = "Bắt đầu cập nhật 3 góc";
}
let polling = false;
let timerId = null;

function showAlert(kind, msg) {
  alertBox.className = `alert show ${kind}`;
  alertBox.textContent = msg;
}

function resetPoseCards() {
  for (const [key, id] of [["-15", "m15"], ["0", "0"], ["15", "p15"]]) {
    document.getElementById(`card-${id}`).classList.remove("captured");
    document.getElementById(`zone-${id}`).classList.remove("done");
    const meta = document.getElementById(`meta-${id}`);
    meta.style.color = "var(--muted)";
    meta.textContent = "Chờ chụp...";
  }
}

function updatePoseCards(capturedBins) {
  const mapping = [["-15", "m15"], ["0", "0"], ["15", "p15"]];
  for (const [key, id] of mapping) {
    const info = capturedBins[key];
    const card = document.getElementById(`card-${id}`);
    const zone = document.getElementById(`zone-${id}`);
    const meta = document.getElementById(`meta-${id}`);
    if (info) {
      card.classList.add("captured");
      zone.classList.add("done");
      meta.style.color = "var(--green)";
      meta.textContent = `Đã lưu ✓ (yaw ${info.yaw_deg}°, nét ${info.sharpness_score})`;
    }
  }
}

function updateYawNeedle(yawDeg) {
  if (yawDeg === null || yawDeg === undefined) {
    yawValue.textContent = "Yaw: -- °";
    return;
  }
  yawValue.textContent = `Yaw: ${yawDeg >= 0 ? "+" : ""}${yawDeg.toFixed(1)}°`;
  const clamped = Math.max(-25, Math.min(25, yawDeg));
  const pct = ((clamped + 25) / 50) * 100;
  yawNeedle.style.left = `${pct}%`;
}

async function stopSession(cancelRemote = false) {
  if (timerId) {
    clearTimeout(timerId);
    timerId = null;
  }
  const sid = activeSessionId;
  activeSessionId = null;
  polling = false;
  btnStart.disabled = false;
  btnCancel.disabled = true;
  cam.clearOverlay();

  if (cancelRemote && sid) {
    try {
      await fetch(`/api/enroll/${sid}`, { method: "DELETE" });
    } catch (_) {}
  }
}

async function sendFrameTick() {
  if (!activeSessionId || polling) return;
  polling = true;
  try {
    const blob = await cam.captureJpegBlob(0.88);
    if (!blob) {
      polling = false;
      timerId = setTimeout(sendFrameTick, 150);
      return;
    }

    const fd = new FormData();
    fd.append("session_id", activeSessionId);
    fd.append("file", blob, "frame.jpg");

    const res = await fetch("/api/enroll/frame", { method: "POST", body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      showAlert("error", err.detail || "Lỗi khi xử lý khung hình.");
      await stopSession(false);
      return;
    }

    const data = await res.json();
    hudTelemetry.textContent = `Det ${data.latency_det_ms} ms | Emb ${data.latency_emb_ms} ms`;
    updateYawNeedle(data.yaw_deg);
    updatePoseCards(data.captured_bins || {});

    if (data.face_detected) {
      const boxColor = data.gate_reason ? "#f59e0b" : "#22c55e";
      const label = data.gate_reason
        ? data.gate_reason
        : `Yaw ${data.yaw_deg >= 0 ? "+" : ""}${data.yaw_deg}° | Nét ${data.sharpness}`;
      cam.drawFaceOverlay({
        bbox: data.bbox,
        kps: data.kps,
        img_w: data.img_w,
        img_h: data.img_h,
        label,
        color: boxColor,
      });
    } else {
      cam.clearOverlay();
    }

    if (data.completed) {
      hudGuide.textContent = `Hoàn tất! Đã lưu đủ 3 góc (-15°, 0°, +15°) cho ${data.user_id}.`;
      showAlert(
        "success",
        `Đăng ký thành công người dùng '${data.user_id}' (3 vector mã hóa AES-256-GCM đã lưu vào PostgreSQL).`
      );
      await stopSession(false);
      await loadUsers();
      return;
    }

    if (data.gate_reason) {
      hudGuide.textContent = `Chưa đạt điều kiện: ${data.gate_reason}`;
    } else {
      const need = (data.missing_bins || []).map((b) => `${b > 0 ? "+" : ""}${b}°`).join(", ");
      hudGuide.textContent = `Còn thiếu góc: ${need} — xoay nhẹ đầu vào vùng xanh.`;
    }
  } catch (err) {
    showAlert("error", `Mất kết nối backend: ${err.message}`);
    await stopSession(false);
    return;
  } finally {
    polling = false;
  }

  if (activeSessionId) {
    timerId = setTimeout(sendFrameTick, 160);
  }
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  resetPoseCards();
  showAlert("info", "Đang mở camera và khởi tạo phiên đăng ký...");

  try {
    await cam.start();
    camStatus.className = "badge green";
    camStatus.textContent = "Camera sẵn sàng";
  } catch (err) {
    camStatus.className = "badge red";
    camStatus.textContent = "Lỗi camera";
    showAlert("error", err.message);
    return;
  }

  const payload = {
    user_id: document.getElementById("userId").value.trim(),
    full_name: document.getElementById("fullName").value.trim(),
    role: document.getElementById("role").value,
    department: document.getElementById("department").value.trim() || null,
    consent_signed: document.getElementById("consent").checked,
    overwrite: document.getElementById("overwrite").checked,
  };

  try {
    const res = await fetch(reenrollToken ? "/api/reenroll/start" : "/api/enroll/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(reenrollToken ? { token: reenrollToken } : payload),
    });
    const data = await res.json();
    if (!res.ok) {
      showAlert("error", data.detail || "Không thể bắt đầu đăng ký.");
      return;
    }
    activeSessionId = data.session_id;
    btnStart.disabled = true;
    btnCancel.disabled = false;
    showAlert("info", `Đang thu thập 3 góc (-15°, 0°, +15°) cho '${data.user_id}'...`);
    sendFrameTick();
  } catch (err) {
    showAlert("error", `Lỗi kết nối: ${err.message}`);
  }
});

btnCancel.addEventListener("click", async () => {
  await stopSession(true);
  hudGuide.textContent = "Đã hủy phiên đăng ký.";
  showAlert("warn", "Đã hủy phiên đăng ký; không có dữ liệu nào được lưu vào CSDL.");
});

async function loadUsers() {
  try {
    const res = await fetch("/api/users");
    const data = await res.json();
    const users = data.users || [];
    if (users.length === 0) {
      usersBody.innerHTML = `<tr><td colspan="6" class="muted">Chưa có người dùng nào được đăng ký.</td></tr>`;
      return;
    }
    usersBody.innerHTML = users
      .map((u) => {
        const statusCls = u.status === "active" ? "green" : u.status === "revoked" ? "red" : "amber";
        const poses = (u.pose_bins || []).map((b) => `${b > 0 ? "+" : ""}${b}°`).join(", ") || "—";
        const nextStatus = u.status === "active" ? "revoked" : "active";
        const nextLabel = u.status === "active" ? "Thu hồi" : "Kích hoạt lại";
        return `
          <tr>
            <td><strong>${escapeHtml(u.user_id)}</strong></td>
            <td>${escapeHtml(u.full_name)}</td>
            <td>${escapeHtml(u.role)}</td>
            <td><span class="badge ${statusCls}">${escapeHtml(u.status)}</span></td>
            <td>${escapeHtml(poses)} (${u.n_embeddings})</td>
            <td>
              <button class="btn btn-secondary btn-sm" data-toggle="${escapeHtml(u.user_id)}" data-next="${nextStatus}">${nextLabel}</button>
              <button class="btn btn-danger btn-sm" data-delete="${escapeHtml(u.user_id)}">Xóa cứng</button>
            </td>
          </tr>`;
      })
      .join("");
  } catch (_) {
    usersBody.innerHTML = `<tr><td colspan="6" class="muted">Lỗi khi tải danh sách người dùng.</td></tr>`;
  }
}

usersBody.addEventListener("click", async (e) => {
  const toggleBtn = e.target.closest("[data-toggle]");
  if (toggleBtn) {
    const uid = toggleBtn.dataset.toggle;
    const next = toggleBtn.dataset.next;
    await fetch(`/api/users/${encodeURIComponent(uid)}/status`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ status: next }),
    });
    await loadUsers();
    return;
  }

  const delBtn = e.target.closest("[data-delete]");
  if (delBtn) {
    const uid = delBtn.dataset.delete;
    if (!confirm(`Xóa cứng người dùng '${uid}' và toàn bộ vector sinh trắc? (Hành động không thể hoàn tác)`)) {
      return;
    }
    const res = await fetch(`/api/users/${encodeURIComponent(uid)}`, { method: "DELETE" });
    if (res.ok) {
      showAlert("success", `Đã xóa cứng người dùng '${uid}' (Right to Erasure).`);
      await loadUsers();
    }
  }
});

document.getElementById("btnRefreshUsers").addEventListener("click", loadUsers);

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

loadUsers();
window.addEventListener("beforeunload", () => stopSession(true));
