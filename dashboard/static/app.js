const $ = (id) => document.getElementById(id);

const state = {
  lastUploadPath: null,
  lastJobId: null,
  jobTimer: null,
  focusedTrack: null,
  hasReport: false,
  seenActions: new Set(),
};

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[char]);
}

function showBanner(message) {
  const banner = $("banner");
  banner.textContent = message;
  banner.classList.remove("hidden");
}

function hideBanner() {
  $("banner").classList.add("hidden");
}

function setStatus(id, message, isError = false) {
  const element = $(id);
  if (!element) return;
  element.textContent = message || "";
  element.classList.toggle("error", Boolean(isError));
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  let data = null;
  try {
    data = await response.json();
  } catch (error) {
    data = null;
  }
  if (!response.ok) {
    throw new Error((data && (data.error || data.detail)) || ("HTTP " + response.status));
  }
  return data || {};
}

function activatePanel(name) {
  if (!name) return;
  document.body.classList.remove("show-all");
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.classList.toggle("active", tab.dataset.panel === name);
  });
  document.querySelectorAll(".panel").forEach((panel) => {
    panel.classList.toggle("active", panel.dataset.panel === name);
  });
}

function toggleEverything() {
  document.body.classList.toggle("show-all");
}

document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => activatePanel(tab.dataset.panel));
});
$("open-everything").addEventListener("click", toggleEverything);

function setChip(id, label, value, chipState) {
  const chip = $(id);
  chip.className = "chip " + (chipState || "");
  chip.innerHTML =
    '<span class="dot"></span>' + escapeHtml(label) + " <b>" + escapeHtml(value) + "</b>";
}

async function refreshHealth() {
  try {
    const data = await api("/api/health");
    const perception = data.perception || {};
    const brain = data.brain || {};
    const voice = data.voice || {};
    const camera = perception.camera || {};
    setChip("chip-perception", "Perception", perception.status || "down", perception.status === "ok" ? "ok" : "warn");
    setChip("chip-camera", "Camera", camera.fps != null ? camera.fps + " fps" : "-", camera.fps > 0 ? "ok" : "warn");
    setChip("chip-brain", "Brain", brain.status || "down", brain.status === "ok" ? "ok" : "down");
    setChip("chip-ollama", "Ollama", brain.ollama ? "up" : "down", brain.ollama ? "ok" : "down");
    setChip(
      "chip-airllm",
      "Voice",
      voice.status || "down",
      voice.status === "ok" ? "ok" : voice.status === "degraded" ? "warn" : "down"
    );
    const stamp = data.checked_at ? new Date(data.checked_at * 1000).toLocaleTimeString() : "";
    if ($("health-updated")) $("health-updated").textContent = stamp ? "checked " + stamp : "checking";
    if (data.status === "degraded") {
      showBanner(
        data.brain_error || data.perception_error || "One local service is still starting."
      );
    } else {
      hideBanner();
    }
  } catch (error) {
    setChip("chip-perception", "Perception", "down", "down");
    setChip("chip-camera", "Camera", "down", "down");
    setChip("chip-brain", "Brain", "down", "down");
    setChip("chip-ollama", "Ollama", "down", "down");
    setChip("chip-airllm", "Voice", "down", "down");
    showBanner("Cannot reach the local services: " + error.message);
  }
}

function formatUniqueId(track) {
  if (track.elephant_id) {
    const raw = String(track.elephant_id).trim().toUpperCase();
    if (raw.startsWith("E") && /^\d+$/.test(raw.slice(1))) {
      return "ID " + Number(raw.slice(1));
    }
    return raw;
  }
  return "ID " + track.track_id;
}

function trackRow(track) {
  const focused = state.focusedTrack != null && String(track.track_id) === String(state.focusedTrack);
  const id = formatUniqueId(track);
  const speedOrDepth = track.label === "train" && Number(track.speed || 0) >= 2.5
    ? Number(track.speed).toFixed(1) + " km/h"
    : (track.depth_rel != null ? Number(track.depth_rel).toFixed(2) : "-");
  const risk = track.risk || "-";
  const detail = track.species || track.behaviour || "-";
  return '<tr class="track-row' + (focused ? " focused" : "") + '" data-track-id="' +
    escapeHtml(track.track_id) + '"><td><b>' + escapeHtml(id) + "</b></td><td>" +
    escapeHtml(track.label) + "</td><td>" + escapeHtml(detail) +
    "</td><td>" + escapeHtml(Number(track.conf || 0).toFixed(2)) +
    "</td><td>" + escapeHtml(speedOrDepth) + "</td><td>" + escapeHtml(risk) +
    "</td><td>" + escapeHtml(track.zone || "-") + "</td></tr>";
}

function applyFocus() {
  document.querySelectorAll("tr.track-row").forEach((row) => {
    row.classList.toggle("focused", state.focusedTrack != null && String(row.dataset.trackId) === String(state.focusedTrack));
  });
}

function focusTrack(trackId) {
  if (trackId == null || Number.isNaN(Number(trackId))) return;
  state.focusedTrack = Number(trackId);
  applyFocus();
  const row = document.querySelector('tr.track-row[data-track-id="' + state.focusedTrack + '"]');
  if (row) row.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

function renderLiveTracks(tracks) {
  $("tracks").innerHTML = tracks.length
    ? tracks.map(trackRow).join("")
    : '<tr><td colspan="7" class="muted">No tracks</td></tr>';
  if (!state.hasReport) renderDetection(tracks, true);
}

function detectionRow(item, live) {
  const focused = state.focusedTrack != null && String(item.track_id) === String(state.focusedTrack);
  const conf = live ? Number(item.conf || 0).toFixed(2) : (item.conf != null ? Number(item.conf).toFixed(2) : "-");
  const behaviour = item.behaviour || "-";
  const speed = Number(live ? item.speed || 0 : item.max_speed || 0).toFixed(2);
  const zone = live ? (item.zone || "-") : ((item.zones || []).join(", ") || "-");
  const group = item.group_id != null ? item.group_id : "-";
  return '<tr class="track-row' + (focused ? " focused" : "") + '" data-track-id="' +
    escapeHtml(item.track_id) + '"><td>' + escapeHtml(item.track_id) + "</td><td>" +
    escapeHtml(item.label) + "</td><td>" + escapeHtml(conf) + "</td><td>" +
    escapeHtml(behaviour) + "</td><td>" + escapeHtml(speed) + "</td><td>" +
    escapeHtml(zone) + "</td><td>" + escapeHtml(group) + "</td></tr>";
}

function renderDetection(items, live = false) {
  $("detection-tracks").innerHTML = items.length
    ? items.map((item) => detectionRow(item, live)).join("")
    : '<tr><td colspan="7" class="muted">No detections</td></tr>';
}

async function refreshState() {
  try {
    const payload = await api("/api/state");
    $("m-fps").textContent = payload.fps ?? "-";
    $("m-latency").textContent = payload.latency_ms ?? "-";
    $("m-tracks").textContent = (payload.tracks || []).length;
    const risk = payload.risk_level || "none";
    const train = payload.train_state || "unknown";
    const detail = payload.risk_detail || {};
    const tracksList = payload.tracks || [];
    const elephantCount = detail.elephants != null ? detail.elephants : tracksList.filter((t) => t.label === "elephant").length;
    const onTrackCount = detail.elephants_on_track != null ? detail.elephants_on_track : tracksList.filter((t) => t.label === "elephant" && t.risk === "high").length;
    const trainSpeed = detail.train_speed_kmh != null ? Number(detail.train_speed_kmh).toFixed(1) + " km/h" : "0 km/h";
    if ($("m-elephants")) $("m-elephants").textContent = elephantCount;
    if ($("m-on-track")) $("m-on-track").textContent = onTrackCount;
    if ($("m-train-speed")) $("m-train-speed").textContent = trainSpeed;
    const mRisk = $("m-risk"); if (mRisk) mRisk.textContent = risk.toUpperCase();
    const mTrain = $("m-train"); if (mTrain) mTrain.textContent = train;
    $("m-admin").textContent = payload.admin_present ? "yes" : "no";
    const banner = $("risk-banner");
    if (banner) {
      if (risk === "high" || risk === "medium") {
        banner.classList.remove("hidden");
        banner.textContent = `CORRIDOR RISK: ${risk.toUpperCase()} | Elephants: ${elephantCount} | On Track: ${onTrackCount} | Train: ${train} (${trainSpeed})`;
        banner.style.background = risk === "high" ? "#dc2626" : "#d97706";
        banner.style.color = "#ffffff";
      } else {
        banner.classList.add("hidden");
        banner.textContent = "";
      }
    }
    renderLiveTracks(payload.tracks || []);
    const zones = payload.zones || {};
    const zoneEntries = Object.entries(zones);
    $("zones").innerHTML = zoneEntries.length
      ? zoneEntries.map(([name, info]) => (
          "<tr><td>" + escapeHtml(name) + "</td><td>" + escapeHtml(info.count) +
          "</td><td>" + escapeHtml((info.labels || []).join(", ")) + "</td></tr>"
        )).join("")
      : '<tr><td colspan="3" class="muted">No zones</td></tr>';
  } catch (error) {
    // state is best effort; the health banner covers outages
  }
}

const snapshot = $("snapshot");
const snapshotEmpty = $("snapshot-empty");
snapshot.addEventListener("load", () => snapshotEmpty.classList.add("hidden"));
snapshot.addEventListener("error", () => snapshotEmpty.classList.remove("hidden"));

function refreshSnapshot() {
  if (document.hidden) return;
  snapshot.src = "/api/snapshot?annotated=1&t=" + Date.now();
}

async function refreshEvents() {
  try {
    const events = await api("/api/events?since=0&limit=20");
    const list = Array.isArray(events) ? events.slice().reverse() : [];
    $("events-count").textContent = String(list.length);
    if (!list.length) {
      $("event-list").innerHTML = '<p class="muted">No events yet.</p>';
      return;
    }
    $("event-list").innerHTML = list.map((event) => {
      const name = String(event.evidence_path || "").split(/[\\/]/).pop();
      const image = name ? '<img src="/api/evidence/' + encodeURIComponent(name) + '" alt="">' : "";
      const detail = event.detail ? JSON.stringify(event.detail) : "";
      const stamp = event.ts ? new Date(event.ts * 1000).toLocaleString() : "";
      return '<article class="event">' + image + '<div><strong>' + escapeHtml(event.type || "event") +
        "</strong><p>" + escapeHtml(stamp) + " | " + escapeHtml(event.label || "-") + " | zone " +
        escapeHtml(event.zone || "-") + " | track " + escapeHtml(event.track_id ?? "-") + "</p>" +
        (detail ? "<details><summary>detail</summary><pre>" + escapeHtml(detail) + "</pre></details>" : "") +
        "</div></article>";
    }).join("");
  } catch (error) {
    // events are best effort
  }
}

async function refreshSource() {
  try {
    const data = await api("/api/source");
    const source = data.source || {};
    let label = source.type || "-";
    if (source.type === "file") label = String(source.file || "").split(/[\\/]/).pop() || "file";
    if (source.type === "webcam") label = "webcam " + (source.index ?? 0);
    if (source.type === "rtsp" || source.type === "mjpeg") label = source.url || source.type;
    $("source-current").textContent = label;
    if ($("stage-source")) $("stage-source").textContent = label;
  } catch (error) {
    $("source-current").textContent = "unavailable";
    if ($("stage-source")) $("stage-source").textContent = "source unavailable";
  }
}

function clearChat() {
  $("messages").innerHTML = "";
  setStatus("chat-status", "");
}

async function switchSource(payload) {
  setStatus("source-status", "Switching source...");
  try {
    const data = await api("/api/source", { method: "POST", body: JSON.stringify(payload) });
    clearChat();
    state.hasReport = false;
    state.focusedTrack = null;
    setStatus("source-status", "Now using " + ((data.source && data.source.type) || "new source"));
    refreshSource();
    refreshState();
    refreshEvents();
    refreshSnapshot();
  } catch (error) {
    setStatus("source-status", "Source switch failed: " + error.message, true);
  }
}

$("upload").addEventListener("click", async () => {
  const file = $("file").files[0];
  if (!file) {
    setStatus("source-status", "Choose an image or video first.", true);
    return;
  }
  const form = new FormData();
  form.append("file", file);
  $("upload").disabled = true;
  setStatus("source-status", "Uploading and preparing media...");
  try {
    const response = await fetch("/api/upload", { method: "POST", body: form });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || data.error || ("HTTP " + response.status));
    state.lastUploadPath = data.path || data.file || null;
    state.hasReport = false;
    state.focusedTrack = null;
    clearChat();
    setStatus("source-status", "Now using " + data.file + (data.note ? ": " + data.note : ""));
    refreshSource();
    refreshState();
    refreshEvents();
    refreshSnapshot();
  } catch (error) {
    setStatus("source-status", "Upload failed: " + error.message, true);
  } finally {
    $("upload").disabled = false;
  }
});

function speciesCounts(objects) {
  const counts = {};
  (objects || []).forEach((item) => {
    const label = item.label || "unknown";
    counts[label] = (counts[label] || 0) + 1;
  });
  return Object.entries(counts).map(([label, count]) => label + " x" + count);
}

function renderJob(job) {
  const suffix = job.error ? ": " + job.error : (job.message ? ": " + job.message : "");
  $("job-status").textContent = (job.status || "unknown") + suffix;
  const raw = Number(job.progress || 0);
  const percent = Math.max(0, Math.min(100, raw <= 1 ? raw * 100 : raw));
  $("job-progress").style.width = percent.toFixed(1) + "%";
  const report = job.report || {};
  $("job-duration").textContent = report.duration_s != null ? report.duration_s : "-";
  $("job-frames").textContent = report.frames != null ? report.frames : "-";
  const counts = speciesCounts(report.objects || []);
  $("job-species").textContent = counts.length ? counts.join(", ") : "-";
}

function showJobVideo(jobId) {
  if (!jobId) return;
  const video = $("job-video");
  const empty = $("job-video-empty");
  video.src = "/api/jobs/" + encodeURIComponent(jobId) + "/video";
  video.load();
  video.classList.remove("hidden");
  empty.classList.add("hidden");
}

function renderTimeline(report) {
  const segments = report.segments || [];
  const container = $("behaviour-timeline");
  if (segments.length) {
    const maxEnd = Math.max.apply(null, segments.map((segment) => segment.end_ts || 0).concat([0.001]));
    container.innerHTML = segments.map((segment) => {
      const span = Math.max(0.001, (segment.end_ts || 0) - (segment.start_ts || 0));
      const width = Math.max(4, Math.min(100, (span / maxEnd) * 100));
      const start = Number(segment.start_ts || 0).toFixed(1);
      const end = Number(segment.end_ts || 0).toFixed(1);
      return '<div class="timeline-item"><strong>track ' + escapeHtml(segment.track_id) + " | " +
        escapeHtml(segment.label) + "</strong><div class=\"muted\">" + escapeHtml(segment.behaviour) +
        " | " + escapeHtml(start) + "s to " + escapeHtml(end) + "s</div><div class=\"bar-line\"><div class=\"bar\" style=\"width:" +
        width.toFixed(1) + '%"></div><span class="muted">' + span.toFixed(1) + "s</span></div></div>";
    }).join("");
    return;
  }
  const events = report.events || [];
  container.innerHTML = events.length
    ? events.map((event) => (
        '<div class="timeline-item"><strong>' + escapeHtml(event.type) + "</strong><div class=\"muted\">" +
        new Date((event.ts || 0) * 1000).toLocaleString() + " | " + escapeHtml(event.label || "-") +
        " | zone " + escapeHtml(event.zone || "-") + "</div></div>"
      )).join("")
    : '<p class="muted">No behaviour segments yet.</p>';
}

function renderReport(report) {
  state.hasReport = true;
  $("scene-summary").textContent = report.summary || "The report has no written summary.";
  renderDetection(report.objects || [], false);
  renderTimeline(report);
  if (report.id) {
    state.lastJobId = report.id;
    showJobVideo(report.id);
  }
  renderJob({ id: report.id, status: "done", progress: 1, report });
}

async function loadLatestReport() {
  try {
    const report = await api("/api/report/latest");
    renderReport(report);
    activatePanel("report");
  } catch (error) {
    $("scene-summary").textContent = "No report loaded: " + error.message;
  }
}

function stopJobPoll() {
  if (state.jobTimer) {
    clearTimeout(state.jobTimer);
    state.jobTimer = null;
  }
}

async function pollJob(jobId) {
  try {
    const job = await api("/api/jobs/" + encodeURIComponent(jobId));
    state.lastJobId = job.id || jobId;
    renderJob(job);
    if (job.status === "done") {
      stopJobPoll();
      if (job.report) renderReport(job.report);
      else await loadLatestReport();
      showJobVideo(state.lastJobId);
      return;
    }
    if (job.status === "failed" || job.status === "cancelled") {
      stopJobPoll();
      return;
    }
  } catch (error) {
    setStatus("job-status", "Job poll failed: " + error.message, true);
  }
  state.jobTimer = setTimeout(() => pollJob(jobId), 1000);
}

async function startAnalysis(path, kind) {
  if (!path) {
    setStatus("source-status", "Upload media first, then analyze it.", true);
    return;
  }
  setStatus("source-status", "Queuing analysis...");
  const payload = { path };
  if (kind) payload.kind = kind;
  try {
    const job = await api("/api/analyze", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    state.lastJobId = job.id;
    state.hasReport = false;
    renderJob(job);
    activatePanel("analyze");
    const video = $("job-video");
    video.removeAttribute("src");
    video.load();
    video.classList.add("hidden");
    $("job-video-empty").classList.remove("hidden");
    setStatus("source-status", "Analysis queued: " + (job.id || ""));
    stopJobPoll();
    pollJob(state.lastJobId);
  } catch (error) {
    setStatus("source-status", "Analyze failed: " + error.message, true);
  }
}

async function cancelAnalysis(jobId) {
  const target = jobId || state.lastJobId;
  if (!target) return;
  try {
    const job = await api("/api/jobs/" + encodeURIComponent(target) + "/cancel", { method: "POST" });
    renderJob(job);
    stopJobPoll();
  } catch (error) {
    setStatus("job-status", "Cancel failed: " + error.message, true);
  }
}

$("analyze-media").addEventListener("click", () => {
  startAnalysis(state.lastUploadPath);
});
$("refresh-report").addEventListener("click", loadLatestReport);

$("tracks").addEventListener("click", (event) => {
  const row = event.target.closest("tr[data-track-id]");
  if (row) focusTrack(Number(row.dataset.trackId));
});
$("detection-tracks").addEventListener("click", (event) => {
  const row = event.target.closest("tr[data-track-id]");
  if (row) focusTrack(Number(row.dataset.trackId));
});

$("connect").addEventListener("click", () => {
  const url = $("feed-url").value.trim();
  if (!url) {
    setStatus("source-status", "Enter a stream URL first.", true);
    return;
  }
  const type = url.toLowerCase().startsWith("rtsp://") ? "rtsp" : "mjpeg";
  switchSource({ type, url });
});

$("sample").addEventListener("click", () => switchSource({ preset: "sample" }));
$("webcam").addEventListener("click", () => switchSource({ preset: "webcam" }));

function appendMessage(role, text, tools = []) {
  const element = document.createElement("div");
  element.className = "msg " + role;
  element.textContent = text;
  if (tools.length) {
    const toolLine = document.createElement("span");
    toolLine.className = "tools";
    toolLine.textContent = "tools: " + tools.join(", ");
    element.appendChild(toolLine);
  }
  $("messages").appendChild(element);
  $("messages").scrollTop = $("messages").scrollHeight;
  return element;
}

async function sendChat(text) {
  appendMessage("user", text);
  const pending = appendMessage("assistant", "Thinking...");
  pending.classList.add("pending");
  $("send").disabled = true;
  setStatus("chat-status", "PJ03 is working...");
  try {
    const data = await api("/api/chat", {
      method: "POST",
      body: JSON.stringify({ text, speak: $("speak").checked }),
    });
    pending.remove();
    appendMessage("assistant", data.reply || "(no reply)", data.tools || []);
  } catch (error) {
    pending.remove();
    appendMessage("assistant", "Error: " + error.message);
  } finally {
    $("send").disabled = false;
    setStatus("chat-status", "");
  }
}

$("chat-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const input = $("chat-text");
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  sendChat(text);
});

async function sendDeep() {
  const input = $("chat-text");
  const question =
    input.value.trim() ||
    "Describe the current scene in detail, including the people and animals and what they are doing.";
  appendMessage("user", question);
  const pending = appendMessage("assistant", "Deep 8B is analyzing the scene...");
  pending.classList.add("pending");
  $("deep-button").disabled = true;
  setStatus("deep-status", "Running Qwen3-VL 8B...");
  try {
    const data = await api("/api/deep", {
      method: "POST",
      body: JSON.stringify({ question }),
    });
    pending.remove();
    const backend =
      data.backend === "airllm"
        ? "AirLLM"
        : data.backend === "ollama-3b-fallback"
          ? "Ollama 3B fallback"
          : "Ollama 8B";
    const elapsed = data.elapsed_s != null ? " in " + data.elapsed_s + "s" : "";
    appendMessage("assistant", data.text || "(no deep answer)");
    if (input.value.trim()) input.value = "";
    setStatus("deep-status", backend + elapsed);
  } catch (error) {
    pending.remove();
    appendMessage("assistant", "Deep 8B failed: " + error.message);
    setStatus("deep-status", "Deep 8B unavailable: " + error.message, true);
  } finally {
    $("deep-button").disabled = false;
  }
}

$("deep-button").addEventListener("click", sendDeep);
document.querySelectorAll("[data-prompt]").forEach((button) => {
  button.addEventListener("click", () => {
    $("chat-text").value = button.dataset.prompt || "";
    $("chat-form").dispatchEvent(new Event("submit", { cancelable: true, bubbles: true }));
  });
});

$("new-chat").addEventListener("click", async () => {
  clearChat();
  try {
    await api("/api/reset", { method: "POST" });
    setStatus("chat-status", "New chat started.");
  } catch (error) {
    setStatus("chat-status", "Reset failed: " + error.message, true);
  }
});

let recorder = null;
let recorderChunks = [];
let recording = false;

function playReplyAudio(data) {
  if (!data || !data.audio_base64) return;
  const audio = $("voice-audio");
  audio.src = "data:" + (data.audio_mime || "audio/wav") + ";base64," + data.audio_base64;
  audio.classList.remove("hidden");
  audio.play().catch(() => {});
}

async function sendVoice(blob) {
  const form = new FormData();
  form.append("file", blob, "voice.webm");
  setStatus("voice-status", "Transcribing...");
  try {
    const response = await fetch("/api/voice", { method: "POST", body: form });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || data.error || ("HTTP " + response.status));
    const transcript = typeof data.transcript === "string"
      ? data.transcript
      : (data.transcript && data.transcript.text) || "";
    if (transcript) appendMessage("user", transcript);
    appendMessage("assistant", data.reply || "(no reply)", data.tools || []);
    playReplyAudio(data);
    setStatus("voice-status", "");
  } catch (error) {
    setStatus("voice-status", "Voice failed: " + error.message, true);
  }
}

async function startRecording() {
  if (recording) return;
  if (!navigator.mediaDevices || !window.MediaRecorder) {
    setStatus("voice-status", "MediaRecorder is not available", true);
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recorder = new MediaRecorder(stream);
    recorderChunks = [];
    recorder.ondataavailable = (event) => {
      if (event.data && event.data.size) recorderChunks.push(event.data);
    };
    recorder.onstop = () => {
      stream.getTracks().forEach((track) => track.stop());
      const blob = new Blob(recorderChunks, { type: recorder.mimeType || "audio/webm" });
      recorder = null;
      sendVoice(blob);
    };
    recorder.start();
    recording = true;
    $("voice-button").classList.add("recording");
    $("voice-button").textContent = "Recording, release to send";
    setStatus("voice-status", "Listening...");
  } catch (error) {
    setStatus("voice-status", "Microphone blocked: " + error.message, true);
  }
}

function stopRecording() {
  if (!recording || !recorder) return;
  recording = false;
  $("voice-button").classList.remove("recording");
  $("voice-button").textContent = "Hold to talk";
  if (recorder.state !== "inactive") recorder.stop();
}

$("voice-button").addEventListener("pointerdown", (event) => {
  event.preventDefault();
  startRecording();
});
window.addEventListener("pointerup", stopRecording);
window.addEventListener("pointercancel", stopRecording);

async function executeAction(action) {
  const payload = action.payload || {};
  const type = action.type || "";
  if (type === "open_panel") {
    activatePanel(payload.panel || payload.name || payload.target || "live");
  } else if (type === "focus_track") {
    focusTrack(Number(payload.track_id ?? payload.id ?? payload.track));
    activatePanel("live");
  } else if (type === "show_report") {
    if (payload.report) renderReport(payload.report);
    else if (payload.job_id || payload.id) {
      try {
        const report = await api("/api/jobs/" + encodeURIComponent(payload.job_id || payload.id) + "/report");
        renderReport(report);
      } catch (error) {
        await loadLatestReport();
      }
    } else await loadLatestReport();
    activatePanel("report");
  } else if (type === "start_analysis") {
    activatePanel("analyze");
    startAnalysis(payload.path || state.lastUploadPath, payload.kind);
  } else if (type === "stop_analysis") {
    cancelAnalysis(payload.job_id || state.lastJobId);
  } else if (type === "toggle_narration") {
    $("speak").checked = payload.enabled != null ? Boolean(payload.enabled) : !$("speak").checked;
  } else if (type === "open_everything") {
    document.body.classList.add("show-all");
  }
}

async function pollUiActions() {
  try {
    const data = await api("/api/ui/pending");
    const actions = Array.isArray(data) ? data : (data.actions || []);
    for (const action of actions) {
      const key = (action.type || "") + "|" + (action.created_ts || 0) + "|" + JSON.stringify(action.payload || {});
      if (state.seenActions.has(key)) continue;
      state.seenActions.add(key);
      await executeAction(action);
    }
  } catch (error) {
    // the brain may be offline; keep the rest of the dashboard alive
  }
}

$("memory-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const query = $("memory-query").value.trim();
  if (!query) return;
  $("memory-results").innerHTML = '<p class="muted">Searching...</p>';
  try {
    const data = await api("/api/memory?q=" + encodeURIComponent(query) + "&k=5");
    const hits = data.hits || [];
    $("memory-results").innerHTML = hits.length
      ? hits.map((hit) => (
          '<div class="memory-hit"><b>' + escapeHtml(Number(hit.score || 0).toFixed(2)) + "</b>" +
          escapeHtml(hit.text || "") + '<div class="muted">' + escapeHtml(JSON.stringify(hit.meta || {})) +
          "</div></div>"
        )).join("")
      : '<p class="muted">No matches.</p>';
  } catch (error) {
    $("memory-results").innerHTML = '<p class="muted">Search failed: ' + escapeHtml(error.message) + "</p>";
  }
});

async function loadBenchmarks() {
  try {
    const data = await api("/api/benchmarks");
    const perception = data.perception || {};
    const brain = data.brain || {};
    const llm = brain.llm || {};
    const stt = brain.stt || {};
    const tts = brain.tts || {};
    const end = brain.end_to_end || {};
    $("bench-time").textContent = data.timestamp || "";
    const metrics = [
      ["Detect FPS", (perception.detect || {}).fps],
      ["Track FPS", (perception.track || {}).fps],
      ["Pose FPS", (perception.pose || {}).fps],
      ["LLM TTFT s", llm.ttft_s],
      ["Tokens/s", llm.tokens_per_s],
      ["STT RTF", stt.real_time_factor],
      ["TTS RTF", tts.real_time_factor],
      ["Speech to audio s", end.speech_end_to_audio_ready_s],
    ];
    $("bench-metrics").innerHTML = metrics.map(([label, value]) => (
      "<div><span>" + escapeHtml(label) + "</span><b>" + escapeHtml(value ?? "-") + "</b></div>"
    )).join("");
    const stages = ["detect", "track", "face", "pose", "end_to_end"];
    $("bench-stages").innerHTML =
      "<table><thead><tr><th>Stage</th><th>FPS</th><th>Mean ms</th></tr></thead><tbody>" +
      stages.map((stage) => {
        const stats = perception[stage] || {};
        return "<tr><td>" + escapeHtml(stage) + "</td><td>" + escapeHtml(stats.fps ?? "-") +
          "</td><td>" + escapeHtml(stats.mean_ms ?? "-") + "</td></tr>";
      }).join("") + "</tbody></table>";
  } catch (error) {
    $("bench-time").textContent = "No benchmarks yet";
  }
}

const jobVideo = $("job-video");
jobVideo.addEventListener("loadeddata", () => {
  $("job-video-empty").classList.add("hidden");
  jobVideo.classList.remove("hidden");
});
jobVideo.addEventListener("error", () => {
  if (jobVideo.getAttribute("src")) $("job-video-empty").classList.remove("hidden");
});

async function loadWhatsAppConfig() {
  if (!$("wa-provider")) return;
  try {
    const cfg = await api("/api/whatsapp/config");
    $("wa-provider").value = cfg.provider || "dry_run";
    $("wa-cooldown").value = cfg.cooldown_s ?? 15;
    $("wa-recipients").value = (cfg.recipients || []).join(", ");
    $("wa-enabled").checked = Boolean(cfg.enabled);
    const badge = $("wa-status-badge");
    if (badge) {
      badge.textContent = cfg.enabled && cfg.provider !== "dry_run" ? "LIVE: " + cfg.provider.toUpperCase() : "DRY RUN";
    }
  } catch (error) {
    // best effort
  }
}

async function loadWhatsAppHistory() {
  if (!$("wa-history")) return;
  try {
    const data = await api("/api/whatsapp/history?limit=20");
    const items = data.alerts || [];
    if (!items.length) {
      $("wa-history").innerHTML = '<p class="muted">No WhatsApp alerts logged yet.</p>';
      return;
    }
    $("wa-history").innerHTML = items.map((item) => {
      const stamp = item.ts ? new Date(item.ts * 1000).toLocaleString() : "";
      return '<div class="wa-item"><div><strong>' + escapeHtml(item.event_type || "alert") +
        " [" + escapeHtml(item.status || "logged") + "]</strong>" +
        '<div class="muted">' + escapeHtml(stamp) + " | " + escapeHtml((item.recipients || []).join(", ") || "dry-run") + "</div>" +
        "<pre>" + escapeHtml(item.message || "") + "</pre>" +
        (item.error ? '<div class="status error">' + escapeHtml(item.error) + "</div>" : "") +
        "</div></div>";
    }).join("");
  } catch (error) {
    // best effort
  }
}

if ($("wa-form")) {
  $("wa-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const provider = $("wa-provider").value;
    const recipients = $("wa-recipients").value.split(",").map((s) => s.trim()).filter(Boolean);
    const enabled = $("wa-enabled").checked;
    const cooldown_s = Number($("wa-cooldown").value || 15);
    const k1 = $("wa-key-1").value.trim();
    const k2 = $("wa-key-2").value.trim();
    const k3 = $("wa-key-3").value.trim();
    const payload = { provider, recipients, enabled, cooldown_s };
    if (provider === "meta_cloud") payload.meta_cloud = { phone_number_id: k1, access_token: k2 };
    if (provider === "twilio") payload.twilio = { account_sid: k1, auth_token: k2, ...(k3 ? { from_number: k3 } : {}) };
    if (provider === "callmebot") payload.callmebot = { api_key: k2 || k1 };
    if (provider === "webhook") payload.webhook = { url: k3 || k1, auth_header: k2 };
    setStatus("wa-form-status", "Saving WhatsApp settings...");
    try {
      await api("/api/whatsapp/config", { method: "POST", body: JSON.stringify(payload) });
      setStatus("wa-form-status", "WhatsApp configuration saved.");
      loadWhatsAppConfig();
    } catch (error) {
      setStatus("wa-form-status", "Save failed: " + error.message, true);
    }
  });
}

if ($("wa-test")) {
  $("wa-test").addEventListener("click", async () => {
    setStatus("wa-form-status", "Dispatching test alert...");
    try {
      const res = await api("/api/whatsapp/test", { method: "POST", body: JSON.stringify({}) });
      setStatus("wa-form-status", "Test alert status: " + (res.status || "ok"));
      loadWhatsAppHistory();
    } catch (error) {
      setStatus("wa-form-status", "Test failed: " + error.message, true);
    }
  });
}

if ($("wa-refresh")) {
  $("wa-refresh").addEventListener("click", loadWhatsAppHistory);
}

refreshHealth();
refreshState();
refreshEvents();
refreshSource();
loadBenchmarks();
loadWhatsAppConfig();
loadWhatsAppHistory();
refreshSnapshot();
pollUiActions();
setInterval(refreshHealth, 3000);
setInterval(refreshState, 2000);
setInterval(refreshEvents, 4000);
setInterval(loadWhatsAppHistory, 6000);
setInterval(refreshSource, 6000);
setInterval(refreshSnapshot, 1000);
setInterval(pollUiActions, 1000);
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) refreshSnapshot();
});
