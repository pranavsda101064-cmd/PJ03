const $ = (id) => document.getElementById(id);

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

function setChip(id, label, value, state) {
  const chip = $(id);
  chip.className = "chip " + (state || "");
  chip.innerHTML = escapeHtml(label) + " <b>" + escapeHtml(value) + "</b>";
}

async function refreshHealth() {
  try {
    const data = await api("/api/health");
    const perception = data.perception || {};
    const brain = data.brain || {};
    const camera = perception.camera || {};
    setChip("chip-perception", "Perception", perception.status || "down", perception.status === "ok" ? "ok" : "warn");
    setChip("chip-camera", "Camera", camera.fps != null ? camera.fps + " fps" : "-", camera.fps > 0 ? "ok" : "warn");
    setChip("chip-brain", "Brain", brain.status || "down", brain.status === "ok" ? "ok" : "down");
    setChip("chip-ollama", "Ollama", brain.ollama ? "up" : "down", brain.ollama ? "ok" : "down");
    if (data.error) showBanner(data.error);
    else hideBanner();
  } catch (error) {
    setChip("chip-perception", "Perception", "down", "down");
    setChip("chip-brain", "Brain", "down", "down");
    showBanner("Cannot reach the local services: " + error.message);
  }
}

async function refreshState() {
  try {
    const state = await api("/api/state");
    $("m-fps").textContent = state.fps ?? "-";
    $("m-latency").textContent = state.latency_ms ?? "-";
    $("m-tracks").textContent = (state.tracks || []).length;
    $("m-admin").textContent = state.admin_present ? "yes" : "no";
    const tracks = state.tracks || [];
    $("tracks").innerHTML = tracks.length
      ? tracks.map((track) => (
          "<tr><td>" + escapeHtml(track.track_id) + "</td><td>" + escapeHtml(track.label) +
          "</td><td>" + escapeHtml(Number(track.conf || 0).toFixed(2)) + "</td><td>" +
          escapeHtml(track.zone || "-") + "</td></tr>"
        )).join("")
      : '<tr><td colspan="4" class="muted">No tracks</td></tr>';
    const zones = state.zones || {};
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
  } catch (error) {
    $("source-current").textContent = "unavailable";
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
  const deep = $("deep").checked;
  setStatus("chat-status", deep ? "Deep AirLLM analysis can take minutes..." : "PJ03 is working...");
  try {
    const endpoint = deep ? "/api/deep" : "/api/chat";
    const body = deep ? { question: text } : { text, speak: $("speak").checked };
    const data = await api(endpoint, { method: "POST", body: JSON.stringify(body) });
    pending.remove();
    if (deep) {
      const details = "deep " + (data.generate_seconds ?? "?") + " s, load " +
        (data.load_seconds ?? "?") + " s, peak VRAM " + (data.peak_vram_mb ?? "?") + " MB";
      appendMessage("assistant", (data.text || "(no reply)") + "\n\n" + details, ["deep vision"]);
    } else {
      appendMessage("assistant", data.reply || "(no reply)", data.tools || []);
    }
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

$("new-chat").addEventListener("click", async () => {
  clearChat();
  try {
    await api("/api/reset", { method: "POST" });
    setStatus("chat-status", "New chat started.");
  } catch (error) {
    setStatus("chat-status", "Reset failed: " + error.message, true);
  }
});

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

refreshHealth();
refreshState();
refreshEvents();
refreshSource();
loadBenchmarks();
refreshSnapshot();
setInterval(refreshHealth, 3000);
setInterval(refreshState, 2000);
setInterval(refreshEvents, 4000);
setInterval(refreshSource, 6000);
setInterval(refreshSnapshot, 1000);
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) refreshSnapshot();
});
