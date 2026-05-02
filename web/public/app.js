// StackEcho frontend: text-mode (POST /api/ask) plus a stub voice WebSocket
// path that demonstrates the protocol. The memory panel is updated from the
// /api/ask response on every turn.
(() => {
  const callerId = "web-" + Math.random().toString(36).slice(2, 8);
  const convoId = "conv-" + Date.now();

  const $messages = document.getElementById("messages");
  const $tier = document.getElementById("tier");
  const $latency = document.getElementById("latency");
  const $chunks = document.getElementById("chunks");
  const $hitRate = document.getElementById("hitRate");
  const $counters = document.getElementById("counters");
  const $bar1 = document.getElementById("bar-tier1");
  const $bar23 = document.getElementById("bar-tier23");
  const $bar3 = document.getElementById("bar-tier3");
  const $form = document.getElementById("askForm");
  const $query = document.getElementById("query");
  const $micBtn = document.getElementById("micBtn");

  function addUser(text) {
    const d = document.createElement("div");
    d.className = "msg-user";
    d.textContent = "You: " + text;
    $messages.appendChild(d);
  }
  function addAssistant(text, meta) {
    const d = document.createElement("div");
    d.className = "msg-asst";
    d.textContent = "StackEcho: " + text;
    $messages.appendChild(d);
    if (meta) {
      const m = document.createElement("div");
      m.className = "msg-meta";
      m.textContent = meta;
      $messages.appendChild(m);
    }
    $messages.scrollTop = $messages.scrollHeight;
  }
  function setTier(tier, label, ms) {
    $tier.classList.remove("tier-idle", "tier-1", "tier-23", "tier-3");
    if (tier === 1) {
      $tier.classList.add("tier-1");
      $tier.textContent = "Tier 1 — " + label;
    } else if (tier === 23) {
      $tier.classList.add("tier-23");
      $tier.textContent = "Tier 2/3 — " + label;
    } else if (tier === 3) {
      $tier.classList.add("tier-3");
      $tier.textContent = "Tier 3 only — " + label;
    } else {
      $tier.classList.add("tier-idle");
      $tier.textContent = label || "(unknown)";
    }
    $latency.textContent = ms != null ? ms + " ms decision latency" : "";
  }
  function setChunks(chunks) {
    $chunks.innerHTML = "";
    (chunks || []).forEach((c) => {
      const li = document.createElement("li");
      const path = (c.section_path || []).join(" › ");
      li.textContent = c.title + (path ? " — " + path : "");
      $chunks.appendChild(li);
    });
  }
  function setStats(stats) {
    if (!stats) return;
    const total = stats.Tier1 + stats.Tier23 + stats.Tier3Only;
    if (total === 0) return;
    $hitRate.textContent = (stats.Tier1HitRate * 100).toFixed(0) + "%";
    $counters.textContent = `tier1=${stats.Tier1} tier23=${stats.Tier23} tier3=${stats.Tier3Only} (n=${total})`;
    $bar1.style.flex = stats.Tier1;
    $bar23.style.flex = stats.Tier23;
    $bar3.style.flex = stats.Tier3Only;
  }

  $form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = $query.value.trim();
    if (!q) return;
    $query.value = "";
    addUser(q);
    try {
      const r = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q, caller_id: callerId, conversation_id: convoId }),
      });
      if (!r.ok) {
        addAssistant("(error " + r.status + ")");
        return;
      }
      const j = await r.json();
      setTier(j.tier, j.tier_label, j.latency_ms);
      setChunks(j.chunks);
      setStats(j.router_stats);
      addAssistant(j.answer, `tier=${j.tier_label} latency=${j.latency_ms}ms tokens_in=${j.tokens_in} tokens_out=${j.tokens_out} cache_read=${j.cache_read}`);
    } catch (err) {
      addAssistant("(network error: " + err.message + ")");
    }
  });

  // Voice WebSocket — stub-aware (the server-side script-driven STT will
  // ignore actual audio frames in stub mode; flip STACKECHO_STUB_VOICE=0 in
  // production with Deepgram credentials to enable real audio).
  let ws = null;
  let mediaStream = null;
  let audioCtx = null;
  let processor = null;
  $micBtn.addEventListener("click", async () => {
    if (ws) {
      try { mediaStream.getTracks().forEach((t) => t.stop()); } catch (_) {}
      try { processor && processor.disconnect(); } catch (_) {}
      try { audioCtx && audioCtx.close(); } catch (_) {}
      try { ws.close(); } catch (_) {}
      ws = null;
      $micBtn.setAttribute("aria-pressed", "false");
      $micBtn.textContent = "🎙 Voice";
      return;
    }
    if (!navigator.mediaDevices) {
      addAssistant("(microphone not available in this browser)");
      return;
    }
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.binaryType = "arraybuffer";
    ws.onopen = () => {
      ws.send(JSON.stringify({ type: "hello", caller_id: callerId, conversation_id: convoId }));
    };
    ws.onmessage = (ev) => {
      if (typeof ev.data !== "string") {
        // Audio frame; drop or play via WebAudio. For brevity, log the byte size.
        return;
      }
      try {
        const m = JSON.parse(ev.data);
        if (m.type === "tier_decision") setTier(m.tier, m.label, m.latency_ms);
        if (m.type === "retrieved_chunks") setChunks(m.chunks);
        if (m.type === "transcript_final") addUser(m.text);
        if (m.type === "text_delta") {
          // Append to the last assistant bubble or create one.
          let last = $messages.lastElementChild;
          if (!last || !last.classList.contains("msg-asst")) {
            last = document.createElement("div");
            last.className = "msg-asst";
            last.textContent = "StackEcho: ";
            $messages.appendChild(last);
          }
          last.textContent += m.text;
        }
      } catch (_) {}
    };
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({ audio: { sampleRate: 16000, channelCount: 1 } });
      audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
      const src = audioCtx.createMediaStreamSource(mediaStream);
      processor = audioCtx.createScriptProcessor(2048, 1, 1);
      src.connect(processor);
      processor.connect(audioCtx.destination);
      processor.onaudioprocess = (ev) => {
        const ch = ev.inputBuffer.getChannelData(0);
        const buf = new Int16Array(ch.length);
        for (let i = 0; i < ch.length; i++) buf[i] = Math.max(-32768, Math.min(32767, ch[i] * 32768));
        if (ws && ws.readyState === 1) ws.send(buf.buffer);
      };
      $micBtn.setAttribute("aria-pressed", "true");
      $micBtn.textContent = "■ Stop";
    } catch (err) {
      addAssistant("(mic error: " + err.message + ")");
      try { ws.close(); } catch (_) {}
      ws = null;
    }
  });
})();
