(() => {
  // Same origin when served by FastAPI. Falls back to localhost if the HTML is opened as a file.
  const API = location.protocol === "file:" ? "http://127.0.0.1:8000" : "";

  const $ = (id) => document.getElementById(id);
  const feed = $("feed");
  const empty = $("empty");
  const input = $("input");
  const sendBtn = $("sendBtn");
  const composer = $("composer");
  const statusList = $("statusList");
  const barDot = $("barDot");
  const topK = $("topK");
  const topKOut = $("topKOut");

  let busy = false;

  /* ---------------- helpers ---------------- */
  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function escapeHtml(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function inline(s) {
    return s
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  }

  // Small, safe markdown subset: paragraphs, lists, bold, inline code.
  function renderMarkdown(raw) {
    const lines = escapeHtml(raw).split(/\r?\n/);
    let html = "";
    let list = null; // "ul" | "ol"
    let para = [];

    const flushPara = () => {
      if (para.length) { html += `<p>${inline(para.join("<br>"))}</p>`; para = []; }
    };
    const closeList = () => { if (list) { html += `</${list}>`; list = null; } };

    for (const line of lines) {
      const ul = line.match(/^\s*[-*]\s+(.*)/);
      const ol = line.match(/^\s*\d+[.)]\s+(.*)/);
      if (ul || ol) {
        flushPara();
        const type = ul ? "ul" : "ol";
        if (list !== type) { closeList(); html += `<${type}>`; list = type; }
        html += `<li>${inline((ul || ol)[1])}</li>`;
      } else if (!line.trim()) {
        flushPara(); closeList();
      } else {
        closeList(); para.push(line);
      }
    }
    flushPara(); closeList();
    return html;
  }

  function fmtTime(sec) {
    sec = Math.max(0, Math.floor(sec));
    const h = Math.floor(sec / 3600);
    const m = Math.floor((sec % 3600) / 60);
    const s = sec % 60;
    const mm = String(m).padStart(h ? 2 : 1, "0");
    const ss = String(s).padStart(2, "0");
    return h ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
  }

  function scrollDown() { feed.scrollTop = feed.scrollHeight; }

  function hideEmpty() { if (empty) empty.style.display = "none"; }

  /* ---------------- status ---------------- */
  function statusRow(state, label, detail) {
    const li = el("li");
    li.appendChild(el("span", `dot ${state}`));
    const box = el("span");
    box.appendChild(document.createTextNode(label));
    if (detail) box.appendChild(el("small", "", detail));
    li.appendChild(box);
    return li;
  }

  async function loadStatus() {
    statusList.replaceChildren(statusRow("wait", "Checking..."));
    barDot.className = "dot wait";
    try {
      const res = await fetch(`${API}/api/status`);
      const s = await res.json();

      const rows = [];
      rows.push(s.data_loaded
        ? statusRow("ok", "Course data loaded", `${s.chunks} chunks from ${s.videos} videos`)
        : statusRow("bad", "Course data missing", s.data_error || "embeddings.joblib not found"));
      rows.push(s.ollama_running
        ? statusRow("ok", "Ollama is running")
        : statusRow("bad", "Ollama not reachable", "Start Ollama, then check again"));
      if (s.ollama_running) {
        rows.push(s.embed_model_ready
          ? statusRow("ok", `Embedding model: ${s.embed_model}`)
          : statusRow("bad", `Embedding model missing`, `Run: ollama pull ${s.embed_model}`));
        rows.push(s.llm_model_ready
          ? statusRow("ok", `Language model: ${s.llm_model}`)
          : statusRow("bad", `Language model missing`, `Run: ollama pull ${s.llm_model}`));
      }
      statusList.replaceChildren(...rows);

      const allOk = s.data_loaded && s.ollama_running && s.embed_model_ready && s.llm_model_ready;
      barDot.className = `dot ${allOk ? "ok" : "bad"}`;
    } catch (e) {
      statusList.replaceChildren(statusRow("bad", "Backend not reachable", "Run python app.py and reload this page"));
      barDot.className = "dot bad";
    }
  }

  /* ---------------- messages ---------------- */
  function addUser(text) {
    hideEmpty();
    const msg = el("div", "msg user");
    msg.appendChild(el("div", "bubble", text));
    feed.appendChild(msg);
    scrollDown();
  }

  function addThinking() {
    const msg = el("div", "msg bot");
    const bubble = el("div", "bubble thinking");
    const pulse = el("span", "pulse");
    pulse.append(el("i"), el("i"), el("i"));
    const label = el("span", "", "Searching the course videos... 0s");
    bubble.append(pulse, label);
    msg.appendChild(bubble);
    feed.appendChild(msg);
    scrollDown();

    const start = Date.now();
    const timer = setInterval(() => {
      const secs = Math.floor((Date.now() - start) / 1000);
      label.textContent = `Searching the course videos... ${secs}s`;
    }, 1000);

    return { msg, stop() { clearInterval(timer); } };
  }

  function sourceCard(src, best) {
    const card = el("div", "source");
    card.appendChild(el("span", "tc", `${fmtTime(src.start)} - ${fmtTime(src.end)}`));

    const head = el("div", "src-head");
    head.appendChild(el("span", "src-title", src.title));
    head.appendChild(el("span", "src-num", `Video ${src.number}`));
    card.appendChild(head);

    const meta = el("div", "src-match");
    const bg = el("span", "bar-bg");
    const fill = el("span", "bar-fill");
    const pct = best > 0 ? Math.max(6, Math.round((src.score / best) * 100)) : 0;
    fill.style.width = `${pct}%`;
    bg.appendChild(fill);
    meta.append(bg, document.createTextNode(`match ${src.score.toFixed(2)}`));

    const text = el("div", "src-text", src.text);
    // Layout: timecode (col 1, spans 2 rows) | title row + text + match
    const right = el("div");
    right.append(head, text, meta);
    meta.style.marginTop = "4px";
    card.replaceChildren(card.firstChild, right);
    return card;
  }

  function addAnswer(data, thinking) {
    thinking.stop();
    thinking.msg.replaceChildren();

    const bubble = el("div", "bubble");
    bubble.innerHTML = renderMarkdown(data.answer);
    thinking.msg.appendChild(bubble);
    thinking.msg.appendChild(el("div", "meta", `Answered in ${data.seconds}s`));

    if (data.sources && data.sources.length) {
      const wrap = el("div", "sources");
      wrap.appendChild(el("h3", "", "Matching video moments"));
      const list = el("div", "source-list");
      const best = Math.max(...data.sources.map((s) => s.score));
      data.sources.forEach((s) => list.appendChild(sourceCard(s, best)));
      wrap.appendChild(list);
      thinking.msg.appendChild(wrap);
    }
    scrollDown();
  }

  function addError(message, thinking) {
    thinking.stop();
    thinking.msg.replaceChildren();
    const bubble = el("div", "bubble error");
    const strong = el("strong", "", "Something went wrong. ");
    bubble.append(strong, document.createTextNode(message));
    thinking.msg.appendChild(bubble);
    scrollDown();
    loadStatus();
  }

  /* ---------------- ask ---------------- */
  async function ask(question) {
    if (busy || !question.trim()) return;
    busy = true;
    sendBtn.disabled = true;

    addUser(question);
    const thinking = addThinking();

    try {
      const res = await fetch(`${API}/api/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, top_k: Number(topK.value) }),
      });
      let data = null;
      try { data = await res.json(); } catch (_) { /* ignore */ }

      if (!res.ok) {
        let detail = data && data.detail;
        if (Array.isArray(detail)) detail = "Please check your question and try again.";
        throw new Error(detail || `Request failed (${res.status}).`);
      }
      addAnswer(data, thinking);
    } catch (err) {
      const offline = err instanceof TypeError;
      addError(offline ? "Cannot reach the backend. Make sure python app.py is running." : err.message, thinking);
    } finally {
      busy = false;
      sendBtn.disabled = false;
      input.focus();
    }
  }

  /* ---------------- events ---------------- */
  function autosize() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 160) + "px";
  }

  composer.addEventListener("submit", (e) => {
    e.preventDefault();
    const q = input.value.trim();
    if (!q) return;
    input.value = "";
    autosize();
    ask(q);
  });

  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      composer.requestSubmit();
    }
  });
  input.addEventListener("input", autosize);

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => ask(chip.textContent.trim()));
  });

  topK.addEventListener("input", () => { topKOut.textContent = topK.value; });
  $("refreshBtn").addEventListener("click", loadStatus);

  $("clearBtn").addEventListener("click", () => {
    if (busy) return;
    feed.querySelectorAll(".msg").forEach((m) => m.remove());
    empty.style.display = "";
    feed.scrollTop = 0;
  });

  const closeMenu = () => document.body.classList.remove("menu-open");
  $("menuBtn").addEventListener("click", () => document.body.classList.add("menu-open"));
  $("scrim").addEventListener("click", closeMenu);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeMenu(); });

  loadStatus();
  setInterval(() => { if (!busy) loadStatus(); }, 30000);
  input.focus();
})();
