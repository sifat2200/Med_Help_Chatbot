/* MedHelp chat client. No frameworks, no third-party requests.
 * All server text is inserted with textContent / createTextNode, never as markup, so
 * model output or retrieved text can't inject markup or script (XSS-safe by construction). */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const chat = $("chat"), form = $("composer"), input = $("text"), sendBtn = $("send");
  const toast = $("toast"), empty = $("empty");
  const rxBtn = $("rxBtn"), rxFile = $("rxFile"), rxCam = $("rxCam"), rxMenu = $("rxMenu");
  const RX_MAX_BYTES = 5 * 1024 * 1024, RX_MAX_NAMES = 10, RX_MAX_EDGE = 2200;
  let busy = false, toastTimer = null, ctrl = null;

  // ---------------------------------------------------------------- small helpers
  function el(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }
  function icon(name) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("class", "ico");
    const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
    use.setAttribute("href", "#i-" + name);
    svg.appendChild(use);
    return svg;
  }
  function showToast(msg) {
    toast.textContent = msg;
    toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => (toast.hidden = true), 5500);
  }
  function nearBottom() { return chat.scrollHeight - chat.scrollTop - chat.clientHeight < 140; }
  function scrollDown(force) {
    if (force || nearBottom()) chat.scrollTo({ top: chat.scrollHeight, behavior: "smooth" });
  }
  function nowLabel() { return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }); }
  function autosize() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 140) + "px";
  }

  // ---------------------------------------------------------------- theme (light / dark)
  const root = document.documentElement;
  function setTheme(t) {
    root.setAttribute("data-theme", t);
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", t === "light" ? "#f3f6ff" : "#070b1a");
    try { localStorage.setItem("medhelp-theme", t); } catch (e) { /* private mode */ }
  }
  (function initTheme() {
    let t = new URLSearchParams(location.search).get("theme");   // ?theme=light|dark overrides the saved choice
    if (t !== "light" && t !== "dark") {
      try { t = localStorage.getItem("medhelp-theme"); } catch (e) { t = null; }
    }
    if (t !== "light" && t !== "dark") t = window.matchMedia && matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
    setTheme(t);
  })();
  $("themeBtn").addEventListener("click", () => setTheme(root.getAttribute("data-theme") === "light" ? "dark" : "light"));

  // ---------------------------------------------------------------- server status pill
  const statusEl = $("status"), statusText = $("statusText");
  function setStatus(state, text) { statusEl.dataset.state = state; statusText.textContent = text; }
  async function pollHealth() {
    try {
      const r = await fetch("/health", { cache: "no-store" });
      const d = await r.json();
      if (d.ready) setStatus("ok", "Ready");
      else setStatus("warm", d.model_loaded === false ? "Model not loaded" : "Warming up");
    } catch (e) { setStatus("off", "Offline"); }
  }
  pollHealth();
  setInterval(pollHealth, 20000);

  // ---------------------------------------------------------------- rich text (safe subset)
  function appendInline(holder, text) {
    text.split(/(\*\*[^*]+\*\*)/g).forEach((part) => {
      if (/^\*\*[^*]+\*\*$/.test(part)) {
        const b = document.createElement("strong");
        b.textContent = part.slice(2, -2);
        holder.appendChild(b);
        return;
      }
      part.split(/(\[\d{1,2}\])/g).forEach((seg) => {
        if (/^\[\d{1,2}\]$/.test(seg)) holder.appendChild(el("span", "cite", seg.slice(1, -1)));
        else if (seg) holder.appendChild(document.createTextNode(seg));
      });
    });
  }
  // **bold**, "- " / "1. " lists, [n] citation chips, paragraphs
  function renderRich(container, text) {
    text.split(/\n{2,}/).forEach((block) => {
      const lines = block.split("\n").filter((l) => l.trim() !== "");
      if (!lines.length) return;
      const isList = lines.every((l) => /^\s*([-*•]|\d+[.)])\s+/.test(l));
      const parent = document.createElement(isList ? "ul" : "p");
      lines.forEach((line, i) => {
        const holder = isList ? document.createElement("li") : parent;
        appendInline(holder, isList ? line.replace(/^\s*([-*•]|\d+[.)])\s+/, "") : line);
        if (isList) parent.appendChild(holder);
        else if (i < lines.length - 1) parent.appendChild(document.createElement("br"));
      });
      container.appendChild(parent);
    });
  }

  function renderCitations(cites) {
    const d = document.createElement("details");
    d.className = "sources";
    d.appendChild(el("summary", null, "Sources (" + cites.length + ")"));
    cites.forEach((c) => {
      const item = el("div", "source" + (c.cited_in_answer ? " cited" : ""));
      item.appendChild(el("div", "source-head",
        "[" + c.id + "] " + c.source + (c.page ? ", page " + c.page : "") + (c.section ? " · " + c.section : "")));
      item.appendChild(el("blockquote", null, c.excerpt));
      d.appendChild(item);
    });
    return d;
  }

  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
      showToast("Copied to clipboard.");
    } catch (e) {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      try { document.execCommand("copy"); showToast("Copied to clipboard."); } catch (e2) { showToast("Couldn't copy."); }
      ta.remove();
    }
  }

  // ---------------------------------------------------------------- messages
  function newRow(role, opts) {
    opts = opts || {};
    empty.hidden = true;
    const row = el("div", "msg " + role + (opts.emergency ? " emergency" : "") + (opts.error ? " error" : ""));
    if (role === "bot") row.appendChild(el("div", "avatar"));
    const bubble = el("div", "bubble");
    row.appendChild(bubble);
    chat.appendChild(row);
    return { row, bubble };
  }

  function fillBubble(bubble, role, text, opts) {
    opts = opts || {};
    if (role === "bot") bubble.appendChild(el("div", "who", opts.emergency ? "Urgent safety guidance" : "MedHelp"));
    if (opts.image) {
      const img = el("img", "rx-thumb");
      img.alt = "Prescription photo";
      img.src = opts.image;
      bubble.appendChild(img);
    }
    if (opts.understood) bubble.appendChild(el("div", "understood", "বোঝা প্রশ্ন (I understood): " + opts.understood));
    const body = el("div", "body");
    if (/[\u0980-\u09FF]/.test(text)) body.lang = "bn";  // Bangla answers use the Bangla font and hyphenation rules
    renderRich(body, text);
    bubble.appendChild(body);
    if (opts.citations && opts.citations.length) bubble.appendChild(renderCitations(opts.citations));
    if (opts.lowConfidence) bubble.appendChild(el("div", "tag", "Low match with sources: please verify with a professional"));
    if (role === "bot" && !opts.noTools) {
      const tools = el("div", "bubble-tools");
      const copy = el("button", "mini");
      copy.type = "button";
      copy.title = "Copy answer";
      copy.setAttribute("aria-label", "Copy answer");
      copy.appendChild(icon("copy"));
      copy.addEventListener("click", () => copyText(text));
      tools.appendChild(copy);
      bubble.appendChild(tools);
    }
    bubble.appendChild(el("div", "time", nowLabel()));
  }

  function addMessage(role, text, opts) {
    const { row, bubble } = newRow(role, opts);
    fillBubble(bubble, role, text, opts);
    scrollDown(true);
    return row;
  }

  // "thinking" bubble with stages and an elapsed timer
  function addThinking(stage) {
    empty.hidden = true;
    const row = el("div", "msg bot thinking");
    row.appendChild(el("div", "avatar"));
    const bubble = el("div", "bubble");
    const line = el("div", "row");
    const dots = el("span", "dots");
    for (let i = 0; i < 3; i++) dots.appendChild(document.createElement("i"));
    const label = el("span", null, stage);
    const elapsed = el("span", "elapsed", "0s");
    line.appendChild(dots);
    line.appendChild(label);
    line.appendChild(elapsed);
    bubble.appendChild(line);
    bubble.appendChild(el("div", "shimmer"));
    row.appendChild(bubble);
    row.setAttribute("aria-label", "MedHelp is working on your answer");
    chat.appendChild(row);
    scrollDown(true);
    const t0 = Date.now();
    const timer = setInterval(() => {
      const s = Math.round((Date.now() - t0) / 1000);
      elapsed.textContent = s + "s";
      if (s === 25 && label.dataset.stage === "writing") label.textContent = "Still writing. This model runs on your own computer, so detailed answers can take a minute…";
    }, 1000);
    return {
      row,
      setStage(name) {
        label.dataset.stage = name;
        label.textContent = name === "searching" ? "Searching the medical library…"
          : name === "translating" ? "Translating the answer to Bangla… অনুবাদ হচ্ছে…"
          : "Reading the best passages and writing…";
      },
      remove() { clearInterval(timer); row.remove(); },
    };
  }

  function setBusy(v, stoppable) {
    busy = v;
    form.dataset.busy = String(!!(v && stoppable));
    sendBtn.disabled = v && !stoppable;
    sendBtn.setAttribute("aria-label", v && stoppable ? "Stop" : "Send");
    rxBtn.disabled = v;
    if (v) closeMenu();
  }

  // ---------------------------------------------------------------- chat (streamed)
  async function send(text) {
    text = text.trim();
    if (busy || !text) return;
    addMessage("user", text);
    input.value = "";
    autosize();
    ctrl = new AbortController();
    setBusy(true, true);
    const thinking = addThinking("Searching the medical library…");
    thinking.setStage("searching");
    let draft = null, acc = "", raf = 0, final = null, failed = null;

    const paint = () => {
      raf = 0;
      if (!draft) return;
      draft.body.replaceChildren();
      renderRich(draft.body, acc);
      scrollDown(false);
    };
    function onEvent(ev) {
      if (ev.type === "status") thinking.setStage(ev.stage);
      else if (ev.type === "token") {
        if (!draft) {
          thinking.remove();
          const r = newRow("bot");
          r.bubble.classList.add("streaming");
          r.bubble.appendChild(el("div", "who", "MedHelp"));
          const body = el("div", "body");
          r.bubble.appendChild(body);
          draft = { row: r.row, bubble: r.bubble, body };
        }
        acc += ev.text;
        if (!raf) raf = requestAnimationFrame(paint);
      } else if (ev.type === "result") final = ev;
      else if (ev.type === "error") failed = ev.error;
    }

    try {
      const resp = await fetch("/api/chat/stream", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text }), credentials: "same-origin", signal: ctrl.signal,
      });
      if (resp.status === 429) { showToast("You're sending messages too quickly. Please wait a moment."); return; }
      if (resp.ok && resp.body) {
        const reader = resp.body.getReader(), dec = new TextDecoder();
        let buf = "";
        for (;;) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += dec.decode(value, { stream: true });
          let i;
          while ((i = buf.indexOf("\n")) >= 0) {
            const line = buf.slice(0, i).trim();
            buf = buf.slice(i + 1);
            if (line) { try { onEvent(JSON.parse(line)); } catch (e) { /* ignore a malformed line */ } }
          }
        }
      } else {
        const data = await resp.json().catch(() => ({}));  // validation errors (400/413/415) come as plain JSON
        if (data.answer) final = Object.assign({ type: "result" }, data);
        else failed = data.error || "Something went wrong. Please try again.";
      }
    } catch (e) {
      if (e.name === "AbortError") { failed = null; final = null; showToast("Stopped."); }
      else failed = "Can't reach the server. Check your connection and try again.";
    } finally {
      if (raf) cancelAnimationFrame(raf);
      thinking.remove();
      if (final) {
        const opts = { citations: final.citations, lowConfidence: final.low_confidence, emergency: final.emergency, error: final.status === "error", understood: final.understood };
        if (draft) {
          draft.row.className = "msg bot" + (opts.emergency ? " emergency" : "") + (opts.error ? " error" : "");
          draft.bubble.className = "bubble fresh";
          draft.bubble.replaceChildren();
          fillBubble(draft.bubble, "bot", final.answer, opts);
          scrollDown(true);
        } else addMessage("bot", final.answer, opts);
      } else {
        if (draft) draft.row.remove();  // an unfinished, unvalidated draft is never left on screen
        if (failed) showToast(failed);
      }
      ctrl = null;
      setBusy(false);
      input.focus({ preventScroll: true });
    }
  }

  // ---------------------------------------------------------------- prescription photo
  function closeMenu() { rxMenu.hidden = true; rxBtn.setAttribute("aria-expanded", "false"); }
  rxBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    if (busy) return;
    rxMenu.hidden = !rxMenu.hidden;
    rxBtn.setAttribute("aria-expanded", String(!rxMenu.hidden));
    if (!rxMenu.hidden) $("rxTake").focus();
  });
  document.addEventListener("click", (e) => { if (!rxMenu.hidden && !rxMenu.contains(e.target)) closeMenu(); });
  $("rxTake").addEventListener("click", () => { closeMenu(); openCamera(); });
  $("rxPick").addEventListener("click", () => { closeMenu(); rxFile.click(); });
  $("heroScan").addEventListener("click", () => openCamera());
  rxFile.addEventListener("change", () => { const f = rxFile.files && rxFile.files[0]; rxFile.value = ""; if (f) scanPhoto(f); });
  rxCam.addEventListener("change", () => { const f = rxCam.files && rxCam.files[0]; rxCam.value = ""; if (f) scanPhoto(f); });

  function toBlob(canvas, q) { return new Promise((res) => canvas.toBlob(res, "image/jpeg", q)); }
  function decodeImage(file) {
    if (window.createImageBitmap) {
      return createImageBitmap(file, { imageOrientation: "from-image" }).catch(() => decodeViaTag(file));
    }
    return decodeViaTag(file);
  }
  function decodeViaTag(file) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file), img = new Image();
      img.onload = () => { URL.revokeObjectURL(url); resolve(img); };
      img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("decode")); };
      img.src = url;
    });
  }
  // re-encode as a JPEG no larger than RX_MAX_EDGE px / 5 MB (also drops EXIF/GPS data from phone photos)
  async function prepareImage(file) {
    const bmp = await decodeImage(file);
    const w0 = bmp.width || bmp.naturalWidth, h0 = bmp.height || bmp.naturalHeight;
    const k = Math.min(1, RX_MAX_EDGE / Math.max(w0, h0));
    const c = document.createElement("canvas");
    c.width = Math.max(1, Math.round(w0 * k));
    c.height = Math.max(1, Math.round(h0 * k));
    const ctx = c.getContext("2d");
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.drawImage(bmp, 0, 0, c.width, c.height);
    if (bmp.close) bmp.close();
    let q = 0.92, blob = await toBlob(c, q);
    while (blob && blob.size > RX_MAX_BYTES - 64 * 1024 && q > 0.45) { q -= 0.12; blob = await toBlob(c, q); }
    if (!blob) throw new Error("encode");
    return blob;
  }

  function addCheckbox(list, name, checked, hint) {
    const exists = Array.from(list.querySelectorAll("input")).some((i) => i.value.toLowerCase() === name.toLowerCase());
    if (exists) return;
    const label = el("label", "rx-item");
    const box = document.createElement("input");
    box.type = "checkbox";
    box.value = name;
    box.checked = checked;
    label.appendChild(box);
    label.appendChild(el("span", "rx-name", name));
    if (hint) label.appendChild(el("span", "rx-hint", hint));
    list.appendChild(label);
  }

  function renderScanCard(data) {
    empty.hidden = true;
    const row = el("div", "msg bot");
    row.appendChild(el("div", "avatar"));
    const bubble = el("div", "bubble rx-card");
    bubble.appendChild(el("div", "who", "MedHelp · prescription reader"));
    bubble.appendChild(el("p", null, data.note || ""));
    const list = el("div", "rx-list");
    (data.medicines || []).forEach((m) => {
      let hint = "";
      if (!m.certain) hint = "uncertain, please check";
      else if (m.read_as && m.read_as.toLowerCase() !== m.name.toLowerCase()) hint = "read as “" + m.read_as + "”";
      addCheckbox(list, m.name, !!m.certain, hint);
    });
    bubble.appendChild(list);

    const addRow = el("div", "rx-add");
    const nameInput = document.createElement("input");
    nameInput.type = "text";
    nameInput.maxLength = 40;
    nameInput.placeholder = "Add a medicine name";
    nameInput.setAttribute("aria-label", "Add a medicine name");
    const addBtn = el("button", "btn btn-ghost", "Add");
    addBtn.type = "button";
    const go = el("button", "btn btn-primary rx-go", "Show what my sources say");
    go.type = "button";
    const selected = () => Array.from(list.querySelectorAll("input:checked")).map((i) => i.value);
    const refresh = () => { go.disabled = selected().length === 0; };
    function addTyped() {
      const v = nameInput.value.trim();
      if (!v) return;
      if (list.children.length >= RX_MAX_NAMES) { showToast("You can look up up to " + RX_MAX_NAMES + " medicines at a time."); return; }
      addCheckbox(list, v, true, "typed by you");
      nameInput.value = "";
      refresh();
    }
    addBtn.addEventListener("click", addTyped);
    nameInput.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); addTyped(); } });
    list.addEventListener("change", refresh);
    addRow.appendChild(nameInput);
    addRow.appendChild(addBtn);
    bubble.appendChild(addRow);
    bubble.appendChild(go);
    refresh();

    go.addEventListener("click", async () => {
      const names = selected();
      if (!names.length || busy) return;
      go.disabled = true;
      setBusy(true, false);
      const thinking = addThinking("Looking each medicine up in the sources…");
      try {
        const resp = await fetch("/api/prescription/explain", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ medicines: names }), credentials: "same-origin",
        });
        thinking.remove();
        const out = await resp.json().catch(() => ({}));
        if (!resp.ok) { showToast(out.error || "Something went wrong. Please try again."); refresh(); return; }
        addMessage("bot", out.answer, { citations: out.citations });
      } catch (e) {
        thinking.remove();
        showToast("Can't reach the server. Check your connection and try again.");
        refresh();
      } finally {
        setBusy(false);
      }
    });

    bubble.appendChild(el("div", "time", nowLabel()));
    row.appendChild(bubble);
    chat.appendChild(row);
    scrollDown(true);
  }

  async function scanPhoto(file) {
    if (busy) return;
    if (!/^image\//.test(file.type || "image/")) { showToast("Please choose a photo (JPEG, PNG or WebP)."); return; }
    setBusy(true, false);
    let blob;
    try { blob = await prepareImage(file); }
    catch (e) { setBusy(false); showToast("I couldn't open that image. Please use a JPEG or PNG photo."); return; }
    const thumb = URL.createObjectURL(blob);
    addMessage("user", "Prescription photo sent (it is not saved).", { image: thumb });
    const thinking = addThinking("Reading the printed text on your photo…");
    try {
      const fd = new FormData();
      fd.append("image", blob, "prescription.jpg");
      const resp = await fetch("/api/prescription/scan", { method: "POST", body: fd, credentials: "same-origin" });
      thinking.remove();
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) { addMessage("bot", data.error || "I couldn't read that photo.", { error: true, noTools: true }); return; }
      renderScanCard(data);
    } catch (e) {
      thinking.remove();
      showToast("Can't reach the server. Check your connection and try again.");
    } finally {
      setBusy(false);
    }
  }

  // ---------------------------------------------------------------- live camera
  const camEl = $("camera"), camVideo = $("camVideo"), camShot = $("camShot"), camMsg = $("camMsg");
  const camSnap = $("camSnap"), camLive = $("camLive"), camReview = $("camReview"), camFlash = $("camFlash");
  const cam = { stream: null, facing: "environment", blob: null, shotUrl: null, lastFocus: null };

  function stopStream() {
    if (cam.stream) cam.stream.getTracks().forEach((t) => t.stop());
    cam.stream = null;
    camVideo.srcObject = null;
  }
  function camMessage(text) { camMsg.textContent = text; camMsg.hidden = !text; }
  function resetReview() {
    camEl.classList.remove("reviewing");
    camShot.hidden = true;
    camVideo.hidden = false;
    camLive.hidden = false;
    camReview.hidden = true;
    if (cam.shotUrl) { URL.revokeObjectURL(cam.shotUrl); cam.shotUrl = null; }
    cam.blob = null;
  }
  async function startStream() {
    stopStream();
    camMessage("");
    camSnap.disabled = true;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: cam.facing }, width: { ideal: 1920 }, height: { ideal: 1440 } }, audio: false,
      });
      if (camEl.hidden) { stream.getTracks().forEach((t) => t.stop()); return; }  // closed while the permission prompt was open
      cam.stream = stream;
      camVideo.srcObject = stream;
      camVideo.classList.toggle("mirror", cam.facing === "user");
      await camVideo.play().catch(() => {});
      camSnap.disabled = false;
    } catch (e) {
      const why = e && e.name;
      if (why === "NotAllowedError" || why === "SecurityError") camMessage("Camera access is blocked. Allow the camera for this site in your browser settings, or choose a photo from the gallery.");
      else if (why === "NotFoundError" || why === "OverconstrainedError") camMessage("No camera was found on this device. Choose a photo from the gallery instead.");
      else if (why === "NotReadableError") camMessage("The camera is being used by another app. Close it and try again.");
      else camMessage("The camera couldn't be started. Choose a photo from the gallery instead.");
    }
  }
  function openCamera() {
    if (busy) return;
    // getUserMedia needs HTTPS or localhost. Elsewhere (e.g. a phone opening http://192.168...) use the phone's own camera app.
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || !window.isSecureContext) { rxCam.click(); return; }
    cam.lastFocus = document.activeElement;
    camEl.hidden = false;
    resetReview();
    startStream();
    camSnap.focus();
  }
  function closeCamera() {
    camEl.hidden = true;
    stopStream();
    resetReview();
    if (cam.lastFocus && cam.lastFocus.focus) cam.lastFocus.focus();
  }
  async function snap() {
    if (!cam.stream || !camVideo.videoWidth) return;
    const w0 = camVideo.videoWidth, h0 = camVideo.videoHeight, k = Math.min(1, RX_MAX_EDGE / Math.max(w0, h0));
    const c = document.createElement("canvas");
    c.width = Math.round(w0 * k);
    c.height = Math.round(h0 * k);
    const ctx = c.getContext("2d");
    if (cam.facing === "user") { ctx.translate(c.width, 0); ctx.scale(-1, 1); }
    ctx.drawImage(camVideo, 0, 0, c.width, c.height);
    let q = 0.92, blob = await toBlob(c, q);
    while (blob && blob.size > RX_MAX_BYTES - 64 * 1024 && q > 0.45) { q -= 0.12; blob = await toBlob(c, q); }
    if (!blob) { camMessage("Couldn't capture the photo. Please try again."); return; }
    camFlash.classList.remove("go");
    void camFlash.offsetWidth;
    camFlash.classList.add("go");
    cam.blob = blob;
    cam.shotUrl = URL.createObjectURL(blob);
    camShot.src = cam.shotUrl;
    camShot.hidden = false;
    camVideo.hidden = true;
    camEl.classList.add("reviewing");
    camLive.hidden = true;
    camReview.hidden = false;
    $("camUse").focus();
  }
  camSnap.addEventListener("click", snap);
  $("camClose").addEventListener("click", closeCamera);
  $("camRetake").addEventListener("click", () => { resetReview(); startStream(); camSnap.focus(); });
  $("camFlip").addEventListener("click", () => { cam.facing = cam.facing === "environment" ? "user" : "environment"; startStream(); });
  $("camGallery").addEventListener("click", () => { closeCamera(); rxFile.click(); });
  $("camUse").addEventListener("click", () => {
    const blob = cam.blob;
    closeCamera();
    if (blob) scanPhoto(new File([blob], "prescription.jpg", { type: "image/jpeg" }));
  });
  camEl.addEventListener("click", (e) => { if (e.target === camEl) closeCamera(); });
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    if (!camEl.hidden) closeCamera();
    else if (!rxMenu.hidden) { closeMenu(); rxBtn.focus(); }
  });
  window.addEventListener("pagehide", stopStream);

  // ---------------------------------------------------------------- wiring
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    if (busy) { if (ctrl) ctrl.abort(); return; }  // the send button doubles as a stop button while an answer is streaming
    send(input.value);
  });
  input.addEventListener("input", autosize);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); if (!busy) form.requestSubmit(); }
  });
  document.querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => send(c.textContent)));
  document.querySelectorAll("[data-ask]").forEach((c) => c.addEventListener("click", () => send(c.getAttribute("data-ask"))));

  $("emergencyBtn").addEventListener("click", (e) => {
    const p = $("emergencyPanel");
    p.hidden = !p.hidden;
    e.currentTarget.setAttribute("aria-expanded", String(!p.hidden));
  });

  $("clearBtn").addEventListener("click", async () => {
    if (!confirm("Delete this conversation?")) return;
    if (ctrl) ctrl.abort();
    try { await fetch("/api/clear", { method: "POST", credentials: "same-origin" }); } catch (e) { /* ignore */ }
    chat.querySelectorAll(".msg").forEach((n) => n.remove());
    empty.hidden = false;
  });

  // restore this session's conversation (if memory is enabled and not expired)
  fetch("/api/history", { credentials: "same-origin" })
    .then((r) => r.json())
    .then((d) => (d.history || []).forEach((t) => addMessage(t.role === "user" ? "user" : "bot", t.content, { noTools: false })))
    .catch(() => {});
})();
