/* =========================================================
   Lumina — app orchestration (vanilla JS)
   intake → stage → analyse (FGAesQ neural + classical) → rank
   ========================================================= */

(() => {
  "use strict";

  // ---------- tiny DOM helpers ----------
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const el = (tag, cls, html) => { const n = document.createElement(tag); if (cls) n.className = cls; if (html != null) n.innerHTML = html; return n; };

  // ---------- shared SVG gradient defs (for rings & radar) ----------
  (function injectDefs() {
    const svg = el("div", null,
      `<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
        <linearGradient id="ringGrad" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#7c6cff"/>
          <stop offset="55%" stop-color="#19d3da"/>
          <stop offset="100%" stop-color="#ff5c8a"/>
        </linearGradient>
        <linearGradient id="distGrad" x1="0" y1="1" x2="0" y2="0">
          <stop offset="0%" stop-color="#7c6cff"/>
          <stop offset="100%" stop-color="#19d3da"/>
        </linearGradient>
      </defs></svg>`);
    document.body.appendChild(svg.firstChild);
  })();

  // ---------- state ----------
  let items = [];          // { id, file, url, idx }
  let results = [];        // analysed + ranked
  let sortMode = "rank";
  let analysing = false;
  let nextId = 1;
  let neuralMode = false;  // true when results came from FGAesQ
  const MAX = 400;

  // ---------- elements ----------
  const dropzone = $("#dropzone");
  const fileInput = $("#file-input");
  const dirInput = $("#dir-input");
  const workspace = $("#workspace");
  const stageGrid = $("#stage-grid");
  const stageCount = $("#stage-count");
  const results_ = $("#results");
  const winnerEl = $("#winner");
  const rankGrid = $("#rank-grid");
  const analyzingEl = $("#analyzing");
  const progressArc = $("#progress-arc");
  const progressNum = $("#progress-num");
  const analyzingLabel = $("#analyzing-label");
  const analyzingSub = $("#analyzing-sub");

  const ARC_C = 2 * Math.PI * 52; // ring radius 52
  progressArc.style.strokeDasharray = ARC_C;
  progressArc.style.strokeDashoffset = ARC_C;

  // ---------- toast ----------
  const toastEl = $("#toast");
  let toastT;
  function toast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.add("is-show");
    clearTimeout(toastT);
    toastT = setTimeout(() => toastEl.classList.remove("is-show"), 2600);
  }

  /* =========================================================
     FGAesQ neural engine — status wiring
     ========================================================= */
  const enginePill = $("#engine-pill");
  const enginePillText = $("#engine-pill-text");
  const dock = $("#model-dock");
  const dockBar = $("#model-dock-bar");
  const dockPct = $("#model-dock-pct");
  const dockState = $("#model-dock-state");

  function fmtBackend(b) { return b === "webgpu" ? "WebGPU" : b === "wasm" ? "WASM" : ""; }

  FGAesQEngine.onStatus((s) => {
    // nav pill
    enginePill.dataset.state = s.state;
    if (s.state === "loading") {
      enginePillText.textContent = s.pct < 1
        ? `FGAesQ · loading ${Math.round(s.pct * 100)}%`
        : "FGAesQ · compiling…";
    } else if (s.state === "ready") {
      enginePillText.textContent = `FGAesQ · ${fmtBackend(s.backend)}`;
    } else if (s.state === "failed") {
      enginePillText.textContent = "Classical mode";
      enginePill.title = `FGAesQ unavailable — ${s.reason}. Using the classical signal engine.`;
    } else {
      enginePillText.textContent = "FGAesQ";
    }
    // dock
    if (s.state === "loading") {
      dock.hidden = false;
      const pct = Math.round(s.pct * 100);
      dockBar.style.transform = `scaleX(${s.pct})`;
      if (s.pct < 1) {
        dockPct.textContent = `${pct}%`;
        dockState.textContent = `Downloading weights · ${(173 * s.pct).toFixed(0)} / 173 MB`;
      } else {
        dockPct.textContent = "";
        dockState.textContent = "Compiling kernels…";
      }
    } else if (s.state === "ready") {
      dockBar.style.transform = "scaleX(1)";
      dockPct.textContent = "";
      dockState.textContent = `Ready on ${fmtBackend(s.backend)} · cached for next visit`;
      dock.classList.add("is-done");
      setTimeout(() => { dock.hidden = true; }, 2600);
    } else if (s.state === "failed") {
      dock.classList.add("is-fail");
      dockPct.textContent = "";
      dockState.textContent = "Neural engine unavailable — classical fallback active";
      setTimeout(() => { dock.hidden = true; }, 4200);
    }
  });

  // Start fetching the model once the page has painted (cached after the
  // first visit) — kicking it off immediately janks the hero reveal.
  const startEngine = () => {
    if ("requestIdleCallback" in window) requestIdleCallback(() => FGAesQEngine.load(), { timeout: 1500 });
    else setTimeout(() => FGAesQEngine.load(), 600);
  };
  if (document.readyState === "complete") startEngine();
  else window.addEventListener("load", startEngine, { once: true });

  // ---------- intake ----------
  const IMG_RE = /^image\//i;
  function acceptFiles(fileList) {
    const incoming = [...fileList].filter((f) => IMG_RE.test(f.type) || /\.(jpe?g|png|webp|gif|bmp|avif|heic|heif)$/i.test(f.name));
    if (!incoming.length) { toast("No images found in that selection."); return; }

    let added = 0;
    for (const f of incoming) {
      if (items.length >= MAX) { toast(`Reached the ${MAX}-photo limit.`); break; }
      items.push({ id: nextId++, file: f, url: URL.createObjectURL(f), idx: items.length });
      added++;
    }
    if (added) {
      renderStage();
      showWorkspace();
      toast(`${added} photo${added > 1 ? "s" : ""} added · ${items.length} in series`);
    }
  }

  function showWorkspace() {
    if (workspace.hidden) {
      workspace.hidden = false;
      requestAnimationFrame(() => workspace.scrollIntoView({ behavior: "smooth", block: "start" }));
    }
  }

  function renderStage() {
    stageGrid.innerHTML = "";
    items.forEach((it) => {
      const cell = el("div", "stage-cell");
      const img = el("img");
      img.loading = "lazy";
      img.src = it.url;
      img.alt = it.file.name;
      const rm = el("button", "stage-cell__rm", "✕");
      rm.setAttribute("aria-label", `Remove ${it.file.name}`);
      rm.addEventListener("click", (e) => { e.stopPropagation(); removeItem(it.id); });
      cell.append(img, rm);
      stageGrid.appendChild(cell);
    });
    stageCount.textContent = `${items.length} photo${items.length === 1 ? "" : "s"} ready`;
    $("#btn-analyze").disabled = items.length < 1;
  }

  function removeItem(id) {
    const i = items.findIndex((x) => x.id === id);
    if (i < 0) return;
    URL.revokeObjectURL(items[i].url);
    items.splice(i, 1);
    items.forEach((it, k) => (it.idx = k));
    renderStage();
    if (!items.length) workspace.hidden = false; // keep panel; just empty
  }

  function clearAll() {
    items.forEach((it) => URL.revokeObjectURL(it.url));
    items = [];
    results = [];
    renderStage();
    workspace.hidden = true;
    results_.hidden = true;
    document.documentElement.scrollTo({ top: 0, behavior: "smooth" });
  }

  // ---------- file pickers ----------
  $("#btn-files").addEventListener("click", (e) => { e.stopPropagation(); fileInput.click(); });
  $("#btn-folder").addEventListener("click", (e) => { e.stopPropagation(); dirInput.click(); });
  $("#btn-add-more").addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } });
  fileInput.addEventListener("change", (e) => { acceptFiles(e.target.files); fileInput.value = ""; });
  dirInput.addEventListener("change", (e) => { acceptFiles(e.target.files); dirInput.value = ""; });

  // ---------- drag & drop ----------
  let dragDepth = 0;
  ["dragenter", "dragover"].forEach((ev) =>
    window.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add("is-drag"); if (ev === "dragenter") dragDepth++; }));
  window.addEventListener("dragleave", (e) => { e.preventDefault(); if (--dragDepth <= 0) { dragDepth = 0; dropzone.classList.remove("is-drag"); } });
  window.addEventListener("drop", (e) => {
    e.preventDefault(); dragDepth = 0; dropzone.classList.remove("is-drag");
    const dt = e.dataTransfer;
    if (dt && dt.files && dt.files.length) acceptFiles(dt.files);
  });

  // ---------- demo series ----------
  const DEMO = ["demo_1_golden_hour", "demo_2_missed_focus", "demo_3_underexposed",
                "demo_4_washed_out", "demo_5_noisy", "demo_6_blown_out"];
  async function loadDemo() {
    toast("Loading the sample series…");
    try {
      const files = await Promise.all(DEMO.map(async (n) => {
        const blob = await (await fetch(`assets/demo/${n}.png`)).blob();
        return new File([blob], `${n}.png`, { type: "image/png" });
      }));
      acceptFiles(files);
    } catch (e) {
      toast("Couldn't load the sample series.");
    }
  }
  $("#btn-demo").addEventListener("click", (e) => { e.stopPropagation(); loadDemo(); });
  // ?demo auto-runs the sample series (also used by automated verification)
  if (new URLSearchParams(location.search).has("demo")) {
    (async () => { await loadDemo(); runAnalysis(); })();
  }

  // ---------- buttons ----------
  $("#btn-clear").addEventListener("click", clearAll);
  $("#btn-restart").addEventListener("click", clearAll);
  $("#nav-cta").addEventListener("click", () => $("#dropzone").scrollIntoView({ behavior: "smooth", block: "center" }));
  $("#btn-analyze").addEventListener("click", runAnalysis);

  /* =========================================================
     Analysis flow
     ========================================================= */
  async function runAnalysis() {
    if (analysing || !items.length) return;
    analysing = true;
    analyzingEl.hidden = false;
    setProgress(0, items.length, "Warming up…", "");

    // If the neural engine is still downloading, wait for it here (with live %)
    let engine = FGAesQEngine.status();
    if (engine.state === "idle" || engine.state === "loading") {
      const un = FGAesQEngine.onStatus((s) => {
        if (s.state === "loading") {
          setProgress(s.pct * 0.999, 1,
            s.pct < 1 ? "Downloading the FGAesQ engine…" : "Compiling neural kernels…",
            s.pct < 1 ? `${(173 * s.pct).toFixed(0)} of 173 MB · one-time download` : "This takes a moment on first run");
        }
      });
      engine = await FGAesQEngine.load();
      un();
    }
    neuralMode = engine.state === "ready";

    try {
      results = neuralMode
        ? await rankSeriesNeural(items, (d, t, l, s) => setProgress(d, t, l, s))
        : await AestheticEngine.rankSeries(items, (d, t, l) => setProgress(d, t, l, "Classical signal engine"));
    } catch (e) {
      console.error(e);
      toast("Something went wrong while analysing.");
      analysing = false;
      analyzingEl.hidden = true;
      return;
    }

    const failed = results.filter((r) => !r.ok).length;
    analysing = false;
    // brief hold so the ring can reach 100%
    setTimeout(() => {
      analyzingEl.hidden = true;
      renderResults();
      results_.hidden = false;
      requestAnimationFrame(() => results_.scrollIntoView({ behavior: "smooth", block: "start" }));
      if (failed) toast(`${failed} image${failed > 1 ? "s" : ""} couldn't be decoded and were skipped.`);
    }, 420);
  }

  /**
   * Neural ranking: FGAesQ score (1–10) decides the order; the classical
   * engine still measures the five explainable dimensions per photo.
   */
  async function rankSeriesNeural(list, onProgress) {
    const backend = fmtBackend(FGAesQEngine.status().backend);
    const out = [];
    for (let i = 0; i < list.length; i++) {
      const it = list[i];
      try {
        const fg = await FGAesQEngine.score(it.file);
        let classical = null;
        try { classical = await AestheticEngine.analyseFile(it.file); } catch (e) { /* dims optional */ }
        out.push({
          ...it, ok: true, fg,
          overall: ((fg.score - 1) / 9) * 100,          // 0–100 for ring fills
          scores: classical ? classical.scores : null,
          raw: classical ? classical.raw : {},
        });
      } catch (e) {
        console.warn("[FGAesQ] scoring failed for", it.file.name, e);
        out.push({ ...it, ok: false, overall: 0, fg: null, scores: null, raw: {}, error: String(e) });
      }
      onProgress(i + 1, list.length,
        `FGAesQ studying photo ${i + 1} of ${list.length}…`,
        `Neural inference on ${backend} · fully on-device`);
      await new Promise((r) => setTimeout(r, 0)); // let the UI paint
    }

    // comparative pass: relative position within the series (FG-IAA spirit)
    const valid = out.filter((o) => o.ok);
    if (valid.length > 1) {
      const vals = valid.map((o) => o.fg.score);
      const lo = Math.min(...vals), hi = Math.max(...vals);
      const span = hi - lo || 1;
      valid.forEach((o) => { o.relative = (o.fg.score - lo) / span; });
    } else {
      valid.forEach((o) => { o.relative = 1; });
    }

    out.sort((a, b) => (b.ok ? b.fg.score : -1) - (a.ok ? a.fg.score : -1));
    out.forEach((o, i) => { o.rank = i + 1; });
    return out;
  }

  function setProgress(done, total, label, sub) {
    const pct = total ? done / total : 0;
    progressArc.style.strokeDashoffset = ARC_C * (1 - pct);
    progressNum.textContent = Math.round(pct * 100);
    if (label) analyzingLabel.textContent = label;
    if (sub != null && analyzingSub) analyzingSub.textContent = sub;
  }

  /* =========================================================
     Results rendering
     ========================================================= */
  const DIMS = AestheticEngine.DIMENSIONS;

  const fmtScore = (r) => (neuralMode && r.fg ? r.fg.score.toFixed(2) : Math.round(r.overall));
  let currentWinnerIndex = 0;

  function renderResults() {
    const valid = results.filter((r) => r.ok);
    if (!valid.length) { toast("No images could be analysed."); return; }
    $("#results-engine").textContent = neuralMode
      ? `Ranked by FGAesQ (CVPR 2026) running on ${fmtBackend(FGAesQEngine.status().backend)} — in this browser`
      : "Ranked by the classical signal engine (neural engine unavailable)";
    
    currentWinnerIndex = 0;
    renderWinner(valid[currentWinnerIndex], valid);
    renderRankGrid();
  }

  function verdictFor(r) {
    if (!r.scores) return "";
    const s = r.scores;
    const sorted = DIMS.map((d) => ({ ...d, v: s[d.key] })).sort((a, b) => b.v - a.v);
    const top = sorted[0], second = sorted[1];
    const phrase = {
      sharpness: "tack-sharp focus",
      composition: "a beautifully balanced composition",
      exposure: "perfectly judged light",
      contrast: "rich, punchy contrast",
      colour: "vivid, lively colour",
    };
    return `Strongest signals: ${phrase[top.key]} and ${phrase[second.key]}.`;
  }

  /** 10-bin score distribution histogram for the uploaded batch with dynamic range. */
  function distHTML(valid, currentResult) {
    if (!valid || valid.length < 2) return "";
    
    const scores = valid.map(r => neuralMode && r.fg ? r.fg.score : (r.overall / 10));
    let minScore = Math.min(...scores);
    let maxScore = Math.max(...scores);
    
    if (maxScore === minScore) {
      minScore = Math.max(0, minScore - 0.5);
      maxScore = Math.min(10, maxScore + 0.5);
    }
    
    let lowerBound = Math.max(0, Math.floor(minScore * 2) / 2);
    let upperBound = Math.min(10, Math.ceil(maxScore * 2) / 2);
    
    if (upperBound - lowerBound < 1) {
      lowerBound = Math.max(0, lowerBound - 0.5);
      upperBound = Math.min(10, upperBound + 0.5);
    }
    
    const numBins = 10;
    const binWidth = (upperBound - lowerBound) / numBins;
    
    const counts = new Array(numBins).fill(0);
    scores.forEach(s => {
      let bin = Math.floor((s - lowerBound) / binWidth);
      if (bin < 0) bin = 0;
      if (bin >= numBins) bin = numBins - 1;
      counts[bin]++;
    });

    // Find the bin of the current image
    let currentBin = -1;
    if (currentResult) {
      const curScore = neuralMode && currentResult.fg ? currentResult.fg.score : (currentResult.overall / 10);
      currentBin = Math.floor((curScore - lowerBound) / binWidth);
      if (currentBin < 0) currentBin = 0;
      if (currentBin >= numBins) currentBin = numBins - 1;
    }

    const maxCount = Math.max(...counts, 1);
    const bars = counts.map((count, i) => {
      const hpct = count === 0 ? 0 : Math.max(3, Math.round((count / maxCount) * 100));
      const isPeak = i === currentBin; // Highlight the bin containing the current image
      const binStart = (lowerBound + i * binWidth).toFixed(1);
      const binEnd = (lowerBound + (i + 1) * binWidth).toFixed(1);
      
      const tickLabel = binStart;
      
      return `<div class="dist__col" title="${count} photo${count === 1 ? '' : 's'} in range ${binStart} - ${binEnd}">
        <i class="dist__bar ${isPeak ? "is-peak" : ""}" style="height:${hpct}%"></i>
        <span class="dist__tick" style="font-size: 0.85em; opacity: 0.85">${tickLabel}</span>
      </div>`;
    }).join("");
    
    const avgScore = scores.reduce((sum, val) => sum + val, 0) / scores.length;

    return `<div class="dist" role="img" aria-label="Batch score distribution">
      <div class="dist__head"><span>Batch distribution</span><span class="dist__mu">μ = ${avgScore.toFixed(2)}</span></div>
      <div class="dist__plot">${bars}</div>
    </div>`;
  }

  function renderWinner(r, valid) {
    const lead = valid[1] && r.fg && valid[1].fg
      ? r.fg.score - valid[1].fg.score
      : valid[1] ? (r.overall - valid[1].overall) / 10 : 0;
    const scoreMain = neuralMode && r.fg ? r.fg.score.toFixed(2) : Math.round(r.overall);
    const scoreUnit = neuralMode ? "/ 10" : "/ 100";
    
    const isWinner = r.rank === 1;
    let badgeText = "";
    let showBadge = false;
    
    if (isWinner) {
      badgeText = "✦ Best shot";
      showBadge = true;
    } else {
      const pct = (r.rank / valid.length) * 100;
      if (pct <= 1 && valid.length >= 100) badgeText = "Top 1%";
      else if (pct <= 10 && valid.length >= 10) badgeText = "Top 10%";
      else if (pct <= 25 && valid.length >= 4) badgeText = "Top 25%";
      else if (pct <= 50 && valid.length >= 2) badgeText = "Top 50%";
      
      if (badgeText) showBadge = true;
    }
    
    const verdictText = isWinner ? "A clear winner" : `Rank #${r.rank}`;
    
    const navButtons = valid.length > 1 ? `
      <button class="winner__nav winner__nav--prev" aria-label="Previous image">‹</button>
      <button class="winner__nav winner__nav--next" aria-label="Next image">›</button>
    ` : "";

    winnerEl.innerHTML = `
      <div class="winner__media">
        ${showBadge ? `<span class="winner__badge ${!isWinner ? 'winner__badge--alt' : ''}">${badgeText}</span>` : ""}
        <img src="${r.url}" alt="${escapeAttr(r.file.name)}" />
        ${navButtons}
      </div>
      <div class="winner__info">
        <div class="winner__top">
          <div class="ring ring--big">
            <svg viewBox="0 0 120 120">
              <circle class="ring__track" cx="60" cy="60" r="52"></circle>
              <circle class="ring__value" cx="60" cy="60" r="52" id="winner-arc"></circle>
            </svg>
            <div class="ring__center"><span class="ring__num ring__num--fine" id="winner-num">0</span><span class="ring__pct">${scoreUnit}</span></div>
          </div>
          <div class="winner__score">
            <p class="winner__verdict">${verdictText}</p>
            <p class="winner__why">${valid.length > 1
              ? (isWinner ? `Ahead by ${neuralMode ? lead.toFixed(2) + " pts on the FGAesQ scale" : lead.toFixed(1) + " pts"} · ` : "") + `${valid.length} photos compared`
              : "Single photo analysed"}</p>
            ${neuralMode ? `<span class="engine-tag" title="Scored by the FGAesQ neural network, running in this browser">⚡ FGAesQ neural score</span>` : ""}
          </div>
        </div>
        ${distHTML(results.filter(x => x.ok), r)}
        <p class="winner__why">${verdictFor(r)}</p>
        ${r.scores ? radarSVG(r.scores) : ""}
        <div class="metrics" id="winner-metrics"></div>
        <p class="winner__file">${escapeHTML(r.file.name)}</p>
      </div>`;

    // wire up nav buttons
    const prevBtn = winnerEl.querySelector(".winner__nav--prev");
    const nextBtn = winnerEl.querySelector(".winner__nav--next");
    if (prevBtn) {
      prevBtn.onclick = () => {
        currentWinnerIndex = (currentWinnerIndex - 1 + valid.length) % valid.length;
        renderWinner(valid[currentWinnerIndex], valid);
      };
      nextBtn.onclick = () => {
        currentWinnerIndex = (currentWinnerIndex + 1) % valid.length;
        renderWinner(valid[currentWinnerIndex], valid);
      };
    }

    // animate ring + number
    const arc = $("#winner-arc");
    arc.style.strokeDasharray = ARC_C;
    arc.style.strokeDashoffset = ARC_C;
    arc.getBoundingClientRect(); // flush so the transition animates
    setTimeout(() => { arc.style.strokeDashoffset = ARC_C * (1 - r.overall / 100); }, 30);
    if (neuralMode && r.fg) countUp($("#winner-num"), r.fg.score, 900, 2);
    else countUp($("#winner-num"), r.overall);

    // metric bars (classical explainability)
    const mWrap = $("#winner-metrics");
    if (r.scores) {
      DIMS.forEach((d, i) => {
        const v = Math.round(r.scores[d.key]);
        const row = el("div", "metric",
          `<span class="metric__name">${d.label}</span>
           <div class="metric__bar"><span class="metric__fill"></span></div>
           <span class="metric__val">${v}</span>`);
        mWrap.appendChild(row);
        const fill = row.querySelector(".metric__fill");
        setTimeout(() => { fill.style.transform = `scaleX(${v / 100})`; }, 120 + i * 70);
      });
    }
  }

  function radarSVG(scores) {
    const N = DIMS.length, R = 74, cx = 100, cy = 96;
    const pt = (i, rad) => {
      const ang = -Math.PI / 2 + (i / N) * Math.PI * 2;
      return [cx + Math.cos(ang) * rad, cy + Math.sin(ang) * rad];
    };
    let rings = "";
    [0.25, 0.5, 0.75, 1].forEach((f) => {
      const p = DIMS.map((_, i) => pt(i, R * f).map((n) => n.toFixed(1)).join(",")).join(" ");
      rings += `<polygon class="radar__grid" points="${p}"/>`;
    });
    let axes = "", labels = "";
    DIMS.forEach((d, i) => {
      const [x, y] = pt(i, R);
      axes += `<line class="radar__axis" x1="${cx}" y1="${cy}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}"/>`;
      const [lx, ly] = pt(i, R + 12);
      const anchor = Math.abs(lx - cx) < 6 ? "middle" : lx > cx ? "start" : "end";
      labels += `<text x="${lx.toFixed(1)}" y="${(ly + 3).toFixed(1)}" text-anchor="${anchor}">${d.label}</text>`;
    });
    const poly = DIMS.map((d, i) => pt(i, R * (scores[d.key] / 100)).map((n) => n.toFixed(1)).join(",")).join(" ");
    return `<svg class="radar" viewBox="-34 -6 288 212" aria-hidden="true">
      ${rings}${axes}
      <polygon class="radar__poly" points="${poly}"/>
      ${labels}
    </svg>`;
  }

  function renderRankGrid() {
    const list = sortMode === "rank"
      ? results.filter((r) => r.ok).slice().sort((a, b) => a.rank - b.rank)
      : results.slice().sort((a, b) => a.idx - b.idx);

    rankGrid.innerHTML = "";
    list.forEach((r, i) => {
      const card = el("article", "card");
      card.style.animationDelay = `${Math.min(i * 35, 500)}ms`;
      const ok = r.ok;
      const rankBadge = ok ? `<span class="card__rank ${r.rank === 1 ? "is-top" : ""}">${r.rank === 1 ? "✦ #1" : "#" + r.rank}</span>` : `<span class="card__rank">—</span>`;
      const mini = ok && r.scores ? DIMS.map((d) => `<i style="height:${Math.max(3, Math.round(r.scores[d.key] / 100 * 22))}px"></i>`).join("") : "";
      card.innerHTML = `
        <div class="card__media">
          ${rankBadge}
          <img src="${r.url}" alt="${escapeAttr(r.file.name)}" loading="lazy"/>
        </div>
        <div class="card__foot">
          <span class="card__score">${ok ? fmtScore(r) : "·"}</span>
          <span class="card__mini" aria-hidden="true">${mini}</span>
        </div>`;
      if (ok) card.addEventListener("click", () => openModal(r));
      rankGrid.appendChild(card);
    });
  }

  // sort toggle
  $$(".seg__btn").forEach((b) =>
    b.addEventListener("click", () => {
      $$(".seg__btn").forEach((x) => x.classList.remove("is-active"));
      b.classList.add("is-active");
      sortMode = b.dataset.sort;
      renderRankGrid();
    }));

  // ---------- modal ----------
  const modal = $("#modal");
  const modalBody = $("#modal-body");
  function openModal(r) {
    const valid = results.filter((x) => x.ok);
    let deltaLine;
    if (neuralMode && r.fg) {
      const avg = valid.reduce((a, b) => a + b.fg.score, 0) / valid.length;
      const d = r.fg.score - avg;
      deltaLine = `${d >= 0 ? "+" : ""}${d.toFixed(2)} vs series average`;
    } else {
      const avg = valid.reduce((a, b) => a + b.overall, 0) / valid.length;
      const d = r.overall - avg;
      deltaLine = `${d >= 0 ? "+" : ""}${d.toFixed(1)} vs series average`;
    }
    modalBody.innerHTML = `
      <div class="modal__media"><img src="${r.url}" alt="${escapeAttr(r.file.name)}"/></div>
      <div>
        <p class="eyebrow">Rank #${r.rank} of ${valid.length}</p>
        <h3 class="modal__title">${fmtScore(r)} <span class="modal__unit">${neuralMode ? "/ 10 · FGAesQ neural score" : "/ 100"}</span></h3>
        <p class="winner__why" style="margin:.2rem 0 1rem">${deltaLine}${verdictFor(r) ? " · " + verdictFor(r) : ""}</p>
        ${distHTML(results.filter(x => x.ok), r)}
        ${r.scores ? radarSVG(r.scores) : ""}
        ${r.scores ? `<div class="metrics" style="margin-top:1rem">${
          DIMS.map((d) => {
            const v = Math.round(r.scores[d.key]);
            return `<div class="metric"><span class="metric__name">${d.label}</span>
              <div class="metric__bar"><span class="metric__fill" style="transform:scaleX(${v/100})"></span></div>
              <span class="metric__val">${v}</span></div>`;
          }).join("")
        }</div>` : ""}
        <p class="winner__file" style="margin-top:1rem">${escapeHTML(r.file.name)} · ${(r.file.size/1024).toFixed(0)} KB${r.fg ? ` · inference ${(r.fg.ms/1000).toFixed(1)}s · ${r.fg.grid[0]}×${r.fg.grid[1]} token grid` : ""}</p>
      </div>`;
    modal.hidden = false;
    document.body.style.overflow = "hidden";
  }
  function closeModal() { modal.hidden = true; document.body.style.overflow = ""; }
  $$("[data-close]").forEach((n) => n.addEventListener("click", closeModal));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !modal.hidden) closeModal(); });

  // ---------- utilities ----------
  function countUp(node, to, dur = 900, decimals = 0) {
    const start = performance.now();
    const from = 0;
    const fmt = (v) => (decimals ? v.toFixed(decimals) : String(Math.round(v)));
    let finished = false;
    function step(now) {
      const t = Math.min(1, (now - start) / dur);
      const e = 1 - Math.pow(1 - t, 3); // easeOutCubic
      node.textContent = fmt(from + (to - from) * e);
      if (t < 1) requestAnimationFrame(step); else finished = true;
    }
    requestAnimationFrame(step);
    // rAF is throttled to zero in background tabs — guarantee the final value
    setTimeout(() => { if (!finished) node.textContent = fmt(to); }, dur + 150);
  }
  function escapeHTML(s) { return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
  function escapeAttr(s) { return escapeHTML(s); }

  // ---------- nav stuck + reveal on scroll ----------
  const nav = $("#nav");
  const onScroll = () => nav.classList.toggle("is-stuck", window.scrollY > 24);
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  const io = new IntersectionObserver((entries) => {
    entries.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("is-in"); io.unobserve(e.target); } });
  }, { threshold: 0.12 });
  $$(".reveal").forEach((n) => io.observe(n));

  // initial state
  $("#btn-analyze").disabled = true;
})();
