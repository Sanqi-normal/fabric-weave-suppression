(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const state = {
    presets: [],
    groups: [],
    groupFilter: "all",
    sourceTab: "preset",
    source: null,
    sourceImage: null,
    sourceW: 0,
    sourceH: 0,
    displayOrig: null,
    displayResult: null,
    result: null,
    cropMode: false,
    crop: null,
    pendingCrop: null,
    useCrop: false,
    method: "repeat",
    strength: 0.90,
    params: { maxPeaks: 10, notchSigma: 3.2, winSize: 192, protectionGain: 1, beta: 0.85 },
    view: { scale: 1, tx: 0, ty: 0 },
    drag: null,
    requestKey: 0,
    userZoom: false,
    loading: false,
    experimentLoaded: false,
    experimentAvailable: null,
  };

  const els = {
    presetGrid: $("#presetGrid"),
    groupChips: $("#groupChips"),
    presetPane: $("#presetPane"),
    uploadPane: $("#uploadPane"),
    sourceTabs: $("#sourceTabs"),
    fileInput: $("#fileInput"),
    dropzone: $("#dropzone"),
    uploadStatus: $("#uploadStatus"),
    methodList: $("#methodList"),
    methodEcho: $("#methodEcho"),
    strength: $("#strength"),
    strengthValue: $("#strengthValue"),
    maxPeaks: $("#maxPeaks"),
    notchSigma: $("#notchSigma"),
    winSize: $("#winSize"),
    protectionGain: $("#protectionGain"),
    beta: $("#beta"),
    btnRun: $("#btnRun"),
    btnRunRail: $("#btnRunRail"),
    railSummary: $("#railSummary"),
    btnDefaults: $("#btnDefaults"),
    btnCrop: $("#btnCrop"),
    btnFull: $("#btnFull"),
    cropState: $("#cropState"),
    cropReadout: $("#cropReadout"),
    cropHint: $("#cropHint"),
    origWrap: $("#origWrap"),
    resWrap: $("#resWrap"),
    origCanvas: $("#origCanvas"),
    resCanvas: $("#resCanvas"),
    origSize: $("#origSize"),
    resSize: $("#resSize"),
    imageMeta: $("#imageMeta"),
    emptyState: $("#emptyState"),
    loading: $("#loading"),
    statsBar: $("#statsBar"),
    warnings: $("#warnings"),
    zoomValue: $("#zoomValue"),
    toast: $("#toast"),
    imgTexture: $("#imgTexture"),
    imgConfidence: $("#imgConfidence"),
    imgProtection: $("#imgProtection"),
    imgSpecBefore: $("#imgSpecBefore"),
    imgSpecAfter: $("#imgSpecAfter"),
    imgWavelet: $("#imgWavelet"),
    peakTable: $("#peakTable tbody"),
    experimentBody: $("#experimentBody"),
    btnExportResult: $("#btnExportResult"),
    btnExportBundle: $("#btnExportBundle"),
    btnMethod: $("#btnMethod"),
    methodDialog: $("#methodDialog"),
    holdCompare: $("#holdCompare"),
    btnExportQuick: $("#btnExportQuick"),
  };

  const METHOD_ECHO = {
    repeat: "相邻重复性约束",
    direction: "方向补偿",
    full: "局部 + 保护",
    local: "局部自适应",
    baseline: "全局陷波",
  };

  // ---------------------------------------------------------------------
  // small helpers
  // ---------------------------------------------------------------------
  function debounce(fn, ms) {
    let timer = null;
    return (...args) => {
      clearTimeout(timer);
      timer = setTimeout(() => fn(...args), ms);
    };
  }

  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

  function esc(text) {
    return String(text ?? "").replace(/[&<>"']/g, (c) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[c]));
  }

  function toast(message, isError = false) {
    els.toast.textContent = message;
    els.toast.classList.toggle("error", !!isError);
    els.toast.classList.add("show");
    clearTimeout(toast._timer);
    toast._timer = setTimeout(() => els.toast.classList.remove("show"), 3200);
  }

  function sourceRef(source) {
    if (!source) return "";
    return source.kind === "upload" ? `upload:${source.id}` : `preset:${source.id}`;
  }

  function loadImage(src) {
    return new Promise((resolve, reject) => {
      if (!src) return reject(new Error("缺少图像数据"));
      const img = new Image();
      img.decoding = "async";
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("图像加载失败"));
      img.src = src;
    });
  }

  function fmt(v, digits = 2, fallback = "—") {
    return Number.isFinite(Number(v)) ? Number(v).toFixed(digits) : fallback;
  }

  // ---------------------------------------------------------------------
  // presets & source
  // ---------------------------------------------------------------------
  async function init() {
    bindUI();
    updateStrengthUI();
    updateMethodUI();
    try {
      const resp = await fetch("/api/presets");
      const data = await resp.json();
      state.presets = data.presets || [];
      state.groups = data.groups || [];
    } catch (err) {
      toast("无法读取预置案例，请确认服务已启动", true);
      return;
    }
    renderGroupChips();
    renderPresetGrid();
    const preferred = state.presets.find((p) => p.id === "clean_cotton_g3_247")
      || state.presets.find((p) => p.kind === "real")
      || state.presets[0];
    if (preferred) {
      selectPresetCard(preferred.id);
      await loadSource(preferred);
    } else {
      toast("没有找到预置案例，请上传照片", true);
    }
  }

  function renderGroupChips() {
    const groups = ["all", ...state.groups];
    els.groupChips.innerHTML = groups.map((g) => {
      const label = g === "all" ? "全部" : g;
      return `<button class="chip ${state.groupFilter === g ? "active" : ""}" data-group="${esc(g)}">${esc(label)}</button>`;
    }).join("");
    $$(".chip", els.groupChips).forEach((btn) => {
      btn.addEventListener("click", () => {
        state.groupFilter = btn.dataset.group;
        renderGroupChips();
        renderPresetGrid();
      });
    });
  }

  function renderPresetGrid() {
    const list = state.presets.filter((p) => state.groupFilter === "all" || p.group_label === state.groupFilter);
    if (!list.length) {
      els.presetGrid.innerHTML = `<p class="hint">该分组暂无案例。</p>`;
      return;
    }
    els.presetGrid.innerHTML = list.map((p) => {
      const tag = p.kind === "synthetic" ? "SYN" : (p.grade ? `G${p.grade}` : "IMG");
      const active = state.source && state.source.kind !== "upload" && state.source.id === p.id ? "active" : "";
      return `
        <button class="preset-card ${active}" data-preset="${esc(p.id)}" title="${esc(p.note || p.title)}">
          <img src="${esc(p.thumb || p.url)}" alt="${esc(p.title)}" loading="lazy" />
          <span class="pc-tag">${esc(tag)}</span>
          <div class="pc-body">
            <strong>${esc(p.title)}</strong>
            <span>${esc(p.group_label || p.group || "")}</span>
          </div>
        </button>`;
    }).join("");
    $$(".preset-card", els.presetGrid).forEach((card) => {
      card.addEventListener("click", () => {
        const preset = state.presets.find((p) => p.id === card.dataset.preset);
        if (!preset) return;
        selectPresetCard(preset.id);
        setSourceTab("preset");
        loadSource(preset);
      });
    });
  }

  function selectPresetCard(id) {
    $$(".preset-card", els.presetGrid).forEach((card) => {
      card.classList.toggle("active", card.dataset.preset === id);
    });
  }

  function setSourceTab(tab) {
    state.sourceTab = tab;
    $$("button", els.sourceTabs).forEach((b) => b.classList.toggle("active", b.dataset.sourceTab === tab));
    els.presetPane.hidden = tab !== "preset";
    els.uploadPane.hidden = tab !== "upload";
  }

  async function loadSource(source) {
    const key = ++state.requestKey;
    state.source = source;
    if (source.kind === "upload") {
      $$(".preset-card", els.presetGrid).forEach((card) => card.classList.remove("active"));
    } else {
      selectPresetCard(source.id);
    }
    state.crop = null;
    state.pendingCrop = null;
    state.useCrop = false;
    state.cropMode = false;
    state.userZoom = false;
    state.displayResult = null;
    state.result = null;
    state.sourceImage = null;
    els.emptyState.hidden = false;
    els.cropHint.classList.remove("show");
    updateExportButtons(false);
    showLoading(true);

    try {
      const img = await loadImage(source.url);
      if (key !== state.requestKey) return;
      state.sourceImage = img;
      state.sourceW = img.naturalWidth;
      state.sourceH = img.naturalHeight;
      state.displayOrig = img;
      els.imageMeta.textContent = `${source.title || "图像"} · ${state.sourceW} × ${state.sourceH} px`;
      updateCropUI();
      resizeCanvases();
      fitView();
      drawAll();
      showLoading(false);
      await runProcess();
    } catch (err) {
      if (key !== state.requestKey) return;
      showLoading(false);
      toast(err.message || "图像加载失败", true);
    }
  }

  // ---------------------------------------------------------------------
  // processing
  // ---------------------------------------------------------------------
  function payloadBase() {
    return {
      source: sourceRef(state.source),
      method: state.method,
      strength: state.strength,
      max_peaks: state.params.maxPeaks,
      notch_sigma: state.params.notchSigma,
      win_size: state.params.winSize,
      protection_gain: state.params.protectionGain,
      beta: state.params.beta,
    };
  }

  async function runProcess() {
    if (!state.source) return;
    readAdvanced();
    if (state.cropMode && state.pendingCrop) {
      state.crop = { ...state.pendingCrop };
      state.useCrop = true;
      state.cropMode = false;
    } else if (state.cropMode) {
      toast("请先在原图上拖动框选区域");
      return;
    }
    if (state.crop && (state.crop.w < 8 || state.crop.h < 8)) {
      toast("框选区域过小，请重新框选", true);
      return;
    }

    const key = ++state.requestKey;
    const payload = {
      ...payloadBase(),
      crop: state.useCrop ? state.crop : null,
    };
    showLoading(true);
    try {
      const resp = await fetch("/api/process", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json().catch(() => ({ ok: false, error: "服务返回异常" }));
      if (key !== state.requestKey) return;
      if (!resp.ok || !data.ok) throw new Error(data.error || "处理失败");
      const [orig, res] = await Promise.all([loadImage(data.original), loadImage(data.result)]);
      if (key !== state.requestKey) return;
      state.result = data;
      state.displayOrig = orig;
      state.displayResult = res;
      state.userZoom = false;
      els.imageMeta.textContent = `${state.source.title || "图像"} · ${data.stats.source_size[0]} × ${data.stats.source_size[1]} px${payload.crop ? " · 已框选" : ""}`;
      updateCropUI();
      resizeCanvases();
      fitView();
      drawAll();
      updateStats(data.stats, data.warnings || []);
      updateAnalysis(data);
      updateExportButtons(true);
    } catch (err) {
      if (key !== state.requestKey) return;
      toast(err.message || "处理失败", true);
    } finally {
      if (key === state.requestKey) showLoading(false);
    }
  }

  function showLoading(show) {
    state.loading = show;
    els.loading.hidden = !show;
    if (show) els.emptyState.hidden = true;
    else if (!state.displayResult) els.emptyState.hidden = false;
    els.btnRun.disabled = show;
    if (els.btnRunRail) els.btnRunRail.disabled = show;
    els.btnExportResult.disabled = show || !state.result;
    els.btnExportBundle.disabled = show || !state.result;
    if (els.btnExportQuick) els.btnExportQuick.disabled = show || !state.result;
  }

  // ---------------------------------------------------------------------
  // view / canvas
  // ---------------------------------------------------------------------
  function canvasSize() {
    return {
      w: els.origWrap.clientWidth,
      h: els.origWrap.clientHeight,
    };
  }

  function resizeCanvases() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    for (const canvas of [els.origCanvas, els.resCanvas]) {
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      const bw = Math.round(w * dpr);
      const bh = Math.round(h * dpr);
      if (canvas.width !== bw || canvas.height !== bh) {
        canvas.width = bw;
        canvas.height = bh;
      }
    }
  }

  function imageSize(img) {
    return { w: img.naturalWidth || img.width, h: img.naturalHeight || img.height };
  }

  function fitView() {
    const img = state.displayOrig || state.sourceImage;
    if (!img) return;
    const { w: cw, h: ch } = canvasSize();
    if (!cw || !ch) return;
    const { w: iw, h: ih } = imageSize(img);
    const pad = 26;
    const scale = Math.min((cw - pad * 2) / iw, (ch - pad * 2) / ih);
    state.view.scale = clamp(scale, 0.02, 20);
    state.view.tx = (cw - iw * state.view.scale) / 2;
    state.view.ty = (ch - ih * state.view.scale) / 2;
    state.userZoom = false;
    updateZoomLabel();
  }

  function updateZoomLabel() {
    els.zoomValue.textContent = `${Math.round(state.view.scale * 100)}%`;
  }

  function drawAll() {
    drawCanvas(els.origCanvas, state.displayOrig, true);
    drawCanvas(els.resCanvas, state.displayResult, false);
    updateZoomLabel();
    els.emptyState.hidden = !!state.displayResult || state.loading;
  }

  function drawCanvas(canvas, img, isOrig) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    const W = canvas.clientWidth;
    const H = canvas.clientHeight;
    if (!W || !H) return;
    const bw = Math.round(W * dpr);
    const bh = Math.round(H * dpr);
    if (canvas.width !== bw || canvas.height !== bh) {
      canvas.width = bw;
      canvas.height = bh;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    if (!img) {
      if (isOrig) els.origSize.textContent = "—";
      else els.resSize.textContent = "—";
      return;
    }
    ctx.save();
    ctx.translate(state.view.tx, state.view.ty);
    ctx.scale(state.view.scale, state.view.scale);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, 0, 0);
    ctx.restore();
    if (isOrig && state.cropMode) drawCropOverlay(ctx, W, H);
    if (isOrig) {
      els.origSize.textContent = `${imageSize(img).w} × ${imageSize(img).h} px`;
    } else {
      els.resSize.textContent = `${imageSize(img).w} × ${imageSize(img).h} px`;
    }
  }

  function drawCropOverlay(ctx, W, H) {
    const rect = state.pendingCrop || state.crop;
    if (!rect || rect.w < 1 || rect.h < 1) {
      ctx.save();
      ctx.fillStyle = "rgba(162, 79, 45, 0.08)";
      ctx.fillRect(0, 0, W, H);
      ctx.restore();
      return;
    }
    const s = state.view.scale;
    const x = state.view.tx + rect.x * s;
    const y = state.view.ty + rect.y * s;
    const w = rect.w * s;
    const h = rect.h * s;
    ctx.save();
    ctx.fillStyle = "rgba(24, 22, 18, 0.46)";
    ctx.fillRect(0, 0, W, Math.max(0, y));
    ctx.fillRect(0, y + h, W, Math.max(0, H - y - h));
    ctx.fillRect(0, y, Math.max(0, x), h);
    ctx.fillRect(x + w, y, Math.max(0, W - x - w), h);
    ctx.strokeStyle = "#e0b25b";
    ctx.lineWidth = 1.8;
    ctx.setLineDash([7, 5]);
    ctx.strokeRect(x, y, w, h);
    ctx.setLineDash([]);
    const label = `${Math.round(rect.w)} × ${Math.round(rect.h)} px`;
    ctx.font = "600 11px ui-monospace, Consolas, monospace";
    const tw = ctx.measureText(label).width + 14;
    const lx = clamp(x + 6, 4, W - tw - 4);
    const ly = clamp(y - 26, 4, H - 24);
    ctx.fillStyle = "rgba(28, 25, 19, 0.82)";
    roundRect(ctx, lx, ly, tw, 20, 5);
    ctx.fill();
    ctx.fillStyle = "#f4ead5";
    ctx.fillText(label, lx + 7, ly + 14);
    ctx.restore();
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  function eventPoint(e, canvas) {
    const rect = canvas.getBoundingClientRect();
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
  }

  function screenToImage(p) {
    return {
      x: (p.x - state.view.tx) / state.view.scale,
      y: (p.y - state.view.ty) / state.view.scale,
    };
  }

  function imageRect(start, end) {
    const img = state.displayOrig || state.sourceImage;
    const { w: iw, h: ih } = imageSize(img);
    const x0 = clamp(Math.min(start.x, end.x), 0, iw);
    const y0 = clamp(Math.min(start.y, end.y), 0, ih);
    const x1 = clamp(Math.max(start.x, end.x), 0, iw);
    const y1 = clamp(Math.max(start.y, end.y), 0, ih);
    return { x: Math.round(x0), y: Math.round(y0), w: Math.round(x1 - x0), h: Math.round(y1 - y0) };
  }

  function onPointerDown(e) {
    if (!state.displayOrig && !state.sourceImage) return;
    const canvas = e.currentTarget;
    if (state.cropMode) {
      if (canvas !== els.origCanvas) return;
      e.preventDefault();
      const p = eventPoint(e, canvas);
      const ip = screenToImage(p);
      state.drag = { type: "crop", start: ip };
      state.pendingCrop = { x: Math.round(ip.x), y: Math.round(ip.y), w: 0, h: 0 };
      canvas.setPointerCapture(e.pointerId);
      els.origWrap.classList.add("cropping");
      drawAll();
      return;
    }
    if (!state.displayOrig) return;
    e.preventDefault();
    const p = eventPoint(e, canvas);
    state.drag = {
      type: "pan",
      startX: p.x,
      startY: p.y,
      baseTx: state.view.tx,
      baseTy: state.view.ty,
      canvas,
    };
    canvas.setPointerCapture(e.pointerId);
    canvas.parentElement.classList.add("dragging");
  }

  function onPointerMove(e) {
    if (!state.drag) return;
    const canvas = state.drag.canvas || e.currentTarget;
    const p = eventPoint(e, canvas);
    if (state.drag.type === "crop") {
      const ip = screenToImage(p);
      state.pendingCrop = imageRect(state.drag.start, ip);
      updateCropUI();
      drawAll();
    } else {
      state.view.tx = state.drag.baseTx + (p.x - state.drag.startX);
      state.view.ty = state.drag.baseTy + (p.y - state.drag.startY);
      state.userZoom = true;
      drawAll();
    }
  }

  function onPointerUp(e) {
    if (!state.drag) return;
    const drag = state.drag;
    state.drag = null;
    if (e.currentTarget) {
      e.currentTarget.parentElement.classList.remove("dragging");
      els.origWrap.classList.remove("cropping");
    }
    if (drag.type === "crop") {
      if (!state.pendingCrop || state.pendingCrop.w < 10 || state.pendingCrop.h < 10) {
        state.pendingCrop = null;
        toast("框选区域太小，请拖出更大的范围");
      } else {
        state.crop = { ...state.pendingCrop };
        toast(`已框选 ${state.crop.w} × ${state.crop.h} px，点击「开始处理」应用`);
      }
      updateCropUI();
      drawAll();
    }
  }

  function onWheel(e) {
    if (!state.displayOrig) return;
    e.preventDefault();
    const canvas = e.currentTarget;
    const p = eventPoint(e, canvas);
    const before = screenToImage(p);
    const factor = Math.exp(-e.deltaY * 0.0014);
    const next = clamp(state.view.scale * factor, 0.03, 24);
    state.view.tx = p.x - before.x * next;
    state.view.ty = p.y - before.y * next;
    state.view.scale = next;
    state.userZoom = true;
    drawAll();
  }

  function zoomBy(factor) {
    if (!state.displayOrig) return;
    const { w, h } = canvasSize();
    const before = screenToImage({ x: w / 2, y: h / 2 });
    const next = clamp(state.view.scale * factor, 0.03, 24);
    state.view.tx = w / 2 - before.x * next;
    state.view.ty = h / 2 - before.y * next;
    state.view.scale = next;
    state.userZoom = true;
    drawAll();
  }

  // ---------------------------------------------------------------------
  // crop UI
  // ---------------------------------------------------------------------
  function updateCropUI() {
    if (state.cropMode) {
      els.cropState.textContent = state.pendingCrop ? "框选中" : "框选模式";
      els.cropHint.classList.add("show");
      els.origWrap.classList.add("cropping");
    } else {
      els.cropHint.classList.remove("show");
      els.origWrap.classList.remove("cropping");
      els.cropState.textContent = state.useCrop && state.crop ? `${state.crop.w} × ${state.crop.h}` : "整图";
    }
    if (state.cropMode) {
      const r = state.pendingCrop || state.crop;
      els.cropReadout.textContent = r
        ? `待应用：x=${r.x}, y=${r.y}, ${r.w} × ${r.h} px`
        : "在原图上拖动框选，然后点击「开始处理」";
    } else if (state.useCrop && state.crop) {
      els.cropReadout.textContent = `当前区域：x=${state.crop.x}, y=${state.crop.y}, ${state.crop.w} × ${state.crop.h} px`;
    } else {
      els.cropReadout.textContent = "当前区域：整幅图像";
    }
    els.btnCrop.classList.toggle("active", state.cropMode);
  }

  function enterCropMode() {
    if (!state.sourceImage) return;
    state.cropMode = true;
    state.displayOrig = state.sourceImage;
    if (state.useCrop) {
      state.displayResult = null;
      state.result = null;
      els.emptyState.hidden = false;
      updateExportButtons(false);
    }
    state.pendingCrop = state.crop ? { ...state.crop } : null;
    state.userZoom = false;
    resizeCanvases();
    fitView();
    drawAll();
    updateCropUI();
    const compare = document.getElementById("compare");
    if (compare) compare.scrollIntoView({ behavior: "smooth", block: "center" });
    toast("拖动鼠标框选织纹区域，然后点击「开始处理」");
  }

  function useFullImage() {
    state.cropMode = false;
    state.pendingCrop = null;
    state.crop = null;
    state.useCrop = false;
    updateCropUI();
    runProcess();
  }

  // ---------------------------------------------------------------------
  // stats & analysis
  // ---------------------------------------------------------------------
  function updateStats(stats, warnings) {
    const items = [
      ["处理耗时", `${Math.round(stats.timing_ms?.total || 0)} ms`],
      ["周期峰", stats.peak_count ?? "—"],
      ["平均置信度", fmt(stats.mean_confidence, 2)],
      ["保护权重", fmt(stats.mean_protection, 2)],
      ["频带衰减", `${fmt(stats.band_energy_reduction_db, 1)} dB`],
      ["越界像素", `${fmt(stats.clipping_pct, 2)} %`],
    ];
    els.statsBar.innerHTML = items.map(([label, value]) => `
      <div class="stat"><span>${esc(label)}</span><strong>${esc(value)}</strong></div>
    `).join("");

    if (!warnings.length) {
      els.warnings.innerHTML = "";
      return;
    }
    els.warnings.innerHTML = warnings.map((w) => {
      const danger = /越界|截断|同频/.test(w);
      return `<span class="warning-pill ${danger ? "danger" : ""}">${esc(w)}</span>`;
    }).join("");
  }

  function updateAnalysis(data) {
    els.imgTexture.src = data.texture;
    els.imgConfidence.src = data.confidence;
    els.imgProtection.src = data.protection;
    els.imgSpecBefore.src = data.spectrum.before;
    els.imgSpecAfter.src = data.spectrum.after;
    els.imgWavelet.src = data.wavelets;

    const peaks = data.stats.peaks || [];
    els.peakTable.innerHTML = peaks.length
      ? peaks.map((p, i) => `
          <tr>
            <td>${i + 1}</td>
            <td>${fmt(p.period, 1)}</td>
            <td>${fmt(p.angle, 0)}</td>
            <td>${fmt(p.ratio, 2)}</td>
            <td>${fmt(p.magnitude, 0)}</td>
          </tr>`).join("")
      : `<tr><td colspan="5">未检测到明确的周期峰。可尝试框选织纹更明显的区域或降低突出度阈值。</td></tr>`;
  }

  function updateExportButtons(enabled) {
    els.btnExportResult.disabled = !enabled;
    els.btnExportBundle.disabled = !enabled;
  }

  // ---------------------------------------------------------------------
  // export
  // ---------------------------------------------------------------------
  async function exportResult(kind) {
    if (!state.source || !state.result) {
      toast("请先完成一次处理");
      return;
    }
    const payload = {
      ...payloadBase(),
      crop: state.useCrop ? state.crop : null,
      kind,
    };
    els.btnExportResult.disabled = true;
    els.btnExportBundle.disabled = true;
    toast(kind === "bundle" ? "正在生成分析包…" : "正在导出结果图…");
    try {
      const resp = await fetch("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) throw new Error(data.error || "导出失败");
      const a = document.createElement("a");
      a.href = data.url;
      a.download = data.filename || "";
      document.body.appendChild(a);
      a.click();
      a.remove();
      toast("已开始下载");
    } catch (err) {
      toast(err.message || "导出失败", true);
    } finally {
      els.btnExportResult.disabled = false;
      els.btnExportBundle.disabled = false;
    }
  }

  // ---------------------------------------------------------------------
  // experiment summary
  // ---------------------------------------------------------------------
  async function loadExperiment() {
    if (state.experimentLoaded) return;
    state.experimentLoaded = true;
    try {
      const resp = await fetch("/api/experiment-summary");
      const data = await resp.json();
      state.experimentAvailable = !!data.available;
      if (!data.available) throw new Error("no summary");
      renderExperiment(data.data);
    } catch (err) {
      state.experimentAvailable = false;
      els.experimentBody.innerHTML = `
        <div class="experiment-placeholder">
          <strong>实验摘要尚未生成</strong>
          <p>先运行 <code>python scripts/run_experiments.py</code>，完成后刷新页面即可查看合成诊断、参数扫描与真实样张对比。</p>
        </div>`;
    }
  }

  function metric(data, method, key) {
    return data?.methods?.[method]?.metrics?.[key]?.mean ?? 0;
  }

  function renderExperiment(data) {
    const syn = data.synthetic;
    const real = data.real;
    if (!syn && !real) throw new Error("empty");
    const parts = [];

    if (syn) {
      const fullDiff = syn.paired?.full?.patch_amp_diff?.mean ?? 0;
      const supDiff = syn.paired?.full?.bg_suppression_db_diff?.mean ?? 0;
      parts.push(`
        <div class="experiment-head">
          <h3>合成诊断 · 已知背景与目标</h3>
          <p>${syn.n_cases} 组 · 强度 ${fmt(syn.strength, 2)} · 含同频局部目标</p>
        </div>
        <div class="metric-cards">
          <div class="metric-card"><span>同频目标保真提升</span><strong>${fullDiff >= 0 ? "+" : ""}${fmt(fullDiff, 3)}</strong><em>保护 vs 基线</em></div>
          <div class="metric-card"><span>底纹抑制差异</span><strong>${supDiff >= 0 ? "+" : ""}${fmt(supDiff, 2)}</strong><em>dB，保护 vs 基线</em></div>
          <div class="metric-card"><span>基线目标幅值</span><strong>${fmt(metric(syn, "baseline", "patch_amp"), 2)}</strong><em>同频 patch</em></div>
          <div class="metric-card"><span>保护后目标幅值</span><strong>${fmt(metric(syn, "full", "patch_amp"), 2)}</strong><em>同频 patch</em></div>
        </div>
        <div class="table-wrap">
          <table class="exp-table">
            <thead><tr><th>方法</th><th>底纹抑制 / dB</th><th>目标幅值</th><th>同频目标</th><th>SSIM</th></tr></thead>
            <tbody>
              ${["baseline", "local", "full"].map((m) => `
                <tr>
                  <td>${esc(syn.methods[m].label)}</td>
                  <td>${fmt(metric(syn, m, "bg_suppression_db"), 2)}</td>
                  <td>${fmt(metric(syn, m, "target_amp"), 3)}</td>
                  <td>${fmt(metric(syn, m, "patch_amp"), 3)}</td>
                  <td>${fmt(metric(syn, m, "ssim_out"), 3)}</td>
                </tr>`).join("")}
            </tbody>
          </table>
        </div>
        <div class="exp-figures">
          <figure><img src="/results/synthetic/fig_metrics.png" alt="指标柱状图" loading="lazy" /><figcaption>背景抑制、目标保真、同频目标保持与 SSIM。</figcaption></figure>
          <figure><img src="/results/synthetic/fig_tradeoff.png" alt="抑制与保真权衡" loading="lazy" /><figcaption>逐案例的抑制–保真散点；大点为均值。</figcaption></figure>
          <figure><img src="/results/synthetic/fig_patch_case.png" alt="同频目标案例" loading="lazy" /><figcaption>同频局部目标：基线会连带削弱，保护权重用于减少误伤。</figcaption></figure>
          <figure><img src="/results/synthetic/fig_examples.png" alt="合成案例对照" loading="lazy" /><figcaption>合成案例：输入、三种方法与理想参考的逐例对照。</figcaption></figure>
          <figure><img src="/results/synthetic/fig_strength.png" alt="参数扫描" loading="lazy" /><figcaption>强度、陷波宽度与窗口尺寸的敏感性。</figcaption></figure>
        </div>
        <div class="exp-note">合成结果说明：保护模块用一部分底纹抑制换取同频目标保真；当目标与底纹完全同频时，仅凭频率无法区分，需要在真实照片上逐例核对。</div>
      `);
    }

    if (real) {
      parts.push(`
        <div class="experiment-head" style="margin-top:18px">
          <h3>真实样张 · 无真值对照</h3>
          <p>${real.n_samples} 张公开子集 · 强度 ${fmt(real.strength, 2)}</p>
        </div>
        <div class="table-wrap">
          <table class="exp-table">
            <thead><tr><th>方法</th><th>频带衰减 / dB</th><th>梯度结构相关</th><th>越界像素</th><th>耗时 / ms</th></tr></thead>
            <tbody>
              ${["baseline", "local", "full"].map((m) => `
                <tr>
                  <td>${esc(real.methods[m].label)}</td>
                  <td>${fmt(metric(real, m, "band_reduction_db"), 2)}</td>
                  <td>${fmt(metric(real, m, "gradient_corr"), 3)}</td>
                  <td>${fmt(metric(real, m, "clipping_pct"), 2)}%</td>
                  <td>${fmt(metric(real, m, "runtime_ms"), 0)}</td>
                </tr>`).join("")}
            </tbody>
          </table>
        </div>
        <div class="exp-figures">
          <figure><img src="/results/real/fig_metrics.png" alt="真实样张指标" loading="lazy" /><figcaption>频带能量衰减与梯度结构相关性；真实样张没有清洁参考图。</figcaption></figure>
        </div>
        <div class="exp-note">真实样张的指标只描述处理前后的变化，不证明起球等级或泛化能力；请结合原图对照与观察任务判断。</div>
      `);
    }
    els.experimentBody.innerHTML = parts.join("");
  }

  // ---------------------------------------------------------------------
  // UI bindings
  // ---------------------------------------------------------------------
  const rerunDebounced = debounce(() => {
    if (state.source) runProcess();
  }, 420);

  function updateStrengthUI() {
    const pct = Math.round(state.strength * 100);
    els.strength.value = String(pct);
    els.strength.style.setProperty("--p", `${pct}%`);
    els.strengthValue.textContent = state.strength.toFixed(2);
    updateRailSummary();
  }

  function updateRailSummary() {
    if (!els.railSummary) return;
    els.railSummary.textContent = `${METHOD_ECHO[state.method] || state.method} · s ${state.strength.toFixed(2)}`;
  }

  function updateMethodUI() {
    $$(".method-card", els.methodList).forEach((card) => {
      const active = card.dataset.method === state.method;
      card.classList.toggle("active", active);
      const input = $("input", card);
      if (input) input.checked = active;
    });
    els.methodEcho.textContent = METHOD_ECHO[state.method] || state.method;
    updateRailSummary();
  }

  function readAdvanced() {
    state.params.maxPeaks = clamp(parseInt(els.maxPeaks.value, 10) || 10, 2, 24);
    state.params.notchSigma = clamp(parseFloat(els.notchSigma.value) || 3.2, 1, 8);
    state.params.winSize = clamp(parseInt(els.winSize.value, 10) || 192, 64, 512);
    const gainRaw = parseFloat(els.protectionGain.value);
    state.params.protectionGain = clamp(Number.isFinite(gainRaw) ? gainRaw : 1, 0, 2);
    const betaRaw = parseFloat(els.beta.value);
    state.params.beta = clamp(Number.isFinite(betaRaw) ? betaRaw : 0.85, 0, 1);
  }

  function resetDefaults() {
    state.method = "repeat";
    state.strength = 0.90;
    state.params = { maxPeaks: 10, notchSigma: 3.2, winSize: 192, protectionGain: 1, beta: 0.85 };
    els.maxPeaks.value = "10";
    els.notchSigma.value = "3.2";
    els.winSize.value = "192";
    els.protectionGain.value = "1";
    els.beta.value = "0.85";
    updateStrengthUI();
    updateMethodUI();
    if (state.source) runProcess();
  }

  async function uploadFile(file) {
    if (!file) return;
    if (file.size > 24 * 1024 * 1024) {
      toast("文件超过 24 MB 上限", true);
      return;
    }
    els.uploadStatus.hidden = false;
    els.uploadStatus.textContent = "正在读取图片…";
    const form = new FormData();
    form.append("file", file);
    try {
      const resp = await fetch("/api/upload", { method: "POST", body: form });
      const data = await resp.json();
      if (!resp.ok || !data.ok) throw new Error(data.error || "上传失败");
      els.uploadStatus.innerHTML = `<span>已加载：${esc(data.title)}</span><span>${data.width} × ${data.height}</span>`;
      els.uploadStatus.hidden = false;
      await loadSource({
        kind: "upload",
        id: data.id,
        url: data.url,
        title: data.title,
        width: data.width,
        height: data.height,
        group_label: "本地上传",
      });
    } catch (err) {
      els.uploadStatus.hidden = true;
      toast(err.message || "上传失败", true);
    }
  }

  function bindUI() {
    // source tabs
    $$("button", els.sourceTabs).forEach((btn) => {
      btn.addEventListener("click", () => setSourceTab(btn.dataset.sourceTab));
    });

    // upload
    els.fileInput.addEventListener("change", () => uploadFile(els.fileInput.files?.[0]));
    ["dragenter", "dragover"].forEach((evt) => {
      els.dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        els.dropzone.classList.add("drag");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      els.dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        els.dropzone.classList.remove("drag");
      });
    });
    els.dropzone.addEventListener("drop", (e) => {
      const file = e.dataTransfer?.files?.[0];
      if (file) uploadFile(file);
    });

    // method cards
    $$(".method-card", els.methodList).forEach((card) => {
      card.addEventListener("click", () => {
        state.method = card.dataset.method;
        updateMethodUI();
        rerunDebounced();
      });
    });

    // strength
    els.strength.addEventListener("input", () => {
      state.strength = clamp(parseInt(els.strength.value, 10) / 100, 0, 1);
      els.strengthValue.textContent = state.strength.toFixed(2);
      els.strength.style.setProperty("--p", `${els.strength.value}%`);
    });
    els.strength.addEventListener("change", rerunDebounced);

    // advanced
    [els.maxPeaks, els.notchSigma, els.winSize, els.protectionGain, els.beta].forEach((input) => {
      input.addEventListener("change", () => {
        readAdvanced();
        toast("参数已更新，点击「开始处理」应用");
      });
    });

    els.btnRun.addEventListener("click", runProcess);
    els.btnRunRail.addEventListener("click", runProcess);
    els.btnDefaults.addEventListener("click", resetDefaults);
    els.btnCrop.addEventListener("click", enterCropMode);
    els.btnFull.addEventListener("click", useFullImage);
    els.btnExportResult.addEventListener("click", () => exportResult("result"));
    els.btnExportBundle.addEventListener("click", () => exportResult("bundle"));
    els.btnExportQuick.addEventListener("click", () => exportResult("result"));

    // hold-to-compare on the result panel
    const releaseHold = (e) => {
      if (e) e.stopPropagation();
      if (!state.displayOrig || !state.result) return;
      els.holdCompare.classList.remove("active");
      els.holdCompare.textContent = "按住查看原图";
      drawAll();
    };
    els.holdCompare.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      e.stopPropagation();
      if (!state.result || !state.displayOrig) return;
      els.holdCompare.classList.add("active");
      els.holdCompare.textContent = "原图";
      drawCanvas(els.resCanvas, state.displayOrig, false);
    });
    ["pointerup", "pointerleave", "pointercancel"].forEach((evt) => {
      els.holdCompare.addEventListener(evt, releaseHold);
    });
    window.addEventListener("blur", () => releaseHold());

    // canvas interactions
    [els.origCanvas, els.resCanvas].forEach((canvas) => {
      canvas.addEventListener("pointerdown", onPointerDown);
      canvas.addEventListener("pointermove", onPointerMove);
      canvas.addEventListener("pointerup", onPointerUp);
      canvas.addEventListener("pointercancel", onPointerUp);
      canvas.addEventListener("wheel", onWheel, { passive: false });
      canvas.addEventListener("dblclick", () => {
        if (!state.displayOrig) return;
        fitView();
        drawAll();
      });
    });

    // zoom buttons
    $("#zoomIn").addEventListener("click", () => zoomBy(1.25));
    $("#zoomOut").addEventListener("click", () => zoomBy(1 / 1.25));
    $("#zoomFit").addEventListener("click", () => {
      fitView();
      drawAll();
    });

    // analysis tabs
    $$("#analysisTabs button").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("#analysisTabs button").forEach((b) => b.classList.toggle("active", b === btn));
        $$(".tab-panel").forEach((panel) => {
          panel.classList.toggle("active", panel.id === `tab-${btn.dataset.tab}`);
        });
        if (btn.dataset.tab === "experiment") loadExperiment();
      });
    });

    // method dialog
    els.btnMethod.addEventListener("click", () => els.methodDialog.showModal());
    $("#dialogClose").addEventListener("click", () => els.methodDialog.close());
    $("#dialogOk").addEventListener("click", () => els.methodDialog.close());
    els.methodDialog.addEventListener("click", (e) => {
      if (e.target === els.methodDialog) els.methodDialog.close();
    });

    // resize
    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        resizeCanvases();
        if (!state.userZoom) fitView();
        drawAll();
      }, 120);
    });
  }

  init();
})();
