/* DCI-QA Studio v2.0 Pro — Commercial-Grade Offline Clinical Cockpit (Zero CDN) */
(() => {
  "use strict";

  const state = {
    sessionId: null,
    data: null,
    slice: null,
    activePlane: "axial",
    gammaMode: "signed",      // 'signed' (+Hot/-Cold) | 'unsigned'
    layoutMode: "quad",       // 'quad' | 'fusion'
    showIsodose: true,
    showMultiDci: true,
    curtainPct: 50,
    profileAxis: "h",         // 'h' | 'v' | 'line'
    crossRow: null,
    crossCol: null,
    dragStart: null,          // {r, c}
    dragEnd: null,            // {r, c}
    isDragging: false,
    flipX: false,
    flipY: false,
    rot90K: 0,
    lastPreset: null,
  };

  const $ = (id) => document.getElementById(id);

  // ---------- Colormaps ----------
  const VIRIDIS = [
    [68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142],
    [38, 130, 142], [31, 158, 137], [53, 183, 121], [109, 205, 89],
    [180, 222, 44], [253, 231, 37],
  ];
  const COOLWARM = [
    [29, 78, 216], [96, 165, 250], [219, 234, 254],
    [248, 250, 252], [254, 215, 170], [249, 115, 22], [185, 28, 28],
  ];
  const GAMMA_UNSIGNED = [
    [29, 78, 216], [56, 189, 248], [241, 245, 249], [249, 115, 22], [185, 28, 28],
  ];

  function sampleCmap(stops, t) {
    const x = Math.max(0, Math.min(1, t)) * (stops.length - 1);
    const i = Math.min(Math.floor(x), stops.length - 2);
    const f = x - i;
    const a = stops[i], b = stops[i + 1];
    return [
      Math.round(a[0] + f * (b[0] - a[0])),
      Math.round(a[1] + f * (b[1] - a[1])),
      Math.round(a[2] + f * (b[2] - a[2])),
    ];
  }

  function fmt(val, dec = 2) {
    if (val === null || val === undefined || Number.isNaN(val)) return "—";
    if (val === "Inf" || val === Infinity) return "+∞";
    if (typeof val === "number") return val.toFixed(dec);
    return String(val);
  }

  function collectConfig() {
    return {
      dd_pct: parseFloat($("ddPct").value) || 3.0,
      dta_mm: parseFloat($("dtaMm").value) || 2.0,
      threshold_pct: parseFloat($("threshPct").value) || 10.0,
      global_norm: $("globalNorm").value === "true",
      reference_role: $("refRole").value,
      gamma_interp_factor_3d: parseInt($("interp3d").value, 10) || 5,
      dci_delta_d_pct: parseFloat($("dciDelta").value) || 2.0,
      dci_formulation: $("dciForm").value,
      dci_d_high_pct: parseFloat($("dciHigh").value) || 95.0,
      dose_norm_mode: $("doseNormMode").value,
      slice_plane: $("slicePlane").value,
      flip_x: state.flipX,
      flip_y: state.flipY,
      rot90_k: state.rot90K,
      rot_deg: parseFloat($("rotDeg").value) || 0.0,
      shift_x_mm: parseFloat($("shiftX").value) || 0.0,
      shift_y_mm: parseFloat($("shiftY").value) || 0.0,
      shift_z_mm: parseFloat($("shiftZ").value) || 0.0,
      auto_align_shift: $("autoAlign").checked,
      run_multi_criteria: true,
    };
  }

  function setStatus(msg, isError = false) {
    const el = $("statusMessage");
    el.textContent = msg;
    el.classList.toggle("err", isError);
  }

  // ---------- Fast Marching-Squares Isodose Contour Overlay ----------
  function drawIsodoseOverlay(ctx, mat, dmax, W, H, dashed) {
    if (!state.showIsodose || !mat || !mat.length || dmax <= 0) return;
    const ny = mat.length, nx = mat[0].length;
    const sx = W / nx, sy = H / ny;
    const levels = [
      { frac: 0.30, col: "#38bdf8" },
      { frac: 0.50, col: "#4ade80" },
      { frac: 0.80, col: "#facc15" },
      { frac: 0.95, col: "#f43f5e" },
    ];
    ctx.save();
    ctx.lineWidth = dashed ? 1.15 : 1.35;
    ctx.setLineDash(dashed ? [4, 3] : []);

    for (const lv of levels) {
      const thr = lv.frac * dmax;
      ctx.strokeStyle = lv.col;
      ctx.beginPath();
      for (let r = 0; r < ny - 1; r++) {
        for (let c = 0; c < nx - 1; c++) {
          const v00 = mat[r][c] ?? 0, v10 = mat[r][c + 1] ?? 0;
          const v01 = mat[r + 1][c] ?? 0, v11 = mat[r + 1][c + 1] ?? 0;
          const b0 = v00 >= thr ? 1 : 0, b1 = v10 >= thr ? 1 : 0;
          const b2 = v11 >= thr ? 1 : 0, b3 = v01 >= thr ? 1 : 0;
          const code = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3);
          if (code === 0 || code === 15) continue;

          const pts = [];
          const interp = (a, b) => Math.max(0, Math.min(1, (thr - a) / (b - a || 1e-9)));
          const px = (colF) => (colF + 0.5) * sx;
          const py = (rowF) => (ny - 1 - rowF + 0.5) * sy;

          if (b0 !== b1) pts.push([px(c + interp(v00, v10)), py(r)]);
          if (b1 !== b2) pts.push([px(c + 1), py(r + interp(v10, v11))]);
          if (b2 !== b3) pts.push([px(c + interp(v01, v11)), py(r + 1)]);
          if (b3 !== b0) pts.push([px(c), py(r + interp(v00, v01))]);
          if (pts.length >= 2) {
            ctx.moveTo(pts[0][0], pts[0][1]);
            ctx.lineTo(pts[1][0], pts[1][1]);
          }
          if (pts.length === 4) {
            ctx.moveTo(pts[2][0], pts[2][1]);
            ctx.lineTo(pts[3][0], pts[3][1]);
          }
        }
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawCrosshairAndLine(ctx, nx, ny, W, H) {
    // Draw custom dragged arbitrary line profile if present
    if (state.profileAxis === "line" && state.dragStart && state.dragEnd) {
      const x1 = ((state.dragStart.c + 0.5) / nx) * W;
      const y1 = ((ny - 1 - state.dragStart.r + 0.5) / ny) * H;
      const x2 = ((state.dragEnd.c + 0.5) / nx) * W;
      const y2 = ((ny - 1 - state.dragEnd.r + 0.5) / ny) * H;
      ctx.save();
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 2.0;
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      ctx.fillStyle = "#facc15";
      ctx.beginPath(); ctx.arc(x1, y1, 3.5, 0, Math.PI * 2); ctx.arc(x2, y2, 3.5, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
      return;
    }
    if (state.crossRow !== null && state.crossCol !== null) {
      const cx = ((state.crossCol + 0.5) / nx) * W;
      const cy = ((ny - 1 - state.crossRow + 0.5) / ny) * H;
      ctx.save();
      ctx.strokeStyle = "rgba(255,255,255,0.82)";
      ctx.lineWidth = 1.1;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, 0); ctx.lineTo(cx, H);
      ctx.moveTo(0, cy); ctx.lineTo(W, cy);
      ctx.stroke();
      ctx.restore();
    }
  }

  function renderHeatmap(canvasId, mat, vmin, vmax, cmapStops, isoMat = null, isoDashed = false, isoMax = 1.0) {
    const cv = $(canvasId);
    if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);
    if (!mat || !mat.length || !mat[0].length) {
      ctx.fillStyle = "#0f172a"; ctx.fillRect(0, 0, W, H); return;
    }
    const ny = mat.length, nx = mat[0].length;
    const off = document.createElement("canvas");
    off.width = nx; off.height = ny;
    const octx = off.getContext("2d");
    const img = octx.createImageData(nx, ny);
    const span = Math.max(vmax - vmin, 1e-9);

    for (let r = 0; r < ny; r++) {
      const dstR = ny - 1 - r;
      for (let c = 0; c < nx; c++) {
        const v = mat[r][c];
        const idx = (dstR * nx + c) * 4;
        if (v === null || v === undefined || Number.isNaN(v)) {
          img.data[idx] = 18; img.data[idx + 1] = 24; img.data[idx + 2] = 36; img.data[idx + 3] = 255;
        } else {
          const rgb = sampleCmap(cmapStops, (v - vmin) / span);
          img.data[idx] = rgb[0]; img.data[idx + 1] = rgb[1]; img.data[idx + 2] = rgb[2]; img.data[idx + 3] = 255;
        }
      }
    }
    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, W, H);
    if (isoMat) drawIsodoseOverlay(ctx, isoMat, isoMax, W, H, isoDashed);
    drawCrosshairAndLine(ctx, nx, ny, W, H);
  }

  function renderSplitCurtainFusion() {
    const sl = state.slice;
    const cv = $("cvFusion");
    if (!sl || !cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    const ny = sl.shape[0], nx = sl.shape[1];
    const dmax = sl.dose_max_gy || 1.0;
    const splitX = Math.round((state.curtainPct / 100) * W);

    // Draw Ref on left, Eval on right
    const drawHalf = (mat, clipX, clipW) => {
      ctx.save();
      ctx.beginPath(); ctx.rect(clipX, 0, clipW, H); ctx.clip();
      const off = document.createElement("canvas");
      off.width = nx; off.height = ny;
      const octx = off.getContext("2d");
      const img = octx.createImageData(nx, ny);
      for (let r = 0; r < ny; r++) {
        const dstR = ny - 1 - r;
        for (let c = 0; c < nx; c++) {
          const v = mat[r][c] ?? 0;
          const idx = (dstR * nx + c) * 4;
          const rgb = sampleCmap(VIRIDIS, v / dmax);
          img.data[idx] = rgb[0]; img.data[idx + 1] = rgb[1]; img.data[idx + 2] = rgb[2]; img.data[idx + 3] = 255;
        }
      }
      octx.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(off, 0, 0, W, H);
      ctx.restore();
    };
    drawHalf(sl.ref_dose, 0, splitX);
    drawHalf(sl.eval_dose, splitX, W - splitX);
    drawIsodoseOverlay(ctx, sl.ref_dose, dmax, W, H, false);
    drawIsodoseOverlay(ctx, sl.eval_dose, dmax, W, H, true);

    // Curtain divider line & badges
    ctx.save();
    ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.moveTo(splitX, 0); ctx.lineTo(splitX, H); ctx.stroke();
    ctx.fillStyle = "rgba(15,23,42,0.75)";
    ctx.fillRect(8, 8, 52, 20); ctx.fillRect(W - 64, 8, 56, 20);
    ctx.fillStyle = "#ffffff"; ctx.font = "bold 11px sans-serif";
    ctx.fillText("REF", 22, 22); ctx.fillText("EVAL", W - 50, 22);
    ctx.restore();
    drawCrosshairAndLine(ctx, nx, ny, W, H);
  }

  function renderAllMaps() {
    const sl = state.slice;
    if (!sl) return;
    const dmax = sl.dose_max_gy || 1.0;
    $("cbDoseMax").textContent = `${dmax.toFixed(2)} Gy`;
    $("cbEvalMax").textContent = `${dmax.toFixed(2)} Gy`;
    $("cbFusionMax").textContent = `${dmax.toFixed(2)} Gy`;

    const isSigned = state.gammaMode === "signed";
    const gMat = isSigned ? sl.gamma_signed : sl.gamma_map;
    const gMin = isSigned ? -2.0 : 0.0;
    const gMax = 2.0;
    const gStops = isSigned ? COOLWARM : GAMMA_UNSIGNED;

    $("gammaMapTitle").textContent = isSigned ? "Signed Gamma (±γ: +Hot / −Cold)" : "Continuous Gamma Map (|γ|)";
    $("gammaFusionTitle").textContent = isSigned ? "High-Resolution Signed Gamma (±γ: +Hot / −Cold)" : "High-Resolution Continuous Gamma (|γ|)";
    $("cbGamMin").textContent = isSigned ? "−2.0" : "0.0";
    $("cbGamMax").textContent = isSigned ? "+2.0" : "≥2.0";
    $("cbGamLMin").textContent = isSigned ? "−2.0" : "0.0";
    $("cbGamLMax").textContent = isSigned ? "+2.0" : "≥2.0";
    $("cbGamBar").className = "cb-bar " + (isSigned ? "cb-coolwarm" : "cb-gamma");
    $("cbGamLBar").className = "cb-bar " + (isSigned ? "cb-coolwarm" : "cb-gamma");

    if (state.layoutMode === "quad") {
      renderHeatmap("cvRef", sl.ref_dose, 0, dmax, VIRIDIS, sl.ref_dose, false, dmax);
      renderHeatmap("cvEval", sl.eval_dose, 0, dmax, VIRIDIS, sl.eval_dose, true, dmax);
      renderHeatmap("cvDiff", sl.diff_pct, -5.0, 5.0, COOLWARM);
      renderHeatmap("cvGamma", gMat, gMin, gMax, gStops);
    } else {
      renderSplitCurtainFusion();
      renderHeatmap("cvGammaLarge", gMat, gMin, gMax, gStops);
    }
    renderProfileChart();
  }

  // ---------- Charts: Multi-DCI, Arbitrary Line Profile, Gamma Histogram, DVH ----------
  function _chartTheme() {
    const dark = document.body.classList.contains("dark");
    return { bg: dark ? "#192437" : "#f8fafc", grid: dark ? "#28364e" : "#dde4ee", text: dark ? "#cbd5e1" : "#334155", dark };
  }

  function renderDciChart(canvasId) {
    const cv = $(canvasId);
    if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    const th = _chartTheme();
    ctx.fillStyle = th.bg; ctx.fillRect(0, 0, W, H);

    const dci = state.data?.primary_dci;
    if (!dci || !dci.levels_pct?.length) return;

    const pad = { l: 46, r: 16, t: 16, b: 32 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const levels = dci.levels_pct, vals = dci.dci_values, shells = dci.shell_counts;
    const xmin = levels[0], xmax = levels[levels.length - 1];
    const finVals = vals.filter((v) => typeof v === "number" && Number.isFinite(v));
    const ymax = Math.max(1.8, Math.min(5.5, (finVals.length ? Math.max(...finVals) : 2.0) * 1.15));

    const x2px = (x) => pad.l + ((x - xmin) / Math.max(xmax - xmin, 1)) * pw;
    const y2px = (y) => pad.t + ph - (Math.min(Math.max(y, 0), ymax) / ymax) * ph;

    // Dose zones
    ctx.fillStyle = th.dark ? "rgba(59,130,246,0.08)" : "rgba(11,92,173,0.05)";
    ctx.fillRect(x2px(xmin), pad.t, x2px(Math.min(30, xmax)) - x2px(xmin), ph);
    if (xmax > 70) {
      ctx.fillStyle = th.dark ? "rgba(249,115,22,0.08)" : "rgba(234,88,12,0.05)";
      ctx.fillRect(x2px(70), pad.t, x2px(xmax) - x2px(70), ph);
    }

    ctx.strokeStyle = th.grid; ctx.lineWidth = 1; ctx.fillStyle = th.text; ctx.font = "11px sans-serif";
    for (let i = 0; i <= 4; i++) {
      const yv = (ymax * i) / 4, py = y2px(yv);
      ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(W - pad.r, py); ctx.stroke();
      ctx.textAlign = "right"; ctx.fillText(yv.toFixed(1), pad.l - 6, py + 4);
    }
    for (let lv = 10; lv <= xmax; lv += 15) {
      const px = x2px(lv);
      ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, H - pad.b); ctx.stroke();
      ctx.textAlign = "center"; ctx.fillText(`${lv}%`, px, H - pad.b + 14);
    }

    // DCI = 1.0 threshold
    const y1 = y2px(1.0);
    ctx.strokeStyle = "#dc2626"; ctx.lineWidth = 1.3; ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(pad.l, y1); ctx.lineTo(W - pad.r, y1); ctx.stroke();
    ctx.setLineDash([]);

    const drawSeries = (arr, color, lw) => {
      ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.beginPath();
      let started = false;
      for (let i = 0; i < levels.length; i++) {
        const v = arr[i];
        if (typeof v === "number" && Number.isFinite(v)) {
          const px = x2px(levels[i]), py = y2px(v);
          if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
        } else started = false;
      }
      ctx.stroke();
    };

    // Multi-tolerance overlay curves (1.0%, 1.5%, 3.0%)
    const mc = state.data?.multi_dci_curves || {};
    if (state.showMultiDci || canvasId === "cvDciFull") {
      if (mc["1%"]) drawSeries(mc["1%"], "#d97706", 1.2);
      if (mc["1.5%"]) drawSeries(mc["1.5%"], "#0d9488", 1.2);
      if (mc["3%"]) drawSeries(mc["3%"], "#16a34a", 1.2);
    }
    // Primary curve bold on top
    drawSeries(vals, th.dark ? "#38bdf8" : "#0b5cad", 2.3);

    // Sparse-shell & +Inf markers
    for (let i = 0; i < levels.length; i++) {
      if (vals[i] === "Inf") {
        ctx.fillStyle = "#dc2626"; ctx.beginPath(); ctx.arc(x2px(levels[i]), pad.t + 6, 4.0, 0, Math.PI * 2); ctx.fill();
      } else if (shells[i] < 5 && typeof vals[i] === "number" && Number.isFinite(vals[i])) {
        ctx.fillStyle = "#f59e0b"; ctx.beginPath(); ctx.arc(x2px(levels[i]), y2px(vals[i]), 3.0, 0, Math.PI * 2); ctx.fill();
      }
    }

    ctx.fillStyle = th.text; ctx.textAlign = "center"; ctx.font = "bold 11px sans-serif";
    ctx.fillText("Dose Level (% D_ref)", pad.l + pw / 2, H - 5);
  }

  function renderProfileChart() {
    const cv = $("cvProfile");
    if (!cv || !state.slice) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    const th = _chartTheme();
    ctx.fillStyle = th.bg; ctx.fillRect(0, 0, W, H);

    const sl = state.slice;
    const ny = sl.shape[0], nx = sl.shape[1];
    const r = state.crossRow ?? Math.floor(ny / 2);
    const c = state.crossCol ?? Math.floor(nx / 2);

    let distVals = [], refLine = [], evalLine = [], xLabel = "";
    if (state.profileAxis === "line" && state.dragStart && state.dragEnd) {
      const r0 = state.dragStart.r, c0 = state.dragStart.c;
      const r1 = state.dragEnd.r, c1 = state.dragEnd.c;
      const x0 = sl.h_axis_mm[c0], y0 = sl.v_axis_mm[r0];
      const x1 = sl.h_axis_mm[c1], y1 = sl.v_axis_mm[r1];
      const lenMm = Math.hypot(x1 - x0, y1 - y0);
      const nS = 80;
      for (let i = 0; i <= nS; i++) {
        const t = i / nS;
        const ri = Math.max(0, Math.min(ny - 1, Math.round(r0 + t * (r1 - r0))));
        const ci = Math.max(0, Math.min(nx - 1, Math.round(c0 + t * (c1 - c0))));
        distVals.push(t * lenMm);
        refLine.push(sl.ref_dose[ri][ci]);
        evalLine.push(sl.eval_dose[ri][ci]);
      }
      xLabel = `Oblique Distance (mm) — (${x0.toFixed(0)},${y0.toFixed(0)}) → (${x1.toFixed(0)},${y1.toFixed(0)}) mm`;
      $("profileCoordNote").textContent = `Custom arbitrary line profile (${lenMm.toFixed(1)} mm) · Solid blue: Ref (Gy) · Dashed orange: Eval (Gy).`;
    } else if (state.profileAxis === "h") {
      distVals = sl.h_axis_mm; refLine = sl.ref_dose[r]; evalLine = sl.eval_dose[r];
      xLabel = sl.h_label;
      $("profileCoordNote").textContent = `Horizontal profile at ${sl.v_label.split(" ")[0]} = ${sl.v_axis_mm[r].toFixed(1)} mm · Drag on any map for oblique profile.`;
    } else {
      distVals = sl.v_axis_mm; refLine = sl.ref_dose.map((row) => row[c]); evalLine = sl.eval_dose.map((row) => row[c]);
      xLabel = sl.v_label;
      $("profileCoordNote").textContent = `Vertical profile at ${sl.h_label.split(" ")[0]} = ${sl.h_axis_mm[c].toFixed(1)} mm · Drag on any map for oblique profile.`;
    }

    const pad = { l: 46, r: 16, t: 16, b: 32 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const xmin = distVals[0], xmax = distVals[distVals.length - 1];
    const ymax = Math.max(sl.dose_max_gy * 1.08, 0.1);
    const x2px = (x) => pad.l + ((x - xmin) / Math.max(xmax - xmin, 1e-6)) * pw;
    const y2px = (y) => pad.t + ph - (Math.max(0, y) / ymax) * ph;

    ctx.strokeStyle = th.grid; ctx.lineWidth = 1; ctx.fillStyle = th.text; ctx.font = "11px sans-serif";
    for (let i = 0; i <= 4; i++) {
      const yv = (ymax * i) / 4, py = y2px(yv);
      ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(W - pad.r, py); ctx.stroke();
      ctx.textAlign = "right"; ctx.fillText(yv.toFixed(2), pad.l - 6, py + 4);
    }
    for (let i = 0; i <= 4; i++) {
      const xv = xmin + ((xmax - xmin) * i) / 4, px = x2px(xv);
      ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, H - pad.b); ctx.stroke();
      ctx.textAlign = "center"; ctx.fillText(xv.toFixed(0), px, H - pad.b + 14);
    }

    const drawL = (arr, color, dashed) => {
      ctx.strokeStyle = color; ctx.lineWidth = 2.0; ctx.setLineDash(dashed ? [6, 4] : []);
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < distVals.length; i++) {
        const v = arr[i];
        if (v !== null && Number.isFinite(v)) {
          const px = x2px(distVals[i]), py = y2px(v);
          if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
        }
      }
      ctx.stroke(); ctx.setLineDash([]);
    };
    drawL(refLine, th.dark ? "#38bdf8" : "#0b5cad", false);
    drawL(evalLine, "#f97316", true);

    ctx.fillStyle = th.text; ctx.textAlign = "center"; ctx.font = "bold 11px sans-serif";
    ctx.fillText(xLabel, pad.l + pw / 2, H - 5);
  }

  function renderGammaHistogram() {
    const cv = $("cvGammaHist");
    if (!cv || !state.data?.gamma_histogram) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    const th = _chartTheme();
    ctx.fillStyle = th.bg; ctx.fillRect(0, 0, W, H);

    const gh = state.data.gamma_histogram;
    const g = state.data.primary_gamma;
    const pad = { l: 46, r: 18, t: 22, b: 34 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const ymax = Math.max(5.0, Math.max(...gh.pct_counts) * 1.15);
    const x2px = (v) => pad.l + (Math.min(v, 3.0) / 3.0) * pw;
    const y2px = (v) => pad.t + ph - (v / ymax) * ph;

    ctx.strokeStyle = th.grid; ctx.lineWidth = 1; ctx.fillStyle = th.text; ctx.font = "11px sans-serif";
    for (let i = 0; i <= 4; i++) {
      const yv = (ymax * i) / 4, py = y2px(yv);
      ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(W - pad.r, py); ctx.stroke();
      ctx.textAlign = "right"; ctx.fillText(`${yv.toFixed(0)}%`, pad.l - 6, py + 4);
    }
    const barW = pw / gh.bin_centers.length;
    gh.bin_centers.forEach((bc, idx) => {
      const h = (gh.pct_counts[idx] / ymax) * ph;
      const x = pad.l + idx * barW;
      ctx.fillStyle = bc <= 1.0 ? (th.dark ? "#38bdf8" : "#0b5cad") : "#dc2626";
      ctx.fillRect(x + 1, pad.t + ph - h, Math.max(barW - 2, 2), h);
    });
    for (let tick = 0; tick <= 3.0; tick += 0.5) {
      ctx.fillStyle = th.text; ctx.textAlign = "center";
      ctx.fillText(tick.toFixed(1), x2px(tick), H - pad.b + 14);
    }

    // Markers: γ=1.0, γ95, γ99.9 (clamp label X so right-edge markers never clip!)
    const drawMarker = (val, label, col) => {
      if (typeof val !== "number" || !Number.isFinite(val)) return;
      const px = x2px(val);
      ctx.strokeStyle = col; ctx.lineWidth = 1.6; ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, H - pad.b); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = col; ctx.font = "bold 10.5px sans-serif";
      if (px > W - pad.r - 36) {
        ctx.textAlign = "right";
        ctx.fillText(label, W - pad.r, pad.t - 5);
      } else if (px < pad.l + 32) {
        ctx.textAlign = "left";
        ctx.fillText(label, pad.l, pad.t - 5);
      } else {
        ctx.textAlign = "center";
        ctx.fillText(label, px, pad.t - 5);
      }
    };
    drawMarker(1.0, "γ=1.0", "#dc2626");
    drawMarker(g.gamma_95, `γ95=${fmt(g.gamma_95, 2)}`, "#0f766e");
    drawMarker(g.gamma_999, `γ99.9=${fmt(g.gamma_999, 2)}`, "#7c3aed");

    ctx.fillStyle = th.text; ctx.textAlign = "center"; ctx.font = "bold 11px sans-serif";
    ctx.fillText("Gamma Index Value (γ)", pad.l + pw / 2, H - 5);
  }

  function renderDvhChart() {
    const cv = $("cvDvh");
    if (!cv || !state.data?.global_dvh) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    const th = _chartTheme();
    ctx.fillStyle = th.bg; ctx.fillRect(0, 0, W, H);

    const gdvh = state.data.global_dvh;
    const rois = state.data.roi_metrics || [];
    const pad = { l: 46, r: 18, t: 20, b: 34 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const xmax = gdvh.dose_gy[gdvh.dose_gy.length - 1] || 1.0;
    const x2px = (v) => pad.l + (v / xmax) * pw;
    const y2px = (v) => pad.t + ph - (v / 100.0) * ph;

    ctx.strokeStyle = th.grid; ctx.lineWidth = 1; ctx.fillStyle = th.text; ctx.font = "11px sans-serif";
    for (let p = 0; p <= 100; p += 25) {
      const py = y2px(p);
      ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(W - pad.r, py); ctx.stroke();
      ctx.textAlign = "right"; ctx.fillText(`${p}%`, pad.l - 6, py + 4);
    }
    for (let i = 0; i <= 4; i++) {
      const dv = (xmax * i) / 4, px = x2px(dv);
      ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, H - pad.b); ctx.stroke();
      ctx.textAlign = "center"; ctx.fillText(dv.toFixed(1), px, H - pad.b + 14);
    }

    const drawPair = (xs, rYs, eYs, col, lw) => {
      for (const [arr, dashed] of [[rYs, false], [eYs, true]]) {
        ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dashed ? [5, 3] : []);
        ctx.beginPath();
        xs.forEach((x, i) => {
          const px = x2px(x), py = y2px(arr[i]);
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        });
        ctx.stroke(); ctx.setLineDash([]);
      }
    };

    if (rois.length) {
      rois.forEach((r, idx) => {
        const col = `rgb(${r.color_rgb.join(",")})`;
        drawPair(r.dvh_dose_gy, r.dvh_ref_pct, r.dvh_eval_pct, col, 2.0);
        // Inline compact legend
        ctx.fillStyle = col; ctx.fillRect(W - 155, pad.t + 6 + idx * 15, 10, 8);
        ctx.fillStyle = th.text; ctx.textAlign = "left"; ctx.font = "10.5px sans-serif";
        ctx.fillText(r.name.slice(0, 18), W - 140, pad.t + 14 + idx * 15);
      });
    } else {
      drawPair(gdvh.dose_gy, gdvh.ref_pct, gdvh.eval_pct, th.dark ? "#38bdf8" : "#0b5cad", 2.2);
    }

    ctx.fillStyle = th.text; ctx.textAlign = "center"; ctx.font = "bold 11px sans-serif";
    ctx.fillText("Dose (Gy) — Solid: Reference · Dashed: Evaluated", pad.l + pw / 2, H - 5);
  }

  // ---------- Populate UI from Result ----------
  function renderResult(resp) {
    state.sessionId = resp.session_id;
    state.data = resp;
    state.slice = resp.initial_slice;
    state.activePlane = resp.initial_slice.plane;
    state.crossRow = Math.floor(resp.initial_slice.shape[0] / 2);
    state.crossCol = Math.floor(resp.initial_slice.shape[1] / 2);
    if (state.profileAxis === "line") {
      state.profileAxis = "h";
      document.querySelectorAll(".prof-btn").forEach((b) => b.classList.toggle("active", b.dataset.axis === "h"));
    }

    const g = resp.primary_gamma, d = resp.primary_dci, f = resp.clinical_flags, dd = resp.dose_diff_stats;

    // Top Traffic-Light Verdict Pill
    const pill = $("topVerdictPill");
    pill.className = "verdict-pill " + (g.gamma_pass_rate >= 95 ? "verdict-pass" : g.gamma_pass_rate >= 90 ? "verdict-warn" : "verdict-fail");
    pill.textContent = g.gamma_pass_rate >= 95 ? `PASS · ${fmt(g.gamma_pass_rate, 1)}%` : g.gamma_pass_rate >= 90 ? `BORDERLINE · ${fmt(g.gamma_pass_rate, 1)}%` : `ACTION · ${fmt(g.gamma_pass_rate, 1)}%`;

    $("kpiGammaCrit").textContent = `${g.dd_pct}%/${g.dta_mm} mm`;
    $("kpiGpr").textContent = `${fmt(g.gamma_pass_rate, 2)}%`;
    $("kpiGammaSub").textContent = `${f.tg218_status} · ${g.n_evaluated.toLocaleString()} pts (${g.elapsed_ms} ms)`;
    const gCard = $("kpiGammaCard");
    gCard.className = "kpi-card " + (g.gamma_pass_rate >= 95 ? "status-ok" : g.gamma_pass_rate >= 90 ? "status-warn" : "status-danger");

    $("kpiGammaTail").textContent = `${fmt(g.gamma_95, 3)} / ${fmt(g.gamma_999, 3)} / ${fmt(g.max_gamma, 2)}`;
    $("kpiGammaEngine").textContent = `+Hot ${fmt(g.pct_hot_fail, 2)}% · −Cold ${fmt(g.pct_cold_fail, 2)}% · ${g.backend}`;

    $("kpiDciCrit").textContent = `δD=${d.delta_d_pct}%`;
    $("kpiDci").textContent = `${fmt(d.dci_pass_rate, 1)}% | ${fmt(d.p95_dci, 3)}`;
    $("kpiDciSub").textContent = `L/M/H: ${fmt(d.low_dose_pr, 0)}/${fmt(d.mid_dose_pr, 0)}/${fmt(d.high_dose_pr, 0)}% · <5 shells: ${d.n_low_shell} · ${d.elapsed_ms} ms`;
    $("kpiDciCard").className = "kpi-card " + (f.dci_flag ? "status-warn" : "status-ok");

    $("kpiConcordance").textContent = f.discordance_class;
    $("kpiDiffSub").textContent = `Signed ΔD=${fmt(dd.mean_signed_diff_pct, 2)}% · RMSE=${fmt(dd.rmse_pct, 2)}%`;

    const orientStr = resp.registration.orientation_ops?.length ? ` · Orient: ${resp.registration.orientation_ops.join(", ")}` : "";
    $("caseMetaSummary").textContent =
      `${resp.case_id} (${resp.analysis_ndim}D) · ${resp.registration.mode}${orientStr} · ` +
      `RTDOSE: ${resp.rtdose.source_format} [${resp.rtdose.shape.join("×")}] · Meas: ${resp.measurement.detector_model} [${resp.measurement.shape.join("×")}]`;

    // TG-218 Before-vs-After Shift Transparency Banner
    const sb = $("shiftAuditBanner");
    if (resp.unshifted_comparison) {
      const uc = resp.unshifted_comparison;
      sb.innerHTML =
        `<strong>TG-218 Before-vs-After Shift Audit:</strong> Shift [${uc.applied_shift_mm.join(", ")}] mm → ` +
        `GPR <strong>${uc.unshifted_gpr_pct}% → ${uc.shifted_gpr_pct}%</strong> (${uc.delta_gpr_pp >= 0 ? "+" : ""}${uc.delta_gpr_pp} pp) · ` +
        `DCI-PR <strong>${uc.unshifted_dci_pr_pct}% → ${uc.shifted_dci_pr_pct}%</strong> (${uc.delta_dci_pr_pp >= 0 ? "+" : ""}${uc.delta_dci_pr_pp} pp)`;
      sb.classList.remove("hidden");
    } else sb.classList.add("hidden");

    const wb = $("warningBanner");
    if (resp.warnings?.length) {
      wb.innerHTML = "<strong>Physics / Parser Notices:</strong> " + resp.warnings.join(" · ");
      wb.classList.remove("hidden");
    } else wb.classList.add("hidden");

    ["btnExportPdf", "btnExportXlsx", "btnExportCsv", "btnExportJson"].forEach((id) => { $(id).disabled = false; });

    const nav = $("sliceNavBar");
    if (resp.analysis_ndim === 3) { nav.classList.remove("hidden"); syncSliceBar(resp.initial_slice); }
    else nav.classList.add("hidden");

    $("dciAdvisoryNote").textContent = `${f.sparse_shell_warning} ${f.high_dose_advisory}`;

    // Tables
    $("tblMultiGamma").querySelector("tbody").innerHTML = (resp.multi_gamma || []).map((r) => `
      <tr>
        <td><strong>${r.dd_pct}% / ${r.dta_mm} mm</strong></td>
        <td><strong>${fmt(r.gamma_pass_rate, 2)}</strong></td>
        <td>${fmt(r.mean_gamma, 3)}</td><td>${fmt(r.gamma_95, 3)}</td>
        <td>${fmt(r.gamma_999, 3)}</td><td>${fmt(r.max_gamma, 3)}</td>
        <td>+${fmt(r.pct_hot_fail, 2)} / −${fmt(r.pct_cold_fail, 2)}</td>
        <td>${fmt(r.elapsed_ms, 1)}</td>
      </tr>`).join("");

    $("tblMultiDci").querySelector("tbody").innerHTML = (resp.multi_dci || []).map((r) => `
      <tr>
        <td><strong>${r.delta_d_pct}%</strong></td>
        <td><strong>${fmt(r.dci_pass_rate, 2)}</strong></td>
        <td>${fmt(r.low_dose_pr, 1)} / ${fmt(r.mid_dose_pr, 1)} / ${fmt(r.high_dose_pr, 1)}</td>
        <td>${fmt(r.mean_dci, 3)}</td><td>${fmt(r.p95_dci, 3)}</td>
        <td>${r.n_low_shell}</td><td>${r.n_inf}</td>
      </tr>`).join("");

    // RTSTRUCT ROI Table
    const rois = resp.roi_metrics || [];
    $("roiCountBadge").textContent = `${rois.length} ROIs`;
    $("tblRois").querySelector("tbody").innerHTML = rois.length ? rois.map((r) => `
      <tr>
        <td><span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:rgb(${r.color_rgb.join(",")});margin-right:6px"></span><strong>${r.name}</strong></td>
        <td>${r.roi_type}</td><td>${fmt(r.volume_cc, 1)}</td>
        <td><strong>${fmt(r.gpr_pct, 2)}</strong></td>
        <td>${fmt(r.gamma_95, 3)} / ${fmt(r.gamma_999, 3)}</td>
        <td>${fmt(r.dci_pr_pct, 1)}</td><td>${fmt(r.dci_95, 3)}</td>
        <td>${fmt(r.ref_d95_gy, 2)} / ${fmt(r.ref_dmean_gy, 2)} Gy</td>
        <td>${r.delta_d95_pct == null ? "—" : `${r.delta_d95_pct >= 0 ? "+" : ""}${fmt(r.delta_d95_pct, 2)}%`}</td>
        <td>${r.delta_dmean_pct == null ? "—" : `${r.delta_dmean_pct >= 0 ? "+" : ""}${fmt(r.delta_dmean_pct, 2)}%`}</td>
      </tr>`).join("") : '<tr><td colspan="10" class="empty-cell">No RTSTRUCT ROIs loaded (upload a DICOM RTSTRUCT or click the "3D + ROI" Demo).</td></tr>';

    // RTPLAN
    const rp = resp.rtplan;
    const beamBody = $("tblBeams").querySelector("tbody");
    if (rp) {
      $("rtplanBox").innerHTML =
        `<strong>Plan:</strong> ${rp.plan_label} &nbsp;|&nbsp; <strong>Technique:</strong> ${rp.delivery_technique} &nbsp;|&nbsp; ` +
        `<strong>Beams:</strong> ${rp.n_beams} &nbsp;|&nbsp; <strong>Total MU:</strong> ${fmt(rp.total_mu, 1)} &nbsp;|&nbsp; ` +
        `<strong>Rx:</strong> ${fmt(rp.prescription_dose_gy, 2)} Gy (${rp.n_fractions ?? "—"} fx) &nbsp;|&nbsp; ` +
        `<strong>Isocenter:</strong> ${rp.primary_isocenter_mm ? rp.primary_isocenter_mm.join(", ") + " mm" : "—"}`;
      beamBody.innerHTML = (rp.beams || []).map((b) => `
        <tr>
          <td>${b.beam_number}</td><td>${b.beam_name}</td><td>${b.technique}</td><td>${b.energy_mv}</td>
          <td>${b.gantry_start_deg === b.gantry_stop_deg ? fmt(b.gantry_start_deg, 1) : `${fmt(b.gantry_start_deg, 1)}→${fmt(b.gantry_stop_deg, 1)}`}</td>
          <td>${fmt(b.collimator_deg, 1)}</td><td>${b.n_control_points}</td><td>${fmt(b.meterset_mu, 1)}</td>
          <td>${fmt(b.beam_dose_gy, 3)}</td><td>${b.mlc_leaf_pairs ?? "—"}</td>
        </tr>`).join("");
    } else {
      $("rtplanBox").textContent = `No DICOM RTPLAN attached. Registration: ${resp.registration.mode} | Applied Shift: [${resp.registration.applied_shift_mm.join(", ")}] mm.`;
      beamBody.innerHTML = '<tr><td colspan="10" class="empty-cell">No RTPLAN beam table loaded.</td></tr>';
    }

    renderAllMaps();
    renderDciChart("cvDciQuick");
    renderDciChart("cvDciFull");
    renderGammaHistogram();
    renderDvhChart();
    updateCursorReadout(state.crossRow, state.crossCol);
  }

  function syncSliceBar(sl) {
    const slider = $("sliceSlider");
    slider.min = 0; slider.max = Math.max(0, sl.n_slices - 1); slider.value = sl.slice_index;
    $("sliceIdxLabel").textContent = `${sl.slice_index + 1} / ${sl.n_slices}`;
    $("sliceCoordLabel").textContent = `${sl.slice_coord_mm.toFixed(1)} mm`;
    document.querySelectorAll(".plane-btn").forEach((b) => b.classList.toggle("active", b.dataset.plane === sl.plane));
  }

  function updateCursorReadout(r, c) {
    const sl = state.slice;
    if (!sl || r === null || c === null) return;
    const x = sl.h_axis_mm[c], y = sl.v_axis_mm[r];
    const d1 = sl.ref_dose[r][c], d2 = sl.eval_dose[r][c], df = sl.diff_pct[r][c];
    const gm = state.gammaMode === "signed" ? sl.gamma_signed[r][c] : sl.gamma_map[r][c];
    $("cursorReadout").textContent =
      `(${sl.h_label.split(" ")[0]}=${fmt(x, 1)}, ${sl.v_label.split(" ")[0]}=${fmt(y, 1)} mm) | ` +
      `Ref=${fmt(d1, 3)} Gy | Eval=${fmt(d2, 3)} Gy | ΔD=${fmt(df, 2)}% | ${state.gammaMode === "signed" ? "±γ" : "γ"}=${fmt(gm, 3)}`;
  }

  // ---------- API Calls (Dual-Mode: Local FastAPI/Numba OR 100% Browser-Local Engine) ----------
  const _yieldFrame = () => new Promise((r) => setTimeout(r, 16));

  async function runDemo(presetId) {
    state.lastPreset = presetId;
    const btn = $("runAnalysisBtn"); btn.disabled = true;
    setStatus(`Computing ${presetId}...`);
    try {
      let body;
      if (state.useLocal) {
        await _yieldFrame();
        body = window.DCIQALocalEngine.runDemo(presetId, collectConfig());
      } else {
        const fd = new FormData();
        fd.append("config_json", JSON.stringify(collectConfig()));
        const r = await fetch(`/api/demo/${encodeURIComponent(presetId)}`, { method: "POST", body: fd });
        body = await r.json();
        if (!r.ok) throw new Error(body.detail || "Demo failed");
      }
      renderResult(body);
      setStatus(`Done: ${body.case_id} (${body.analysis_ndim}D) · γ ${body.primary_gamma.elapsed_ms} ms + DCI ${body.primary_dci.elapsed_ms} ms.`);
    } catch (err) { setStatus(err.message, true); }
    finally { btn.disabled = false; }
  }

  async function runFileAnalysis() {
    const rtdFiles = $("rtdoseInput").files, measFiles = $("measInput").files;
    const rtpFiles = $("rtplanInput").files, rtsFiles = $("rtstructInput").files;
    if ((!rtdFiles?.length) && (!measFiles?.length) && state.lastPreset) return runDemo(state.lastPreset);
    if (!rtdFiles?.length || !measFiles?.length) {
      setStatus("Upload both RTDOSE and Measurement files (or click a Demo button).", true);
      return;
    }
    const btn = $("runAnalysisBtn"); btn.disabled = true;
    setStatus("Parsing vendor files and computing Signed Gamma + DCI...");
    try {
      let body;
      if (state.useLocal) {
        await _yieldFrame();
        body = await window.DCIQALocalEngine.analyzeFiles(
          rtdFiles, measFiles,
          rtpFiles?.length ? rtpFiles[0] : null,
          rtsFiles?.length ? rtsFiles[0] : null,
          $("caseIdInput").value || "PSQA_Case",
          collectConfig(),
        );
      } else {
        const fd = new FormData();
        for (const f of rtdFiles) fd.append("rtdose_files", f);
        for (const f of measFiles) fd.append("measurement_files", f);
        if (rtpFiles?.length) fd.append("rtplan_file", rtpFiles[0]);
        if (rtsFiles?.length) fd.append("rtstruct_file", rtsFiles[0]);
        fd.append("case_id", $("caseIdInput").value || "PSQA_Case");
        fd.append("config_json", JSON.stringify(collectConfig()));
        const r = await fetch("/api/analyze", { method: "POST", body: fd });
        body = await r.json();
        if (!r.ok) throw new Error(body.detail || "Analysis failed");
      }
      state.lastPreset = null;
      renderResult(body);
      setStatus(`Done: ${body.case_id} (${body.analysis_ndim}D) · γ ${body.primary_gamma.elapsed_ms} ms + DCI ${body.primary_dci.elapsed_ms} ms.`);
    } catch (err) { setStatus(err.message, true); }
    finally { btn.disabled = false; }
  }

  async function runBatchCohort() {
    const btn = $("btnRunBatchDemo"); btn.disabled = true; btn.textContent = "Running Cohort...";
    try {
      let body;
      if (state.useLocal) {
        await _yieldFrame();
        body = window.DCIQALocalEngine.runBatchDemo(collectConfig());
      } else {
        const fd = new FormData();
        fd.append("config_json", JSON.stringify(collectConfig()));
        const r = await fetch("/api/batch-demo", { method: "POST", body: fd });
        body = await r.json();
      }
      const tbody = $("tblBatch").querySelector("tbody");
      tbody.innerHTML = (body.cases || []).map((c) => {
        const pcls = c.gpr_pct >= 95 ? "pill-ok" : c.gpr_pct >= 90 ? "pill-warn" : "pill-fail";
        return `<tr class="batch-row" data-preset="${c.preset_id}">
          <td><strong>${c.case_id}</strong></td><td>${c.ndim}</td><td>${c.vendor} (${c.detector.slice(0, 26)})</td>
          <td><strong>${fmt(c.gpr_pct, 2)}</strong></td><td>${fmt(c.gamma_95, 3)} / ${fmt(c.gamma_999, 3)}</td>
          <td>+${fmt(c.pct_hot_fail, 2)} / −${fmt(c.pct_cold_fail, 2)}</td>
          <td>${fmt(c.dci_pr_pct, 1)}</td><td>${fmt(c.dci_95, 3)}</td>
          <td><span class="pill-sm ${pcls}">${c.tg218_status.split(" ")[0]}</span></td>
          <td>${c.discordance}</td><td>${c.runtime_ms}</td>
        </tr>`;
      }).join("");
      tbody.querySelectorAll(".batch-row").forEach((tr) => {
        tr.addEventListener("click", async () => {
          switchView("viewSpatial");
          await runDemo(tr.dataset.preset);
        });
      });
    } finally {
      btn.disabled = false; btn.textContent = "Run 4-Vendor Demo Cohort Now";
    }
  }

  async function fetchSlice(plane, index = null) {
    if (!state.sessionId) return;
    let sl;
    if (state.useLocal) {
      sl = window.DCIQALocalEngine.getSlice(state.sessionId, plane, index);
    } else {
      const q = new URLSearchParams({ plane });
      if (index !== null) q.set("index", String(index));
      const r = await fetch(`/api/session/${state.sessionId}/slice?${q.toString()}`);
      if (!r.ok) return;
      sl = await r.json();
    }
    state.slice = sl; state.activePlane = sl.plane;
    state.crossRow = Math.min(state.crossRow ?? Math.floor(sl.shape[0] / 2), sl.shape[0] - 1);
    state.crossCol = Math.min(state.crossCol ?? Math.floor(sl.shape[1] / 2), sl.shape[1] - 1);
    syncSliceBar(sl);
    renderAllMaps();
    updateCursorReadout(state.crossRow, state.crossCol);
  }

  function switchView(viewId) {
    document.querySelectorAll(".vtab-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === viewId));
    document.querySelectorAll(".view-pane").forEach((p) => p.classList.toggle("active", p.id === viewId));
    if (viewId === "viewAnalytics") {
      renderGammaHistogram(); renderDvhChart(); renderDciChart("cvDciFull");
    }
  }

  function wireDropZone(zoneId, inputId, statusId) {
    const zone = $(zoneId), inp = $(inputId), st = $(statusId);
    const upd = () => {
      if (!inp.files?.length) return;
      const names = Array.from(inp.files).map((f) => f.name);
      st.textContent = names.length === 1 ? names[0] : `${names.length} files`;
    };
    inp.addEventListener("change", upd);
    zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("dragover"); });
    zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
    zone.addEventListener("drop", (e) => {
      e.preventDefault(); zone.classList.remove("dragover");
      if (e.dataTransfer?.files?.length) { inp.files = e.dataTransfer.files; upd(); }
    });
  }

  function wireCanvasInteraction(canvasId) {
    const cv = $(canvasId);
    if (!cv) return;
    const getRC = (e) => {
      const sl = state.slice;
      if (!sl) return null;
      const rect = cv.getBoundingClientRect();
      const fx = Math.max(0, Math.min(0.9999, (e.clientX - rect.left) / rect.width));
      const fy = Math.max(0, Math.min(0.9999, (e.clientY - rect.top) / rect.height));
      return { r: sl.shape[0] - 1 - Math.floor(fy * sl.shape[0]), c: Math.floor(fx * sl.shape[1]) };
    };
    cv.addEventListener("mousedown", (e) => {
      const rc = getRC(e); if (!rc) return;
      state.isDragging = true; state.dragStart = rc; state.dragEnd = rc;
    });
    cv.addEventListener("mousemove", (e) => {
      const rc = getRC(e); if (!rc) return;
      updateCursorReadout(rc.r, rc.c);
      if (state.isDragging) {
        state.dragEnd = rc;
        if (Math.hypot(rc.r - state.dragStart.r, rc.c - state.dragStart.c) >= 2) {
          state.profileAxis = "line";
          document.querySelectorAll(".prof-btn").forEach((b) => b.classList.toggle("active", b.dataset.axis === "line"));
          renderAllMaps();
        }
      }
    });
    const finishDrag = (e) => {
      if (!state.isDragging) return;
      state.isDragging = false;
      const rc = getRC(e) || state.dragEnd;
      if (!rc) return;
      if (Math.hypot(rc.r - state.dragStart.r, rc.c - state.dragStart.c) < 2) {
        // Simple click -> lock crosshair
        state.crossRow = rc.r; state.crossCol = rc.c;
        if (state.profileAxis === "line") {
          state.profileAxis = "h";
          document.querySelectorAll(".prof-btn").forEach((b) => b.classList.toggle("active", b.dataset.axis === "h"));
        }
      } else {
        state.dragEnd = rc;
      }
      renderAllMaps();
      updateCursorReadout(rc.r, rc.c);
    };
    cv.addEventListener("mouseup", finishDrag);
    cv.addEventListener("mouseleave", () => { state.isDragging = false; });
  }

  async function init() {
    wireDropZone("dropRtdose", "rtdoseInput", "rtdoseStatus");
    wireDropZone("dropMeas", "measInput", "measStatus");
    wireDropZone("dropRtplan", "rtplanInput", "rtplanStatus");
    wireDropZone("dropRtstruct", "rtstructInput", "rtstructStatus");
    ["cvRef", "cvEval", "cvDiff", "cvGamma", "cvFusion", "cvGammaLarge"].forEach(wireCanvasInteraction);

    $("drawerToggle").addEventListener("click", () => {
      const collapsed = $("workspaceShell").classList.toggle("drawer-collapsed");
      $("drawerToggle").textContent = collapsed ? "▶ Controls" : "◀ Controls";
    });

    // Clinical Protocol Ribbon quick-presets
    document.querySelectorAll(".proto-btn").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll(".proto-btn").forEach((x) => x.classList.toggle("active", x === b));
        $("ddPct").value = b.dataset.dd;
        $("dtaMm").value = b.dataset.dta;
        $("threshPct").value = b.dataset.th;
        runFileAnalysis();
      });
    });

    // Detector Orientation Quick-Toolbar
    $("btnFlipX").addEventListener("click", () => { state.flipX = !state.flipX; $("btnFlipX").classList.toggle("active", state.flipX); });
    $("btnFlipY").addEventListener("click", () => { state.flipY = !state.flipY; $("btnFlipY").classList.toggle("active", state.flipY); });
    $("btnRot90").addEventListener("click", () => {
      state.rot90K = (state.rot90K + 1) % 4;
      $("rot90Lbl").textContent = `${state.rot90K * 90}°`;
      $("btnRot90").classList.toggle("active", state.rot90K !== 0);
    });
    $("btnResetGeom").addEventListener("click", () => {
      state.flipX = false; state.flipY = false; state.rot90K = 0;
      $("btnFlipX").classList.remove("active"); $("btnFlipY").classList.remove("active");
      $("btnRot90").classList.remove("active"); $("rot90Lbl").textContent = "0°";
      $("rotDeg").value = 0; $("shiftX").value = 0; $("shiftY").value = 0; $("shiftZ").value = 0;
      $("autoAlign").checked = false;
    });

    // Spatial Map Controls
    document.querySelectorAll("[data-gmode]").forEach((b) => {
      b.addEventListener("click", () => {
        state.gammaMode = b.dataset.gmode;
        document.querySelectorAll("[data-gmode]").forEach((x) => x.classList.toggle("active", x === b));
        renderAllMaps(); updateCursorReadout(state.crossRow, state.crossCol);
      });
    });
    document.querySelectorAll("[data-layout]").forEach((b) => {
      b.addEventListener("click", () => {
        state.layoutMode = b.dataset.layout;
        document.querySelectorAll("[data-layout]").forEach((x) => x.classList.toggle("active", x === b));
        $("quadGrid").classList.toggle("hidden", state.layoutMode !== "quad");
        $("fusionGrid").classList.toggle("hidden", state.layoutMode !== "fusion");
        renderAllMaps();
      });
    });
    $("curtainSlider").addEventListener("input", (e) => {
      state.curtainPct = parseInt(e.target.value, 10);
      renderSplitCurtainFusion();
    });
    $("chkIsodose").addEventListener("change", (e) => { state.showIsodose = e.target.checked; renderAllMaps(); });
    $("chkMultiDci").addEventListener("change", (e) => { state.showMultiDci = e.target.checked; renderDciChart("cvDciQuick"); });

    // Views, Profiles, 3D Slices, Theme, Exports
    document.querySelectorAll(".vtab-btn").forEach((b) => b.addEventListener("click", () => switchView(b.dataset.view)));
    document.querySelectorAll(".demo-btn").forEach((b) => b.addEventListener("click", () => runDemo(b.dataset.demo)));
    $("runAnalysisBtn").addEventListener("click", runFileAnalysis);
    $("btnRunBatchDemo").addEventListener("click", runBatchCohort);

    document.querySelectorAll(".plane-btn").forEach((b) => b.addEventListener("click", () => fetchSlice(b.dataset.plane, null)));
    let sliceTimer = null;
    $("sliceSlider").addEventListener("input", (e) => {
      const idx = parseInt(e.target.value, 10);
      if (sliceTimer) clearTimeout(sliceTimer);
      sliceTimer = setTimeout(() => fetchSlice(state.activePlane, idx), 30);
    });

    document.querySelectorAll(".prof-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.profileAxis = b.dataset.axis;
        document.querySelectorAll(".prof-btn").forEach((x) => x.classList.toggle("active", x === b));
        renderAllMaps();
      });
    });

    $("themeToggle").addEventListener("click", () => {
      const isDark = document.body.classList.toggle("dark");
      $("themeToggle").textContent = isDark ? "Light Mode" : "Dark Mode";
      renderDciChart("cvDciQuick"); renderDciChart("cvDciFull");
      renderProfileChart(); renderGammaHistogram(); renderDvhChart();
    });

    const dl = (fmtName) => {
      if (!state.sessionId) return;
      if (state.useLocal) window.DCIQALocalEngine.exportSession(state.sessionId, fmtName);
      else window.location.href = `/api/session/${state.sessionId}/export/${fmtName}`;
    };
    $("btnExportPdf").addEventListener("click", () => dl("pdf"));
    $("btnExportXlsx").addEventListener("click", () => dl("xlsx"));
    $("btnExportCsv").addEventListener("click", () => dl("csv"));
    $("btnExportJson").addEventListener("click", () => dl("json"));

    // Auto-detect FastAPI backend vs 100% Browser-Local GitHub Pages static mode (zero 404 noise on static hosts!)
    const staticHost = window.location.protocol === "file:" || /(github\.io|thanhtaiduong\.com)$/i.test(window.location.hostname);
    let h = null;
    if (!staticHost) {
      try {
        const ctrl = new AbortController();
        const tm = setTimeout(() => ctrl.abort(), 1200);
        const hr = await fetch("/api/health", { signal: ctrl.signal });
        clearTimeout(tm);
        if (hr.ok) {
          const j = await hr.json();
          if (j && j.status === "ok") h = j;
        }
      } catch (_) { h = null; }
    }
    if (h) {
      state.useLocal = false;
      $("engineBadge").textContent = h.numba_accelerated ? "Offline · Numba JIT" : "Offline · Python";
    } else if (window.DCIQALocalEngine) {
      state.useLocal = true;
      h = window.DCIQALocalEngine.health();
      $("engineBadge").textContent = "Browser-Local · Zero Upload";
    } else {
      setStatus("Engine failed to initialize.", true);
      return;
    }
    $("tblFormats").querySelector("tbody").innerHTML = (h.supported_formats || []).map((f) => `
      <tr><td><strong>${f.vendor}</strong></td><td style="text-align:left;white-space:normal">${f.formats}</td><td><code>${f.extensions}</code></td></tr>
    `).join("");

    await runDemo("vmat_3d_dicom");
  }

  window.addEventListener("DOMContentLoaded", init);
})();
