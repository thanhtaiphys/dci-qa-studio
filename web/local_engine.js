/* DCI-QA Studio v2.0 Pro — 100% Browser-Local Physics Engine & Multi-Vendor Parsers
 * Runs identically offline on GitHub Pages (zero server, zero file upload over internet).
 * Implements:
 *   - 2D On-the-Fly Bilinear Signed & Unsigned Gamma (0.10 mm sub-pixel Wendling early-exit)
 *   - 3D On-the-Fly Trilinear Signed & Unsigned Gamma (O(1) register memory, exact endpoint-aligned)
 *   - Exact O(N + K) Histogram-Prefix Linear DCI (Asymmetric Eq. 1, Symmetric Eq. 2, Reversed)
 *   - Multi-Vendor Parsers: DICOM RT (RTDOSE 2D/3D multi-beam, RTPLAN, RTSTRUCT, RTIMAGE EPID),
 *     IBA (.csv/.opg/.asc), PTW (.mcc/.xcc XML), Sun Nuclear (.txt/.snc/.acm), ScandiDos Delta4 (.txt/.csv)
 *   - Registration, 3D->2D Slicing, Flip/Rot90/Fine-Rot, 2D/3D Auto-Align + TG-218 Before/After Audit
 *   - Per-ROI RTSTRUCT Axial Polygon Rasterizer, Cumulative DVH/DAH, and Client-Side PDF/Excel/CSV/JSON Exports
 */
(function () {
  "use strict";

  const SUPPORTED_FORMATS = [
    { vendor: "DICOM RT", formats: "RTDOSE (2D/3D, multi-beam auto-sum, preamble-less TPS), RTPLAN (beams/arcs/MU/MLC/iso), RTSTRUCT (PTV/OAR per-ROI Gamma, DCI & DVH), RTIMAGE (EPID)", extensions: ".dcm, .ima" },
    { vendor: "IBA Dosimetry", formats: "myQA Patients CSV, OmniPro-I'mRT OPG, MatriXX Resolution/Evolution/FFF planar exports", extensions: ".csv, .opg, .asc, .txt" },
    { vendor: "PTW-Freiburg", formats: "VeriSoft / OCTAVIUS 2D/4D MCC, Mephysto/OCTAVIUS XCC XML (1,405/729 chambers), VeriSoft CSV/TXT", extensions: ".mcc, .xcc, .csv, .txt" },
    { vendor: "Sun Nuclear (SNC)", formats: "MapCHECK / MapCHECK 2 / 3 / SRS MapCHECK ASCII, ArcCHECK / 3DVH unwrapped exports", extensions: ".txt, .snc, .acm, .csv" },
    { vendor: "ScandiDos AB", formats: "Delta4 / Delta4+ diode wing ASCII & CSV planar exports", extensions: ".txt, .csv" },
    { vendor: "Open / Research", formats: "Generic 2D axis-header CSV/TSV/TXT", extensions: ".csv, .tsv, .txt" },
  ];

  const DEMO_PRESETS = [
    { id: "iba_2d_passing", title: "IBA MatriXX 2D — Clinical Passing VMAT", dimension: "2D", vendor: "IBA Dosimetry" },
    { id: "mapcheck_2d_focal", title: "Sun Nuclear MapCHECK 2D — Focal +14% Hot Spot", dimension: "2D", vendor: "Sun Nuclear Corporation" },
    { id: "ptw_mcc_2d_drift", title: "PTW OCTAVIUS 2D — Output +2.4% Drift & 1.8 mm Shift", dimension: "2D", vendor: "PTW-Freiburg" },
    { id: "vmat_3d_dicom", title: "3D VMAT DICOM + Dual-Arc RTPLAN + PTV/OAR ROIs", dimension: "3D", vendor: "DICOM RTDOSE / RTPLAN / RTSTRUCT" },
  ];

  // =========================================================================
  // 1. Numeric Utilities & Deterministic PRNG
  // =========================================================================
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function makeNormalRng(seed) {
    const u = mulberry32(seed);
    let spare = null;
    return function () {
      if (spare !== null) { const v = spare; spare = null; return v; }
      let u1 = 0, u2 = 0;
      while (u1 <= 1e-12) u1 = u();
      u2 = u();
      const mag = Math.sqrt(-2.0 * Math.log(u1));
      spare = mag * Math.sin(2.0 * Math.PI * u2);
      return mag * Math.cos(2.0 * Math.PI * u2);
    };
  }
  function linspace(start, stop, n) {
    const out = new Float64Array(n);
    if (n <= 1) { if (n === 1) out[0] = start; return out; }
    const step = (stop - start) / (n - 1);
    for (let i = 0; i < n; i++) out[i] = start + i * step;
    return out;
  }
  function roundN(v, n = 4) {
    if (v === null || v === undefined || Number.isNaN(v)) return null;
    if (v === Infinity) return "Inf";
    if (v === -Infinity) return "-Inf";
    const p = Math.pow(10, n);
    return Math.round(v * p) / p;
  }
  function medianDiff(arr) {
    if (!arr || arr.length < 2) return 1.0;
    const d = [];
    for (let i = 1; i < arr.length; i++) d.push(Math.abs(arr[i] - arr[i - 1]));
    d.sort((a, b) => a - b);
    const m = d.length >> 1;
    return d.length % 2 ? d[m] : 0.5 * (d[m - 1] + d[m]);
  }
  function percentileSorted(sorted, pct) {
    const n = sorted.length;
    if (n === 0) return NaN;
    if (n === 1) return sorted[0];
    const pos = (pct / 100.0) * (n - 1);
    const lo = Math.floor(pos);
    const hi = Math.min(lo + 1, n - 1);
    const frac = pos - lo;
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
  }
  function findAxisIdx(axis, val) {
    const n = axis.length;
    if (n <= 1) return [0, 0, 0.0];
    if (val <= axis[0]) return [0, 0, 0.0];
    if (val >= axis[n - 1]) return [n - 1, n - 1, 0.0];
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (axis[mid] <= val) lo = mid; else hi = mid;
    }
    const span = axis[hi] - axis[lo];
    const w = span > 1e-12 ? (val - axis[lo]) / span : 0.0;
    return [lo, hi, w];
  }
  function gaussianKernel1D(sigma) {
    const r = Math.max(1, Math.ceil(3.0 * sigma));
    const k = new Float64Array(2 * r + 1);
    let s = 0;
    for (let i = -r; i <= r; i++) {
      const v = Math.exp(-(i * i) / (2.0 * sigma * sigma));
      k[i + r] = v; s += v;
    }
    for (let i = 0; i < k.length; i++) k[i] /= s;
    return { k, r };
  }
  function gaussianBlur2D(data, ny, nx, sigma) {
    const { k, r } = gaussianKernel1D(sigma);
    const tmp = new Float64Array(ny * nx);
    const out = new Float64Array(ny * nx);
    for (let y = 0; y < ny; y++) {
      const row = y * nx;
      for (let x = 0; x < nx; x++) {
        let acc = 0;
        for (let d = -r; d <= r; d++) {
          const xx = x + d < 0 ? 0 : (x + d >= nx ? nx - 1 : x + d);
          acc += data[row + xx] * k[d + r];
        }
        tmp[row + x] = acc;
      }
    }
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        let acc = 0;
        for (let d = -r; d <= r; d++) {
          const yy = y + d < 0 ? 0 : (y + d >= ny ? ny - 1 : y + d);
          acc += tmp[yy * nx + x] * k[d + r];
        }
        out[y * nx + x] = acc;
      }
    }
    return out;
  }
  function gaussianBlur3D(data, nz, ny, nx, sigma) {
    const { k, r } = gaussianKernel1D(sigma);
    const nxy = ny * nx;
    const t1 = new Float64Array(data.length);
    const t2 = new Float64Array(data.length);
    const out = new Float64Array(data.length);
    for (let z = 0; z < nz; z++) {
      for (let y = 0; y < ny; y++) {
        const base = z * nxy + y * nx;
        for (let x = 0; x < nx; x++) {
          let acc = 0;
          for (let d = -r; d <= r; d++) {
            const xx = x + d < 0 ? 0 : (x + d >= nx ? nx - 1 : x + d);
            acc += data[base + xx] * k[d + r];
          }
          t1[base + x] = acc;
        }
      }
    }
    for (let z = 0; z < nz; z++) {
      const zb = z * nxy;
      for (let y = 0; y < ny; y++) {
        for (let x = 0; x < nx; x++) {
          let acc = 0;
          for (let d = -r; d <= r; d++) {
            const yy = y + d < 0 ? 0 : (y + d >= ny ? ny - 1 : y + d);
            acc += t1[zb + yy * nx + x] * k[d + r];
          }
          t2[zb + y * nx + x] = acc;
        }
      }
    }
    for (let z = 0; z < nz; z++) {
      for (let idx = 0; idx < nxy; idx++) {
        let acc = 0;
        for (let d = -r; d <= r; d++) {
          const zz = z + d < 0 ? 0 : (z + d >= nz ? nz - 1 : z + d);
          acc += t2[zz * nxy + idx] * k[d + r];
        }
        out[z * nxy + idx] = acc;
      }
    }
    return out;
  }
  function resample2D(src, sy, sx, ty, tx, fillVal = 0.0) {
    const ny = sy.length, nx = sx.length;
    const my = ty.length, mx = tx.length;
    const out = new Float64Array(my * mx);
    const xIdx = new Array(mx);
    const xIn = new Uint8Array(mx);
    for (let i = 0; i < mx; i++) {
      if (tx[i] < sx[0] - 1e-9 || tx[i] > sx[nx - 1] + 1e-9) { xIn[i] = 0; }
      else { xIn[i] = 1; xIdx[i] = findAxisIdx(sx, tx[i]); }
    }
    for (let j = 0; j < my; j++) {
      const y = ty[j];
      if (y < sy[0] - 1e-9 || y > sy[ny - 1] + 1e-9) {
        if (fillVal !== 0) out.fill(fillVal, j * mx, (j + 1) * mx);
        continue;
      }
      const [y0, y1, wy] = findAxisIdx(sy, y);
      const r0 = y0 * nx, r1 = y1 * nx, rowOut = j * mx;
      for (let i = 0; i < mx; i++) {
        if (!xIn[i]) { out[rowOut + i] = fillVal; continue; }
        const [x0, x1, wx] = xIdx[i];
        const c0 = src[r0 + x0] * (1.0 - wx) + src[r0 + x1] * wx;
        const c1 = src[r1 + x0] * (1.0 - wx) + src[r1 + x1] * wx;
        out[rowOut + i] = c0 * (1.0 - wy) + c1 * wy;
      }
    }
    return out;
  }
  function resample3D(src, sz, sy, sx, tz, ty, tx, fillVal = 0.0) {
    const nz = sz.length, ny = sy.length, nx = sx.length, nxy = ny * nx;
    const mz = tz.length, my = ty.length, mx = tx.length, mxy = my * mx;
    const out = new Float64Array(mz * mxy);
    const xIdx = new Array(mx), xIn = new Uint8Array(mx);
    const yIdx = new Array(my), yIn = new Uint8Array(my);
    for (let i = 0; i < mx; i++) {
      if (tx[i] < sx[0] - 1e-9 || tx[i] > sx[nx - 1] + 1e-9) xIn[i] = 0;
      else { xIn[i] = 1; xIdx[i] = findAxisIdx(sx, tx[i]); }
    }
    for (let j = 0; j < my; j++) {
      if (ty[j] < sy[0] - 1e-9 || ty[j] > sy[ny - 1] + 1e-9) yIn[j] = 0;
      else { yIn[j] = 1; yIdx[j] = findAxisIdx(sy, ty[j]); }
    }
    for (let k = 0; k < mz; k++) {
      const z = tz[k];
      if (z < sz[0] - 1e-9 || z > sz[nz - 1] + 1e-9) {
        if (fillVal !== 0) out.fill(fillVal, k * mxy, (k + 1) * mxy);
        continue;
      }
      const [z0, z1, wz] = findAxisIdx(sz, z);
      const zb0 = z0 * nxy, zb1 = z1 * nxy, kBase = k * mxy;
      for (let j = 0; j < my; j++) {
        if (!yIn[j]) { if (fillVal !== 0) out.fill(fillVal, kBase + j * mx, kBase + (j + 1) * mx); continue; }
        const [y0, y1, wy] = yIdx[j];
        const r00 = zb0 + y0 * nx, r01 = zb0 + y1 * nx;
        const r10 = zb1 + y0 * nx, r11 = zb1 + y1 * nx;
        const oRow = kBase + j * mx;
        for (let i = 0; i < mx; i++) {
          if (!xIn[i]) { out[oRow + i] = fillVal; continue; }
          const [x0, x1, wx] = xIdx[i];
          const c00 = src[r00 + x0] * (1.0 - wx) + src[r00 + x1] * wx;
          const c01 = src[r01 + x0] * (1.0 - wx) + src[r01 + x1] * wx;
          const c10 = src[r10 + x0] * (1.0 - wx) + src[r10 + x1] * wx;
          const c11 = src[r11 + x0] * (1.0 - wx) + src[r11 + x1] * wx;
          const c0 = c00 * (1.0 - wy) + c01 * wy;
          const c1 = c10 * (1.0 - wy) + c11 * wy;
          out[oRow + i] = c0 * (1.0 - wz) + c1 * wz;
        }
      }
    }
    return out;
  }

  function makeDoseSummary(d) {
    let mx = -Infinity, mn = Infinity;
    for (let i = 0; i < d.dose.length; i++) {
      const v = d.dose[i];
      if (Number.isFinite(v)) { if (v > mx) mx = v; if (v < mn) mn = v; }
    }
    return {
      ndim: d.ndim,
      shape: d.shape,
      spacing_mm: d.spacing_mm.map((v) => roundN(v, 4)),
      x_range_mm: d.x_mm.length ? [roundN(d.x_mm[0], 2), roundN(d.x_mm[d.x_mm.length - 1], 2)] : [],
      y_range_mm: d.y_mm.length ? [roundN(d.y_mm[0], 2), roundN(d.y_mm[d.y_mm.length - 1], 2)] : [],
      z_range_mm: d.z_mm && d.z_mm.length ? [roundN(d.z_mm[0], 2), roundN(d.z_mm[d.z_mm.length - 1], 2)] : null,
      max_dose_gy: roundN(mx > -Infinity ? mx : 0, 5),
      min_dose_gy: roundN(mn < Infinity ? mn : 0, 5),
      source_format: d.source_format,
      vendor: d.vendor,
      detector_model: d.detector_model,
      original_dose_unit: d.original_dose_unit || "Gy",
      plane_orientation: d.plane_orientation || (d.ndim === 3 ? "3D" : "2D"),
      isocenter_mm: d.isocenter_mm || null,
      source_files: d.source_files || [],
      warnings: d.warnings || [],
      metadata: d.metadata || {},
    };
  }

  // =========================================================================
  // 2. Multi-Vendor Parsers (Pure JS — Zero PHI, Zero External Libraries)
  // =========================================================================
  function ensureAscending2D(xArr, yArr, mat, ny, nx) {
    let x = Float64Array.from(xArr), y = Float64Array.from(yArr);
    const out = new Float64Array(mat);
    if (nx > 1 && x[0] > x[nx - 1]) {
      x.reverse();
      for (let j = 0; j < ny; j++) {
        const base = j * nx;
        for (let i = 0; i < (nx >> 1); i++) {
          const t = out[base + i]; out[base + i] = out[base + nx - 1 - i]; out[base + nx - 1 - i] = t;
        }
      }
    }
    if (ny > 1 && y[0] > y[ny - 1]) {
      y.reverse();
      for (let j = 0; j < (ny >> 1); j++) {
        const b1 = j * nx, b2 = (ny - 1 - j) * nx;
        for (let i = 0; i < nx; i++) {
          const t = out[b1 + i]; out[b1 + i] = out[b2 + i]; out[b2 + i] = t;
        }
      }
    }
    return { x_mm: x, y_mm: y, dose: out };
  }

  function unitScaleGy(unitStr) {
    const u = (unitStr || "Gy").toLowerCase();
    if (u.includes("mgy")) return { scale: 1e-3, label: "mGy" };
    if (u.includes("cgy")) return { scale: 1e-2, label: "cGy" };
    return { scale: 1.0, label: "Gy" };
  }

  function parseIbaCsv(text, filename) {
    const lines = text.replace(/\r/g, "").split("\n");
    const hdr = lines[0] || ""; // Never store Name field (PHI-safe!)
    const lenMul = /length\s*unit\s*[:=]\s*cm/i.test(hdr) ? 10.0 : 1.0;
    const duMatch = hdr.match(/dose\s*unit\s*[:=]\s*([a-z]+)/i);
    const { scale, label } = unitScaleGy(duMatch ? duMatch[1] : "mGy");
    let xLineIdx = 1;
    while (xLineIdx < lines.length && !lines[xLineIdx].trim()) xLineIdx++;
    const xTokens = lines[xLineIdx].split(",").map((s) => s.trim()).filter((s) => s !== "");
    const xVals = xTokens.map((t) => parseFloat(t) * lenMul);
    const yVals = [], rows = [];
    for (let k = xLineIdx + 1; k < lines.length; k++) {
      const ln = lines[k].trim();
      if (!ln) continue;
      const parts = ln.split(",");
      if (parts.length < xVals.length + 1) continue;
      const yv = parseFloat(parts[0]);
      if (!Number.isFinite(yv)) continue;
      yVals.push(yv * lenMul);
      const r = new Float64Array(xVals.length);
      for (let i = 0; i < xVals.length; i++) r[i] = parseFloat(parts[i + 1]) * scale;
      rows.push(r);
    }
    if (!rows.length) throw new Error(`No dose rows found in IBA CSV: ${filename}`);
    const flat = new Float64Array(rows.length * xVals.length);
    rows.forEach((r, j) => flat.set(r, j * xVals.length));
    const asc = ensureAscending2D(xVals, yVals, flat, rows.length, xVals.length);
    const dx = medianDiff(asc.x_mm), dy = medianDiff(asc.y_mm);
    const sp = 0.5 * (dx + dy);
    const det = Math.abs(sp - 6.5) < 0.25 ? "IBA MatriXX Resolution (6.50 mm)" :
      Math.abs(sp - 7.62) < 0.25 ? "IBA MatriXX Evolution/FFF (7.62 mm)" :
        Math.abs(sp - 1.0) < 0.15 ? "IBA myQA TPS Plane (1.0 mm)" : `IBA Planar Matrix (${sp.toFixed(2)} mm)`;
    return {
      ndim: 2, dose: asc.dose, shape: [asc.y_mm.length, asc.x_mm.length],
      x_mm: asc.x_mm, y_mm: asc.y_mm, z_mm: null, spacing_mm: [dy, dx],
      source_format: "IBA myQA Patients CSV", vendor: "IBA Dosimetry", detector_model: det,
      original_dose_unit: label, plane_orientation: "2D Coronal/Planar",
      source_files: [filename], warnings: [], metadata: {},
    };
  }

  function parseIbaOpg(text, filename) {
    const lines = text.replace(/\r/g, "").split("\n");
    let dataUnit = "cGy", dataFactor = 1.0, lenMul = 10.0;
    let inBody = false, xVals = null;
    const yVals = [], rows = [];
    for (const raw of lines) {
      const s = raw.trim();
      if (!s) continue;
      if (/^<asciibody>/i.test(s)) { inBody = true; continue; }
      if (/^<\/asciibody>/i.test(s)) break;
      if (!inBody) {
        const um = s.match(/^data\s+unit\s*:\s*(.+)$/i);
        if (um) dataUnit = um[1].trim();
        const fm = s.match(/^data\s+factor\s*:\s*([\d.eE+-]+)/i);
        if (fm) dataFactor = parseFloat(fm[1]);
        continue;
      }
      if (/^x\s*[\[\(]/i.test(s)) {
        if (/mm/i.test(s.slice(0, 10))) lenMul = 1.0;
        const cleaned = s.replace(/^x\s*[\[\(][^\]\)]*[\]\)]\s*:?\s*/i, "");
        xVals = cleaned.split(/[\s,;]+/).map(Number).filter(Number.isFinite).map((v) => v * lenMul);
        continue;
      }
      if (/^y\s*[\[\(]/i.test(s)) continue;
      if (xVals && xVals.length) {
        const toks = s.split(/[\s,;]+/).map(Number).filter(Number.isFinite);
        if (toks.length >= xVals.length + 1) {
          yVals.push(toks[0] * lenMul);
          rows.push(toks.slice(1, xVals.length + 1));
        }
      }
    }
    if (!rows.length) throw new Error(`Could not parse IBA OPG body in ${filename}`);
    const { scale, label } = unitScaleGy(dataUnit);
    const flat = new Float64Array(rows.length * xVals.length);
    for (let j = 0; j < rows.length; j++)
      for (let i = 0; i < xVals.length; i++) flat[j * xVals.length + i] = rows[j][i] * dataFactor * scale;
    const asc = ensureAscending2D(xVals, yVals, flat, rows.length, xVals.length);
    const dx = medianDiff(asc.x_mm), dy = medianDiff(asc.y_mm);
    return {
      ndim: 2, dose: asc.dose, shape: [asc.y_mm.length, asc.x_mm.length],
      x_mm: asc.x_mm, y_mm: asc.y_mm, z_mm: null, spacing_mm: [dy, dx],
      source_format: "IBA OmniPro-I'mRT OPG", vendor: "IBA Dosimetry",
      detector_model: `IBA OmniPro Matrix (${asc.y_mm.length}×${asc.x_mm.length})`,
      original_dose_unit: label, plane_orientation: "2D Coronal/Planar",
      source_files: [filename], warnings: [], metadata: { data_factor: dataFactor },
    };
  }

  function parsePtwMcc(text, filename) {
    const lines = text.replace(/\r/g, "").split("\n");
    let det = "PTW 2D-ARRAY / OCTAVIUS", unit = "Gy";
    const scans = [];
    let curOff = null, inData = false, curPts = [];
    for (const raw of lines) {
      const s = raw.trim();
      if (!s) continue;
      const dm = s.match(/^DETECTOR\s*=\s*(.+)$/i); if (dm) det = `PTW ${dm[1].trim()}`;
      const um = s.match(/^DOSE_UNIT\s*=\s*(.+)$/i); if (um) unit = um[1].trim();
      const om = s.match(/^SCAN_OFFAXIS_(?:INPLANE|CROSSPLANE)\s*=\s*([\d.eE+-]+)/i);
      if (om) curOff = parseFloat(om[1]);
      if (/^BEGIN_DATA$/i.test(s)) { inData = true; curPts = []; continue; }
      if (/^END_DATA$/i.test(s)) {
        inData = false;
        if (curPts.length) scans.push({ off: curOff ?? scans.length, pts: curPts });
        continue;
      }
      if (inData) {
        const toks = s.split(/[\s,;]+/).map(Number).filter(Number.isFinite);
        if (toks.length >= 2) curPts.push([toks[0], toks[1]]);
      }
    }
    if (!scans.length) throw new Error(`No BEGIN_DATA scans in PTW MCC: ${filename}`);
    scans.sort((a, b) => a.off - b.off);
    const xSet = new Set();
    scans.forEach((sc) => sc.pts.forEach(([x]) => xSet.add(Math.round(x * 1000) / 1000)));
    const xVals = Array.from(xSet).sort((a, b) => a - b);
    const yVals = scans.map((sc) => sc.off);
    const { scale, label } = unitScaleGy(unit);
    const flat = new Float64Array(yVals.length * xVals.length);
    const xMap = new Map(xVals.map((v, i) => [v, i]));
    scans.forEach((sc, j) => {
      sc.pts.forEach(([x, d]) => {
        const idx = xMap.get(Math.round(x * 1000) / 1000);
        if (idx !== undefined) flat[j * xVals.length + idx] = d * scale;
      });
    });
    const asc = ensureAscending2D(xVals, yVals, flat, yVals.length, xVals.length);
    const dx = medianDiff(asc.x_mm), dy = medianDiff(asc.y_mm);
    return {
      ndim: 2, dose: asc.dose, shape: [asc.y_mm.length, asc.x_mm.length],
      x_mm: asc.x_mm, y_mm: asc.y_mm, z_mm: null, spacing_mm: [dy, dx],
      source_format: "PTW VeriSoft / OCTAVIUS MCC", vendor: "PTW-Freiburg", detector_model: det,
      original_dose_unit: label, plane_orientation: "2D Coronal/Planar",
      source_files: [filename], warnings: [], metadata: {},
    };
  }

  function parsePtwXcc(text, filename) {
    const doc = new DOMParser().parseFromString(text, "application/xml");
    const txtTag = (name, def = "") => {
      const el = doc.getElementsByTagName(name)[0];
      return el ? el.textContent.trim() : def;
    };
    const measUnit = txtTag("MeasUnit", "PTW_MEASUNIT_GY");
    const { scale, label } = unitScaleGy(measUnit.replace("PTW_MEASUNIT_", ""));
    const nGT = parseInt(txtTag("MatrixNumberOfMeasGT", "27"), 10);
    const nLR = parseInt(txtTag("MatrixNumberOfMeasLR", "27"), 10);
    const resGT = parseFloat(txtTag("MatrixResolutionGT", "5"));
    const resLR = parseFloat(txtTag("MatrixResolutionLR", "5"));
    const gunCoord = parseFloat(txtTag("MatrixGunCoordinate", "130"));
    const leftCoord = parseFloat(txtTag("MatrixLeftCoordinate", "-130"));
    const measNodes = Array.from(doc.getElementsByTagName("Measurement"));
    if (!measNodes.length) throw new Error(`No <Measurement> elements found in PTW XCC: ${filename}`);

    let nChambers = 0;
    let sumVec = null;
    const angles = [];
    for (const mn of measNodes) {
      const aEl = mn.getElementsByTagName("Angle")[0];
      if (aEl) angles.push(parseFloat(aEl.textContent.trim()));
      const dEl = mn.getElementsByTagName("Data")[0];
      if (!dEl) continue;
      const bin = atob(dEl.textContent.trim());
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      const floats = new Float32Array(bytes.buffer);
      if (!sumVec) { nChambers = floats.length; sumVec = new Float64Array(nChambers); }
      for (let i = 0; i < Math.min(nChambers, floats.length); i++) sumVec[i] += floats[i] * scale;
    }

    const warnings = [];
    if (angles.length > 1 && (Math.max(...angles) - Math.min(...angles)) > 5.0) {
      warnings.push(
        `PTW OCTAVIUS 4D rotational acquisition detected (${angles.length} gantry frames, ${Math.min(...angles).toFixed(1)}°–${Math.max(...angles).toFixed(1)}°). ` +
        `Integrated planar array map is displayed for diagnostic inspection; for true 3D patient-volume comparison, load the reconstructed 3D DICOM RTDOSE volume.`
      );
    }

    // Standard PTW OCTAVIUS Detector 1500 (1,405 chambers = 27x27 + 26x26 checkerboard on 53x53 @ 5 mm)
    let ny = nGT, nx = nLR, x_mm, y_mm, grid;
    if (nChambers === 1405) {
      ny = 53; nx = 53;
      x_mm = linspace(leftCoord, leftCoord + 52 * resLR, 53);
      y_mm = linspace(gunCoord - 52 * resGT, gunCoord, 53);
      grid = new Float64Array(53 * 53);
      let ptr = 0;
      for (let r = 0; r < 53; r++) {
        const even = r % 2 === 0;
        for (let c = even ? 0 : 1; c < 53; c += 2) {
          if (ptr < 1405) grid[(52 - r) * 53 + c] = sumVec[ptr++];
        }
      }
      // Simple checkerboard fill for unassigned staggered sites
      for (let r = 0; r < 53; r++) {
        const even = r % 2 === 0;
        for (let c = even ? 1 : 0; c < 53; c += 2) {
          let s = 0, cnt = 0;
          if (r > 0) { s += grid[(r - 1) * 53 + c]; cnt++; }
          if (r < 52) { s += grid[(r + 1) * 53 + c]; cnt++; }
          if (c > 0) { s += grid[r * 53 + c - 1]; cnt++; }
          if (c < 52) { s += grid[r * 53 + c + 1]; cnt++; }
          grid[r * 53 + c] = cnt ? s / cnt : 0;
        }
      }
    } else {
      const side = Math.max(1, Math.round(Math.sqrt(nChambers)));
      ny = side; nx = side;
      x_mm = linspace(-0.5 * (nx - 1) * resLR, 0.5 * (nx - 1) * resLR, nx);
      y_mm = linspace(-0.5 * (ny - 1) * resGT, 0.5 * (ny - 1) * resGT, ny);
      grid = new Float64Array(ny * nx);
      for (let i = 0; i < Math.min(grid.length, sumVec.length); i++) grid[i] = sumVec[i];
    }
    return {
      ndim: 2, dose: grid, shape: [ny, nx], x_mm, y_mm, z_mm: null,
      spacing_mm: [medianDiff(y_mm), medianDiff(x_mm)],
      source_format: "PTW OCTAVIUS XCC XML", vendor: "PTW-Freiburg",
      detector_model: nChambers === 1405 ? "PTW OCTAVIUS Detector 1500 (1,405 chambers)" : `PTW Matrix (${nChambers} ch)`,
      original_dose_unit: label, plane_orientation: "2D Array Plane",
      source_files: [filename], warnings, metadata: { n_frames: angles.length },
    };
  }

  function parseMatrixWithHeader(text, filename, vendorHint) {
    const lines = text.replace(/\r/g, "").split("\n");
    const isArc = /arccheck|3dvh/i.test(text) || /\.acm$/i.test(filename);
    const isSnc = vendorHint === "SNC" || /sun\s*nuclear|mapcheck|arccheck|dose\s+interpolated|dose\s+measured/i.test(text);
    const isD4 = vendorHint === "Delta4" || /scandidos|delta4/i.test(text);
    let lenMul = /\bcm\b|xcm|ycm/i.test(text.slice(0, 1200)) ? 10.0 : 1.0;
    if (/units?\s*:\s*.*mm/i.test(text.slice(0, 600))) lenMul = 1.0;
    const duMatch = text.slice(0, 800).match(/(?:dose\s*units?|units?)\s*[:=]\s*([a-z]+)/i);
    const { scale, label } = unitScaleGy(duMatch ? duMatch[1] : (isSnc || isD4 ? "cGy" : "Gy"));

    // Find table start (prefer "Dose Interpolated" or "Dose Measured" for SNC)
    let startIdx = 0;
    for (let i = 0; i < lines.length; i++) {
      if (/^dose\s+(interpolated|measured|counts)/i.test(lines[i].trim())) { startIdx = i + 1; break; }
    }
    let xVals = null, yVals = [], rows = [];
    for (let i = startIdx; i < lines.length; i++) {
      const ln = lines[i].trim();
      if (!ln || ln.startsWith("#")) continue;
      if (xVals && /^[a-zA-Z]/.test(ln) && !/^[+-]?\d/.test(ln)) break;
      const rawToks = ln.split(/[\t,;]+|\s+/).filter(Boolean);
      if (!xVals) {
        // Skip first non-numeric label token like "Ycm\Xcm" or "Y\X"
        let startTok = 0;
        while (startTok < rawToks.length && !/^[+-]?\d+(\.\d+)?([eE][+-]?\d+)?$/.test(rawToks[startTok])) startTok++;
        const nums = rawToks.slice(startTok).map(Number).filter(Number.isFinite);
        if (nums.length >= 4) { xVals = nums.map((v) => v * lenMul); continue; }
      } else {
        const nums = rawToks.map(Number).filter(Number.isFinite);
        if (nums.length >= xVals.length + 1) {
          yVals.push(nums[0] * lenMul);
          rows.push(nums.slice(1, xVals.length + 1));
        }
      }
    }
    if (!rows.length) throw new Error(`Could not locate 2D dose matrix in ${filename}`);
    const flat = new Float64Array(rows.length * xVals.length);
    for (let j = 0; j < rows.length; j++)
      for (let i = 0; i < xVals.length; i++) flat[j * xVals.length + i] = rows[j][i] * scale;
    const asc = ensureAscending2D(xVals, yVals, flat, rows.length, xVals.length);
    const dx = medianDiff(asc.x_mm), dy = medianDiff(asc.y_mm);
    const warnings = [];
    if (isArc) warnings.push("ArcCHECK cylindrical unwrapped diode matrix loaded; ensure TPS plane matches unwrapped cylindrical coordinates.");
    if (isD4) warnings.push("ScandiDos Delta4 planar wing export loaded; verify TPS dose plane matches the Delta4 detector wing orientation.");
    return {
      ndim: 2, dose: asc.dose, shape: [asc.y_mm.length, asc.x_mm.length],
      x_mm: asc.x_mm, y_mm: asc.y_mm, z_mm: null, spacing_mm: [dy, dx],
      source_format: isArc ? "Sun Nuclear ArcCHECK (.acm/.txt)" : isSnc ? "Sun Nuclear MapCHECK (.txt/.snc)" : isD4 ? "ScandiDos Delta4 Wing Plane (.txt/.csv)" : "Generic 2D CSV/TXT Matrix",
      vendor: isSnc ? "Sun Nuclear Corporation" : isD4 ? "ScandiDos AB" : "Generic",
      detector_model: isArc ? `Sun Nuclear ArcCHECK (${asc.y_mm.length}×${asc.x_mm.length})` : isSnc ? `Sun Nuclear MapCHECK (${dx.toFixed(1)} mm)` : isD4 ? `ScandiDos Delta4 Wing (${dx.toFixed(1)} mm)` : `2D Grid (${dx.toFixed(2)} mm)`,
      original_dose_unit: label, plane_orientation: "2D Coronal/Planar",
      source_files: [filename], warnings, metadata: {},
    };
  }

  // ---- Pure JS Binary DICOM Parser (PHI-Safe Tag Allowlist: RTDOSE / RTPLAN / RTSTRUCT / RTIMAGE) ----
  const EXPLICIT_LONG_VRS = new Set(["OB", "OD", "OF", "OL", "OW", "SQ", "UC", "UN", "UR", "UT"]);
  const VALID_VRS = new Set(["AE","AS","AT","CS","DA","DS","DT","FL","FD","IS","LO","LT","OB","OD","OF","OL","OW","PN","SH","SL","SQ","SS","ST","TM","UC","UI","UL","UN","UR","US","UT"]);
  const ALLOWED_DICOM_TAGS = new Set([
    "00020010", "00080016", "00080060", // TransferSyntaxUID, SOPClassUID, Modality
    "00280008", "00280010", "00280011", "00280030", "00280100", "00280101", "00280103", "00281052", "00281053", // Image Pixel
    "00200032", "00200037", // IPP, IOP
    "30020011", "30020022", "30020026", // RTIMAGE PixelSpacing, SAD, SID
    "30040002", "30040004", "3004000a", "3004000c", "3004000e", // RTDOSE
    "30060002", "30060020", "30060022", "30060026", "30060039", "30060040", "30060046", "30060050", "30060080", "30060084", "300600a4", "3006002a", // RTSTRUCT
    "300a0002", "300a000c", "300a0070", "300a0078", "300a0080", "300a0084", "300a0086", "300a00b0", "300a00b2", "300a00b6", "300a00b8", "300a00bc", "300a00c0", "300a00c2", "300a00c4", "300a00c6", "300a00ce", "300a0111", "300a0114", "300a011e", "300a0120", "300a0122", "300a012c", "300c0004", "300c0006", // RTPLAN
    "7fe00010", // PixelData
  ]);
  const SQ_TAGS = new Set(["30060020", "30060039", "30060040", "30060080", "300a0070", "300a00b0", "300a00b6", "300a0111", "300c0004"]);

  function decodeDicomStr(bytes, off, len) {
    let s = "";
    for (let i = 0; i < len; i++) {
      const c = bytes[off + i];
      if (c === 0) break;
      s += String.fromCharCode(c);
    }
    return s.trim();
  }
  function parseDicomElements(dv, bytes, start, end, explicit) {
    const out = {};
    let p = start;
    let isExp = explicit;
    while (p + 8 <= end) {
      const grp = dv.getUint16(p, true);
      const elm = dv.getUint16(p + 2, true);
      p += 4;
      if (grp === 0xFFFE) {
        const l = dv.getUint32(p, true); p += 4;
        if (elm === 0xE00D || elm === 0xE0DD) break;
        if (l !== 0xFFFFFFFF) p += l;
        continue;
      }
      const tag = grp.toString(16).padStart(4, "0") + elm.toString(16).padStart(4, "0");
      // Group 0002 is always Explicit VR Little Endian
      const useExp = (grp === 0x0002) ? true : isExp;
      let vr = "", len = 0;
      if (useExp) {
        vr = String.fromCharCode(bytes[p], bytes[p + 1]);
        if (VALID_VRS.has(vr)) {
          p += 2;
          if (EXPLICIT_LONG_VRS.has(vr)) {
            p += 2; // reserved
            len = dv.getUint32(p, true); p += 4;
          } else {
            len = dv.getUint16(p, true); p += 2;
          }
        } else {
          // Fallback to implicit VR (e.g. preamble-less Monaco files)
          isExp = false;
          vr = SQ_TAGS.has(tag) ? "SQ" : "UN";
          len = dv.getUint32(p, true); p += 4;
        }
      } else {
        vr = SQ_TAGS.has(tag) ? "SQ" : "UN";
        len = dv.getUint32(p, true); p += 4;
      }

      if (vr === "SQ" || (len === 0xFFFFFFFF && SQ_TAGS.has(tag))) {
        const items = [];
        const sqEnd = len === 0xFFFFFFFF ? end : Math.min(end, p + len);
        while (p + 8 <= sqEnd) {
          const ig = dv.getUint16(p, true), ie = dv.getUint16(p + 2, true);
          const il = dv.getUint32(p + 4, true);
          p += 8;
          if (ig === 0xFFFE && ie === 0xE0DD) break;
          if (ig === 0xFFFE && ie === 0xE000) {
            if (il === 0xFFFFFFFF) {
              const sub = parseDicomElements(dv, bytes, p, sqEnd, isExp);
              items.push(sub.tags); p = sub.nextPos;
            } else {
              const sub = parseDicomElements(dv, bytes, p, Math.min(sqEnd, p + il), isExp);
              items.push(sub.tags); p = Math.min(sqEnd, p + il);
            }
          } else break;
        }
        if (ALLOWED_DICOM_TAGS.has(tag)) out[tag] = items;
        continue;
      }

      if (len === 0xFFFFFFFF) {
        // Skip undefined-length encapsulated pixel/data sequence
        while (p + 8 <= end) {
          const ig = dv.getUint16(p, true), ie = dv.getUint16(p + 2, true);
          const il = dv.getUint32(p + 4, true); p += 8;
          if (ig === 0xFFFE && ie === 0xE0DD) break;
          if (il !== 0xFFFFFFFF) p += il;
        }
        continue;
      }

      const valEnd = Math.min(end, p + len);
      if (ALLOWED_DICOM_TAGS.has(tag)) {
        if (tag === "7fe00010") {
          out[tag] = { offset: p, length: valEnd - p };
        } else if (vr === "US" || (vr === "UN" && (tag === "00280010" || tag === "00280011" || tag === "00280100" || tag === "00280101" || tag === "00280103"))) {
          out[tag] = len >= 2 ? dv.getUint16(p, true) : 0;
        } else if (vr === "SS") {
          out[tag] = len >= 2 ? dv.getInt16(p, true) : 0;
        } else if (vr === "UL") {
          out[tag] = len >= 4 ? dv.getUint32(p, true) : 0;
        } else if (vr === "FL") {
          out[tag] = len >= 4 ? dv.getFloat32(p, true) : 0;
        } else if (vr === "FD") {
          out[tag] = len >= 8 ? dv.getFloat64(p, true) : 0;
        } else {
          out[tag] = decodeDicomStr(bytes, p, valEnd - p);
        }
      }
      if (tag === "00020010" && out[tag]) {
        if (out[tag] === "1.2.840.10008.1.2") isExp = false;
        else if (out[tag] === "1.2.840.10008.1.2.1") isExp = true;
      }
      p = valEnd;
    }
    return { tags: out, nextPos: p };
  }

  function isLikelyDicom(bytes, filename) {
    if (bytes.length > 132 && bytes[128] === 68 && bytes[129] === 73 && bytes[130] === 67 && bytes[131] === 77) return true;
    if (/\.(dcm|ima)$/i.test(filename)) return true;
    return false;
  }

  function parseDicomBuffer(arrayBuffer, filename) {
    const bytes = new Uint8Array(arrayBuffer);
    const dv = new DataView(arrayBuffer);
    const hasPreamble = bytes.length > 132 && bytes[128] === 68 && bytes[129] === 73 && bytes[130] === 67 && bytes[131] === 77;
    const start = hasPreamble ? 132 : 0;
    const { tags } = parseDicomElements(dv, bytes, start, bytes.length, true);
    const ts = tags["00020010"] || "";
    if (ts && !["1.2.840.10008.1.2", "1.2.840.10008.1.2.1", "1.2.840.10008.1.2.2"].includes(ts)) {
      throw new Error(`Compressed DICOM TransferSyntax (${ts}) in ${filename}: use the local Python workstation (pip install dci-qa-studio) for compressed DICOM.`);
    }
    const mod = (tags["00080060"] || "").toUpperCase();
    const sop = tags["00080016"] || "";
    const inferredMod = mod || (sop.endsWith(".481.2") ? "RTDOSE" : sop.endsWith(".481.5") ? "RTPLAN" : sop.endsWith(".481.3") ? "RTSTRUCT" : sop.endsWith(".481.1") ? "RTIMAGE" : "");
    return { modality: inferredMod, tags, dv, bytes, filename };
  }

  function parseDicomRtdose(parsed) {
    const { tags, dv, filename } = parsed;
    const rows = Number(tags["00280010"] || 0), cols = Number(tags["00280011"] || 0);
    const nFrames = Math.max(1, parseInt(tags["00280008"] || "1", 10));
    const bitsAlloc = Number(tags["00280100"] || 16);
    const pixRep = Number(tags["00280103"] || 0);
    const pixInfo = tags["7fe00010"];
    if (!pixInfo || !rows || !cols) throw new Error(`Missing PixelData or dimensions in DICOM ${filename}`);

    const isRtImage = parsed.modality === "RTIMAGE";
    const scale = isRtImage ? parseFloat(tags["00281053"] || "1") : parseFloat(tags["3004000e"] || "1");
    const intercept = isRtImage ? parseFloat(tags["00281052"] || "0") : 0.0;
    const { scale: uScale, label: uLabel } = unitScaleGy(isRtImage ? "Gy" : (tags["30040002"] || "GY"));
    const total = nFrames * rows * cols;
    const dose = new Float64Array(total);
    let off = pixInfo.offset;
    for (let i = 0; i < total; i++) {
      let raw = 0;
      if (bitsAlloc === 32) { raw = pixRep ? dv.getInt32(off, true) : dv.getUint32(off, true); off += 4; }
      else { raw = pixRep ? dv.getInt16(off, true) : dv.getUint16(off, true); off += 2; }
      dose[i] = (raw * scale + intercept) * uScale;
    }

    const psStr = (isRtImage ? tags["30020011"] : tags["00280030"]) || "1\\1";
    const ps = psStr.split("\\").map(Number);
    let dy = ps[0] || 1.0, dx = ps[1] || dy;
    if (isRtImage) {
      const sad = parseFloat(tags["30020022"] || "1000"), sid = parseFloat(tags["30020026"] || "1000");
      const mag = sid > 0 ? sad / sid : 1.0;
      dy *= mag; dx *= mag;
    }
    const ipp = (tags["00200032"] || `${-0.5 * (cols - 1) * dx}\\${-0.5 * (rows - 1) * dy}\\0`).split("\\").map(Number);
    const x_mm = linspace(ipp[0], ipp[0] + (cols - 1) * dx, cols);
    const y_mm = linspace(ipp[1], ipp[1] + (rows - 1) * dy, rows);

    if (nFrames > 1) {
      const gfov = (tags["3004000c"] || "").split("\\").map(Number).filter(Number.isFinite);
      const z_mm = new Float64Array(nFrames);
      for (let k = 0; k < nFrames; k++) z_mm[k] = ipp[2] + (gfov.length === nFrames ? gfov[k] : k * dy);
      if (z_mm[0] > z_mm[nFrames - 1]) {
        z_mm.reverse();
        const fSize = rows * cols;
        for (let k = 0; k < (nFrames >> 1); k++) {
          const a = k * fSize, b = (nFrames - 1 - k) * fSize;
          for (let t = 0; t < fSize; t++) { const tmp = dose[a + t]; dose[a + t] = dose[b + t]; dose[b + t] = tmp; }
        }
      }
      const dz = medianDiff(z_mm);
      return {
        ndim: 3, dose, shape: [nFrames, rows, cols], x_mm, y_mm, z_mm, spacing_mm: [dz, dy, dx],
        source_format: "DICOM RTDOSE 3D", vendor: "DICOM RT",
        detector_model: `3D DICOM Grid (${dz.toFixed(1)}×${dy.toFixed(1)}×${dx.toFixed(1)} mm)`,
        original_dose_unit: uLabel, plane_orientation: "3D",
        source_files: [filename], warnings: [], metadata: { summation: tags["3004000a"] || "PLAN" },
      };
    }
    return {
      ndim: 2, dose, shape: [rows, cols], x_mm, y_mm, z_mm: null, spacing_mm: [dy, dx],
      source_format: isRtImage ? "DICOM RTIMAGE (EPID)" : "DICOM RTDOSE 2D", vendor: "DICOM RT",
      detector_model: isRtImage ? `EPID Portal Plane (${dx.toFixed(2)} mm @ SAD)` : `2D DICOM Plane (${dx.toFixed(2)} mm)`,
      original_dose_unit: uLabel, plane_orientation: "2D",
      source_files: [filename], warnings: [], metadata: {},
    };
  }

  function parseDicomRtplan(parsed) {
    const t = parsed.tags;
    const fgSeq = t["300a0070"] || [];
    const muMap = {}, doseMap = {};
    let nFx = null;
    if (fgSeq.length) {
      nFx = fgSeq[0]["300a0078"] ? parseInt(fgSeq[0]["300a0078"], 10) : null;
      (fgSeq[0]["300c0004"] || []).forEach((rb) => {
        const bn = parseInt(rb["300c0006"] || "0", 10);
        if (rb["300a0086"]) muMap[bn] = parseFloat(rb["300a0086"]);
        if (rb["300a0084"]) doseMap[bn] = parseFloat(rb["300a0084"]);
      });
    }
    const beams = [];
    let primaryIso = null, machine = "Unknown", hasArc = false, hasDyn = false;
    (t["300a00b0"] || []).forEach((bm) => {
      const bnum = parseInt(bm["300a00c0"] || String(beams.length + 1), 10);
      const btype = (bm["300a00c4"] || "STATIC").toUpperCase();
      const cps = bm["300a0111"] || [];
      let g0 = null, g1 = null, coll = null, couch = null, energy = "—", iso = null;
      if (cps.length) {
        g0 = cps[0]["300a011e"] !== undefined ? parseFloat(cps[0]["300a011e"]) : null;
        g1 = cps[cps.length - 1]["300a011e"] !== undefined ? parseFloat(cps[cps.length - 1]["300a011e"]) : g0;
        coll = cps[0]["300a0120"] !== undefined ? parseFloat(cps[0]["300a0120"]) : 0;
        couch = cps[0]["300a0122"] !== undefined ? parseFloat(cps[0]["300a0122"]) : 0;
        if (cps[0]["300a0114"]) energy = `${parseFloat(cps[0]["300a0114"])} MV`;
        if (cps[0]["300a012c"]) {
          iso = cps[0]["300a012c"].split("\\").map((v) => roundN(parseFloat(v), 2));
          if (!primaryIso) primaryIso = iso;
        }
      }
      if (bm["300a00b2"]) machine = bm["300a00b2"];
      let mlc = null;
      (bm["300a00b6"] || []).forEach((bld) => {
        if (/MLC/i.test(bld["300a00b8"] || "") && bld["300a00bc"]) mlc = parseInt(bld["300a00bc"], 10);
      });
      const isArc = g0 !== null && g1 !== null && Math.abs(g1 - g0) > 1.0 && cps.length >= 3;
      if (isArc) hasArc = true;
      if (btype === "DYNAMIC") hasDyn = true;
      beams.push({
        beam_number: bnum, beam_name: bm["300a00c2"] || `Beam_${bnum}`,
        beam_type: btype, radiation_type: bm["300a00c6"] || "PHOTON", energy_mv: energy,
        technique: isArc ? "VMAT" : (btype === "DYNAMIC" ? "IMRT" : "3DCRT"),
        gantry_start_deg: g0, gantry_stop_deg: g1, collimator_deg: coll, couch_deg: couch,
        n_control_points: cps.length, meterset_mu: muMap[bnum] ?? null, beam_dose_gy: doseMap[bnum] ?? null,
        isocenter_mm: iso, mlc_leaf_pairs: mlc,
      });
    });
    const totalMu = beams.reduce((a, b) => a + (b.meterset_mu || 0), 0);
    const fxDose = beams.reduce((a, b) => a + (b.beam_dose_gy || 0), 0);
    return {
      plan_label: t["300a0002"] || "RTPLAN", plan_geometry: t["300a000c"] || "PATIENT",
      delivery_technique: hasArc ? "VMAT" : (hasDyn ? "IMRT" : "3DCRT"),
      n_beams: beams.length, n_fractions: nFx,
      prescription_dose_gy: (nFx && fxDose > 0) ? roundN(fxDose * nFx, 2) : null,
      total_mu: totalMu > 0 ? roundN(totalMu, 2) : null,
      primary_isocenter_mm: primaryIso, machine_name: machine, beams, warnings: [], source_file: parsed.filename,
    };
  }

  function parseDicomRtstruct(parsed) {
    const t = parsed.tags;
    const nameMap = {}, typeMap = {};
    (t["30060020"] || []).forEach((sr) => {
      const n = parseInt(sr["30060022"] || "-1", 10);
      nameMap[n] = sr["30060026"] || `ROI_${n}`;
    });
    (t["30060080"] || []).forEach((ob) => {
      const n = parseInt(ob["30060084"] || "-1", 10);
      typeMap[n] = (ob["300600a4"] || "ORGAN").toUpperCase();
    });
    const rois = [];
    (t["30060039"] || []).forEach((rc) => {
      const n = parseInt(rc["30060084"] || "-1", 10);
      const name = nameMap[n] || `ROI_${n}`;
      const rtype = typeMap[n] || (/PTV/i.test(name) ? "PTV" : "ORGAN");
      const colRaw = (rc["3006002a"] || "59\\130\\246").split("\\").map((v) => parseInt(v, 10));
      const color_rgb = colRaw.length >= 3 ? colRaw.slice(0, 3) : [59, 130, 246];
      const contours_mm = [];
      (rc["30060040"] || []).forEach((cs) => {
        if (!cs["30060050"]) return;
        const vals = cs["30060050"].split("\\").map(Number);
        if (vals.length >= 9) contours_mm.push(vals);
      });
      if (contours_mm.length) rois.push({ roi_number: n, name, roi_type: rtype, color_rgb, contours_mm });
    });
    return {
      structure_set_label: t["30060002"] || "RTSTRUCT",
      rois, source_file: parsed.filename, warnings: [],
    };
  }

  async function parseUploadedDoseFiles(fileList) {
    const parsedList = [];
    for (const file of Array.from(fileList)) {
      const buf = await file.arrayBuffer();
      const bytes = new Uint8Array(buf);
      if (isLikelyDicom(bytes, file.name)) {
        const pd = parseDicomBuffer(buf, file.name);
        if (pd.modality === "RTDOSE" || pd.modality === "RTIMAGE") parsedList.push(parseDicomRtdose(pd));
        else throw new Error(`Expected RTDOSE/RTIMAGE in ${file.name}, got ${pd.modality || "Unknown DICOM"}`);
      } else {
        const text = new TextDecoder("utf-8").decode(bytes);
        const low = file.name.toLowerCase();
        if (low.endsWith(".xcc") || /<PTW>/i.test(text.slice(0, 400))) parsedList.push(parsePtwXcc(text, file.name));
        else if (low.endsWith(".mcc") || /BEGIN_SCAN_DATA/i.test(text.slice(0, 400))) parsedList.push(parsePtwMcc(text, file.name));
        else if (low.endsWith(".opg") || /<opimrtascii>/i.test(text.slice(0, 400))) parsedList.push(parseIbaOpg(text, file.name));
        else if (/length\s*unit|dose\s*unit/i.test((text.split("\n")[0] || "")) && low.endsWith(".csv")) parsedList.push(parseIbaCsv(text, file.name));
        else if (low.endsWith(".snc") || low.endsWith(".acm") || /sun\s*nuclear|mapcheck|arccheck/i.test(text.slice(0, 800))) parsedList.push(parseMatrixWithHeader(text, file.name, "SNC"));
        else if (/scandidos|delta4/i.test(text.slice(0, 800))) parsedList.push(parseMatrixWithHeader(text, file.name, "Delta4"));
        else parsedList.push(parseMatrixWithHeader(text, file.name, "Generic"));
      }
    }
    if (parsedList.length === 1) return parsedList[0];
    // Multi-beam physical summation onto first file's grid
    const base = parsedList[0];
    const sumDose = new Float64Array(base.dose);
    for (let i = 1; i < parsedList.length; i++) {
      const cur = parsedList[i];
      if (cur.ndim !== base.ndim) throw new Error("Cannot sum mixed 2D and 3D dose files.");
      const aligned = base.ndim === 3
        ? resample3D(cur.dose, cur.z_mm, cur.y_mm, cur.x_mm, base.z_mm, base.y_mm, base.x_mm, 0.0)
        : resample2D(cur.dose, cur.y_mm, cur.x_mm, base.y_mm, base.x_mm, 0.0);
      for (let k = 0; k < sumDose.length; k++) sumDose[k] += aligned[k];
      base.source_files.push(...cur.source_files);
    }
    base.dose = sumDose;
    base.metadata.n_summed_files = parsedList.length;
    return base;
  }

  // =========================================================================
  // 3. Exact Core Physics Engines (2D 0.10mm Gamma, 3D OTF Gamma, Linear DCI)
  // =========================================================================
  function extractGammaStats(gArr, sArr) {
    const n = gArr.length;
    if (n === 0) {
      return { gamma_pass_rate: NaN, mean_gamma: NaN, median_gamma: NaN, gamma_95: NaN, gamma_99: NaN, gamma_999: NaN, max_gamma: NaN, pct_hot_fail: 0, pct_cold_fail: 0 };
    }
    let pass = 0, sum = 0, hotF = 0, coldF = 0;
    const sorted = Float64Array.from(gArr);
    for (let i = 0; i < n; i++) {
      const gv = gArr[i], sv = sArr[i];
      sum += gv;
      if (gv <= 1.0) pass++;
      else if (sv > 1.0) hotF++;
      else if (sv < -1.0) coldF++;
    }
    sorted.sort();
    return {
      gamma_pass_rate: 100.0 * pass / n,
      mean_gamma: sum / n,
      median_gamma: percentileSorted(sorted, 50.0),
      gamma_95: percentileSorted(sorted, 95.0),
      gamma_99: percentileSorted(sorted, 99.0),
      gamma_999: percentileSorted(sorted, 99.9),
      max_gamma: sorted[n - 1],
      pct_hot_fail: 100.0 * hotF / n,
      pct_cold_fail: 100.0 * coldF / n,
    };
  }

  function computeGammaHistogram(gArr) {
    const centers = [], counts = new Array(30).fill(0);
    for (let i = 0; i < 30; i++) centers.push(roundN(0.05 + i * 0.1, 2));
    const n = gArr.length;
    if (n > 0) {
      for (let i = 0; i < n; i++) {
        const idx = Math.min(29, Math.max(0, Math.floor(Math.min(gArr[i], 2.9999) / 0.1)));
        counts[idx]++;
      }
    }
    return { bin_centers: centers, pct_counts: counts.map((c) => roundN(n > 0 ? (100.0 * c / n) : 0, 2)) };
  }

  function computeGamma2D(rx, ry, rd, ex, ey, ed, opts) {
    const t0 = performance.now();
    const ddPct = opts.dd_pct ?? 3.0, dtaMm = opts.dta_mm ?? 2.0, threshPct = opts.threshold_pct ?? 10.0;
    const globalNorm = opts.global_norm !== false;
    const step = Math.max(opts.search_step_mm ?? 0.10, 0.05);
    const maxFac = opts.max_search_factor ?? 2.5;
    const nyR = ry.length, nxR = rx.length, nyE = ey.length, nxE = ex.length;

    let dNorm = 0;
    for (let i = 0; i < rd.length; i++) if (Number.isFinite(rd[i]) && rd[i] > dNorm) dNorm = rd[i];
    if (dNorm <= 0) throw new Error("Reference dose maximum must be positive.");
    const threshVal = (threshPct / 100.0) * dNorm;
    const ddFrac = ddPct / 100.0;
    const invGlobalDd2 = 1.0 / ((ddFrac * dNorm) * (ddFrac * dNorm));

    // Build sorted 2D distance-squared offset table
    const radius = maxFac * dtaMm, radSq = radius * radius + 1e-12, invDtaSq = 1.0 / (dtaMm * dtaMm);
    const rN = Math.floor(radius / step);
    const offs = [];
    for (let oy = -rN; oy <= rN; oy++) {
      const dyMm = oy * step, ySq = dyMm * dyMm;
      if (ySq > radSq) continue;
      for (let ox = -rN; ox <= rN; ox++) {
        const dxMm = ox * step, dSq = ySq + dxMm * dxMm;
        if (dSq <= radSq) offs.push([dSq * invDtaSq, dyMm, dxMm]);
      }
    }
    offs.sort((a, b) => a[0] - b[0]);
    const nOff = offs.length;
    const distTerms = new Float64Array(nOff), dys = new Float64Array(nOff), dxs = new Float64Array(nOff);
    for (let i = 0; i < nOff; i++) { distTerms[i] = offs[i][0]; dys[i] = offs[i][1]; dxs[i] = offs[i][2]; }

    const ex0 = ex[0], exMax = ex[nxE - 1], ey0 = ey[0], eyMax = ey[nyE - 1];
    const invDxE = nxE > 1 ? (nxE - 1) / (exMax - ex0) : 0;
    const invDyE = nyE > 1 ? (nyE - 1) / (eyMax - ey0) : 0;

    const gMap = new Float64Array(nyR * nxR).fill(NaN);
    const sMap = new Float64Array(nyR * nxR).fill(NaN);
    const gAct = [], sAct = [];

    for (let iy = 0; iy < nyR; iy++) {
      const py = ry[iy];
      if (py < ey0 - 1e-9 || py > eyMax + 1e-9) continue;
      const rOff = iy * nxR;
      for (let ix = 0; ix < nxR; ix++) {
        const px = rx[ix];
        const dRef = rd[rOff + ix];
        if (!Number.isFinite(dRef) || dRef < threshVal || px < ex0 - 1e-9 || px > exMax + 1e-9) continue;
        const invDd2 = globalNorm ? invGlobalDd2 : (1.0 / Math.pow(Math.max(ddFrac * dRef, 1e-12), 2));
        let best = 1e300, bestDiff = 0.0;
        for (let m = 0; m < nOff; m++) {
          const dt = distTerms[m];
          if (dt >= best) break;
          let qx = px + dxs[m], qy = py + dys[m];
          if (qx < ex0) qx = ex0; else if (qx > exMax) qx = exMax;
          if (qy < ey0) qy = ey0; else if (qy > eyMax) qy = eyMax;
          const fx = (qx - ex0) * invDxE, fy = (qy - ey0) * invDyE;
          let x0 = Math.floor(fx), y0 = Math.floor(fy);
          if (x0 >= nxE - 1) x0 = Math.max(0, nxE - 2);
          if (y0 >= nyE - 1) y0 = Math.max(0, nyE - 2);
          const x1 = Math.min(x0 + 1, nxE - 1), y1 = Math.min(y0 + 1, nyE - 1);
          const wx = Math.min(1.0, Math.max(0.0, fx - x0));
          const wy = Math.min(1.0, Math.max(0.0, fy - y0));
          const c0 = ed[y0 * nxE + x0] * (1.0 - wx) + ed[y0 * nxE + x1] * wx;
          const c1 = ed[y1 * nxE + x0] * (1.0 - wx) + ed[y1 * nxE + x1] * wx;
          const dEv = c0 * (1.0 - wy) + c1 * wy;
          const diff = dEv - dRef;
          const cand = dt + diff * diff * invDd2;
          if (cand < best) { best = cand; bestDiff = diff; }
        }
        const gv = Math.sqrt(best);
        const sv = bestDiff >= 0 ? gv : -gv;
        gMap[rOff + ix] = gv; sMap[rOff + ix] = sv;
        gAct.push(gv); sAct.push(sv);
      }
    }
    const stats = extractGammaStats(gAct, sAct);
    return {
      dd_pct: ddPct, dta_mm: dtaMm, threshold_pct: threshPct, global_norm: globalNorm,
      n_evaluated: gAct.length, ...stats,
      elapsed_ms: roundN(performance.now() - t0, 2), backend: `js_2d_otf_${step}mm`,
      gamma_map: gMap, gamma_signed_map: sMap, g_act: gAct,
    };
  }

  function computeGamma3D(rd, ed, shape, spacing, opts) {
    const t0 = performance.now();
    const [nz, ny, nx] = shape;
    const [dz, dy, dx] = spacing;
    const ddPct = opts.dd_pct ?? 3.0, dtaMm = opts.dta_mm ?? 2.0, threshPct = opts.threshold_pct ?? 10.0;
    const globalNorm = opts.global_norm !== false;
    const k = Math.max(1, Math.min(5, opts.interp_factor ?? 3));
    const maxFac = opts.max_search_factor ?? 2.0;

    let dNorm = 0;
    for (let i = 0; i < rd.length; i++) if (Number.isFinite(rd[i]) && rd[i] > dNorm) dNorm = rd[i];
    const threshVal = (threshPct / 100.0) * dNorm;
    const ddFrac = ddPct / 100.0;
    const invGlobalDd2 = 1.0 / ((ddFrac * dNorm) * (ddFrac * dNorm));

    const dzE = dz / k, dyE = dy / k, dxE = dx / k;
    const radius = maxFac * dtaMm, radSq = radius * radius + 1e-12, invDtaSq = 1.0 / (dtaMm * dtaMm);
    const rz = Math.floor(radius / dzE), ry = Math.floor(radius / dyE), rx = Math.floor(radius / dxE);
    const offs = [];
    for (let oz = -rz; oz <= rz; oz++) {
      const zSq = (oz * dzE) * (oz * dzE);
      if (zSq > radSq) continue;
      for (let oy = -ry; oy <= ry; oy++) {
        const zySq = zSq + (oy * dyE) * (oy * dyE);
        if (zySq > radSq) continue;
        for (let ox = -rx; ox <= rx; ox++) {
          const dSq = zySq + (ox * dxE) * (ox * dxE);
          if (dSq <= radSq) offs.push([dSq * invDtaSq, oz, oy, ox]);
        }
      }
    }
    offs.sort((a, b) => a[0] - b[0]);
    const nOff = offs.length;
    const distTerms = new Float64Array(nOff);
    const ozs = new Int32Array(nOff), oys = new Int32Array(nOff), oxs = new Int32Array(nOff);
    for (let i = 0; i < nOff; i++) { distTerms[i] = offs[i][0]; ozs[i] = offs[i][1]; oys[i] = offs[i][2]; oxs[i] = offs[i][3]; }

    const nxy = ny * nx;
    const maxZ = (nz - 1) * k, maxY = (ny - 1) * k, maxX = (nx - 1) * k;
    const invK = 1.0 / k;
    const gMap = new Float64Array(rd.length).fill(NaN);
    const sMap = new Float64Array(rd.length).fill(NaN);
    const gAct = [], sAct = [];

    for (let iz = 0; iz < nz; iz++) {
      const ez0 = iz * k;
      for (let iy = 0; iy < ny; iy++) {
        const ey0 = iy * k, rBase = iz * nxy + iy * nx;
        for (let ix = 0; ix < nx; ix++) {
          const dRef = rd[rBase + ix];
          if (!Number.isFinite(dRef) || dRef < threshVal) continue;
          const ex0 = ix * k;
          const invDd2 = globalNorm ? invGlobalDd2 : (1.0 / Math.pow(Math.max(ddFrac * dRef, 1e-12), 2));
          let best = 1e300, bestDiff = 0.0;
          for (let m = 0; m < nOff; m++) {
            const dt = distTerms[m];
            if (dt >= best) break;
            let tz = ez0 + ozs[m], ty = ey0 + oys[m], tx = ex0 + oxs[m];
            if (tz < 0) tz = 0; else if (tz > maxZ) tz = maxZ;
            if (ty < 0) ty = 0; else if (ty > maxY) ty = maxY;
            if (tx < 0) tx = 0; else if (tx > maxX) tx = maxX;
            const z0 = (tz / k) | 0, y0 = (ty / k) | 0, x0 = (tx / k) | 0;
            const wz = (tz - z0 * k) * invK, wy = (ty - y0 * k) * invK, wx = (tx - x0 * k) * invK;
            const z1 = z0 + 1 < nz ? z0 + 1 : nz - 1;
            const y1 = y0 + 1 < ny ? y0 + 1 : ny - 1;
            const x1 = x0 + 1 < nx ? x0 + 1 : nx - 1;
            const zb0 = z0 * nxy, zb1 = z1 * nxy;
            const c000 = ed[zb0 + y0 * nx + x0], c001 = ed[zb0 + y0 * nx + x1];
            const c010 = ed[zb0 + y1 * nx + x0], c011 = ed[zb0 + y1 * nx + x1];
            const c100 = ed[zb1 + y0 * nx + x0], c101 = ed[zb1 + y0 * nx + x1];
            const c110 = ed[zb1 + y1 * nx + x0], c111 = ed[zb1 + y1 * nx + x1];
            const c00 = c000 * (1.0 - wx) + c001 * wx;
            const c01 = c010 * (1.0 - wx) + c011 * wx;
            const c10 = c100 * (1.0 - wx) + c101 * wx;
            const c11 = c110 * (1.0 - wx) + c111 * wx;
            const dEv = (c00 * (1.0 - wy) + c01 * wy) * (1.0 - wz) + (c10 * (1.0 - wy) + c11 * wy) * wz;
            const diff = dEv - dRef;
            const cand = dt + diff * diff * invDd2;
            if (cand < best) { best = cand; bestDiff = diff; }
          }
          const gv = Math.sqrt(best);
          const sv = bestDiff >= 0 ? gv : -gv;
          gMap[rBase + ix] = gv; sMap[rBase + ix] = sv;
          gAct.push(gv); sAct.push(sv);
        }
      }
    }
    const stats = extractGammaStats(gAct, sAct);
    return {
      dd_pct: ddPct, dta_mm: dtaMm, threshold_pct: threshPct, global_norm: globalNorm,
      n_evaluated: gAct.length, ...stats,
      elapsed_ms: roundN(performance.now() - t0, 2), backend: `js_3d_otf_k${k}`,
      gamma_map: gMap, gamma_signed_map: sMap, g_act: gAct,
    };
  }

  function computeDci(refDose, evalDose, opts) {
    const t0 = performance.now();
    const deltaD = opts.delta_d_pct ?? 2.0;
    const form = opts.formulation || "asymmetric";
    const dLow = opts.d_low_pct ?? 10.0, dHigh = opts.d_high_pct ?? 95.0, step = opts.step_pct ?? 1.0;

    let d1 = refDose, d2 = evalDose;
    if (form === "reversed") { d1 = evalDose; d2 = refDose; }

    let dMax = 0;
    for (let i = 0; i < d1.length; i++) if (Number.isFinite(d1[i]) && d1[i] > dMax) dMax = d1[i];
    if (dMax <= 0) throw new Error("Reference dose maximum must be positive for DCI.");

    // Exact O(N + K) histogram-prefix linear DCI (bin width h = 0.01% D_ref)
    const h = 0.01;
    const K = 15002;
    const invScale = 100.0 / (dMax * h);
    const hMin = new Int32Array(K), hMax = new Int32Array(K), hD1 = new Int32Array(K), hD2 = new Int32Array(K);
    const guard = 1e-9;
    const clipBin = (x) => {
      if (x < 0) return 0;
      const b = Math.floor(x + guard);
      return b >= K - 1 ? K - 1 : b;
    };
    for (let i = 0; i < d1.length; i++) {
      const a = d1[i], b = d2[i];
      if (!Number.isFinite(a) || !Number.isFinite(b)) continue;
      const fa = a * invScale, fb = b * invScale;
      hD1[clipBin(fa)]++;
      if (form === "symmetric") hD2[clipBin(fb)]++;
      hMin[clipBin(fa < fb ? fa : fb)]++;
      hMax[clipBin(fa > fb ? fa : fb)]++;
    }
    // Reverse suffix sums
    for (let i = K - 2; i >= 0; i--) {
      hMin[i] += hMin[i + 1];
      hMax[i] += hMax[i + 1];
      hD1[i] += hD1[i + 1];
      if (form === "symmetric") hD2[i] += hD2[i + 1];
    }

    const levels = [];
    for (let lv = dLow; lv <= dHigh + 1e-9; lv += step) levels.push(Math.round(lv * 100) / 100);
    const dciVals = new Float64Array(levels.length);
    const shellCounts = new Int32Array(levels.length);

    let nValid = 0, nNan = 0, nInf = 0, nLowShell = 0, minShell = 1e9;
    const validFinite = [], validExt = [];
    for (let idx = 0; idx < levels.length; idx++) {
      const L = levels[idx];
      const bL = Math.round(L / h);
      const bLo = Math.max(0, Math.round((L - deltaD) / h));
      const bHi = Math.min(K - 1, Math.round((L + deltaD) / h));
      const num = hMax[bL] - hMin[bL];
      let den = hD1[bLo] - hD1[bHi];
      if (form === "symmetric") den = 0.5 * (den + (hD2[bLo] - hD2[bHi]));
      const sc = hD1[bLo] - hD1[bHi];
      shellCounts[idx] = sc;
      if (sc < minShell) minShell = sc;
      if (sc < 5) nLowShell++;

      let val = NaN;
      if (den <= 0) {
        if (num === 0) { val = NaN; nNan++; }
        else { val = Infinity; nInf++; nValid++; validExt.push(Infinity); }
      } else {
        val = num / den; nValid++; validFinite.push(val); validExt.push(val);
      }
      dciVals[idx] = val;
    }

    let pass = 0;
    for (let i = 0; i < validExt.length; i++) if (validExt[i] <= 1.0) pass++;
    const dciPr = nValid > 0 ? (100.0 * pass / nValid) : NaN;
    validExt.sort((a, b) => a - b);
    const p95 = validExt.length ? validExt[Math.min(validExt.length - 1, Math.ceil(0.95 * validExt.length) - 1)] : NaN;
    const meanDci = validExt.length ? (nInf > 0 ? Infinity : validFinite.reduce((a, b) => a + b, 0) / validFinite.length) : NaN;
    const medDci = validExt.length ? percentileSorted(validExt, 50.0) : NaN;
    const maxDci = validExt.length ? validExt[validExt.length - 1] : NaN;

    const bandPr = (lo, hi) => {
      let c = 0, p = 0;
      for (let i = 0; i < levels.length; i++) {
        if (levels[i] >= lo && levels[i] <= hi && !Number.isNaN(dciVals[i])) {
          c++; if (dciVals[i] <= 1.0) p++;
        }
      }
      return c > 0 ? (100.0 * p / c) : NaN;
    };

    return {
      delta_d_pct: deltaD, formulation: form, d_low_pct: dLow, d_high_pct: dHigh, step_pct: step,
      dci_pass_rate: roundN(dciPr, 3), mean_dci: roundN(meanDci, 4), median_dci: roundN(medDci, 4),
      p95_dci: roundN(p95, 4), max_dci: roundN(maxDci, 4),
      low_dose_pr: roundN(bandPr(10, 30), 2), mid_dose_pr: roundN(bandPr(31, 70), 2), high_dose_pr: roundN(bandPr(71, dHigh), 2),
      n_levels_total: levels.length, n_valid: nValid, n_nan: nNan, n_inf: nInf,
      n_low_shell: nLowShell, min_shell_count: minShell < 1e9 ? minShell : 0,
      elapsed_ms: roundN(performance.now() - t0, 2), method: "js_linear_prefix",
      levels_pct: levels, dci_values: Array.from(dciVals).map((v) => roundN(v, 4)), shell_counts: Array.from(shellCounts),
    };
  }

  // =========================================================================
  // 4. Registration, Orientation, Slicing & Auto-Align Shift
  // =========================================================================
  function applyOrientation2D(d, cfg) {
    let ny = d.shape[0], nx = d.shape[1];
    let arr = new Float64Array(d.dose);
    let x = Float64Array.from(d.x_mm), y = Float64Array.from(d.y_mm);
    const ops = [];
    if (cfg.flip_x) {
      for (let j = 0; j < ny; j++) {
        const b = j * nx;
        for (let i = 0; i < (nx >> 1); i++) { const t = arr[b + i]; arr[b + i] = arr[b + nx - 1 - i]; arr[b + nx - 1 - i] = t; }
      }
      ops.push("FlipX");
    }
    if (cfg.flip_y) {
      for (let j = 0; j < (ny >> 1); j++) {
        const b1 = j * nx, b2 = (ny - 1 - j) * nx;
        for (let i = 0; i < nx; i++) { const t = arr[b1 + i]; arr[b1 + i] = arr[b2 + i]; arr[b2 + i] = t; }
      }
      ops.push("FlipY");
    }
    const rk = ((cfg.rot90_k || 0) % 4 + 4) % 4;
    for (let r = 0; r < rk; r++) {
      const next = new Float64Array(ny * nx);
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) next[i * ny + (ny - 1 - j)] = arr[j * nx + i];
      arr = next;
      const tx = x; x = y; y = tx;
      const tny = ny; ny = nx; nx = tny;
    }
    if (rk) ops.push(`Rot${rk * 90}°`);
    const rotDeg = parseFloat(cfg.rot_deg || 0);
    if (Math.abs(rotDeg) > 1e-4) {
      const rad = -rotDeg * Math.PI / 180.0, cs = Math.cos(rad), sn = Math.sin(rad);
      const cx = 0.5 * (x[0] + x[nx - 1]), cy = 0.5 * (y[0] + y[ny - 1]);
      const rotArr = new Float64Array(ny * nx);
      for (let j = 0; j < ny; j++) {
        for (let i = 0; i < nx; i++) {
          const dx = x[i] - cx, dy = y[j] - cy;
          const sx = cx + dx * cs - dy * sn, sy = cy + dx * sn + dy * cs;
          if (sx < x[0] || sx > x[nx - 1] || sy < y[0] || sy > y[ny - 1]) continue;
          const [x0, x1, wx] = findAxisIdx(x, sx), [y0, y1, wy] = findAxisIdx(y, sy);
          const c0 = arr[y0 * nx + x0] * (1 - wx) + arr[y0 * nx + x1] * wx;
          const c1 = arr[y1 * nx + x0] * (1 - wx) + arr[y1 * nx + x1] * wx;
          rotArr[j * nx + i] = c0 * (1 - wy) + c1 * wy;
        }
      }
      arr = rotArr;
      ops.push(`Rot ${rotDeg.toFixed(1)}°`);
    }
    return { dose: arr, shape: [ny, nx], x_mm: x, y_mm: y, ops };
  }

  function extractSliceFrom3D(d3, plane, offsetMm) {
    const [nz, ny, nx] = d3.shape, nxy = ny * nx;
    const p = (plane || "coronal").toLowerCase();
    if (p === "axial") {
      const idx = findAxisIdx(d3.z_mm, offsetMm)[0];
      const sl = d3.dose.slice(idx * nxy, (idx + 1) * nxy);
      return { dose: sl, shape: [ny, nx], x_mm: d3.x_mm, y_mm: d3.y_mm, coord: d3.z_mm[idx], mode: `3D→2D Axial Slice (Z=${d3.z_mm[idx].toFixed(1)} mm)` };
    }
    if (p === "sagittal") {
      const idx = findAxisIdx(d3.x_mm, offsetMm)[0];
      const sl = new Float64Array(nz * ny);
      for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) sl[k * ny + j] = d3.dose[k * nxy + j * nx + idx];
      return { dose: sl, shape: [nz, ny], x_mm: d3.y_mm, y_mm: d3.z_mm, coord: d3.x_mm[idx], mode: `3D→2D Sagittal Slice (X=${d3.x_mm[idx].toFixed(1)} mm)` };
    }
    const idx = findAxisIdx(d3.y_mm, offsetMm)[0];
    const sl = new Float64Array(nz * nx);
    for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) sl[k * nx + i] = d3.dose[k * nxy + idx * nx + i];
    return { dose: sl, shape: [nz, nx], x_mm: d3.x_mm, y_mm: d3.z_mm, coord: d3.y_mm[idx], mode: `3D→2D Coronal Slice (Y=${d3.y_mm[idx].toFixed(1)} mm)` };
  }

  function optimizeShift2D(rx, ry, rd, ex, ey, ed, maxMm) {
    let dMax = 0;
    for (let i = 0; i < rd.length; i++) if (rd[i] > dMax) dMax = rd[i];
    const th = 0.10 * dMax;
    const ny = ry.length, nx = rx.length;
    const pts = [];
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) if (rd[j * nx + i] >= th) pts.push([rx[i], ry[j], rd[j * nx + i]]);
    const loss = (sx, sy) => {
      let s = 0, c = 0;
      const ex0 = ex[0], ex1 = ex[ex.length - 1], ey0 = ey[0], ey1 = ey[ey.length - 1];
      const enx = ex.length, eny = ey.length;
      for (let k = 0; k < pts.length; k++) {
        const qx = pts[k][0] - sx, qy = pts[k][1] - sy;
        if (qx < ex0 || qx > ex1 || qy < ey0 || qy > ey1) continue;
        const [x0, x1, wx] = findAxisIdx(ex, qx), [y0, y1, wy] = findAxisIdx(ey, qy);
        const c0 = ed[y0 * enx + x0] * (1 - wx) + ed[y0 * enx + x1] * wx;
        const c1 = ed[y1 * enx + x0] * (1 - wx) + ed[y1 * enx + x1] * wx;
        const diff = (c0 * (1 - wy) + c1 * wy) - pts[k][2];
        s += diff * diff; c++;
      }
      return c > 0 ? s / c : 1e30;
    };
    let bx = 0, by = 0, best = loss(0, 0);
    for (const step of [1.0, 0.35, 0.12, 0.04]) {
      let improved = true;
      for (let it = 0; it < 12 && improved; it++) {
        improved = false;
        for (const [dx, dy] of [[step,0],[-step,0],[0,step],[0,-step],[step,step],[-step,-step],[step,-step],[-step,step]]) {
          const nxS = Math.max(-maxMm, Math.min(maxMm, bx + dx));
          const nyS = Math.max(-maxMm, Math.min(maxMm, by + dy));
          const v = loss(nxS, nyS);
          if (v < best - 1e-12) { best = v; bx = nxS; by = nyS; improved = true; }
        }
      }
    }
    return [bx, by];
  }

  function optimizeShift3D(rx, ry, rz, rd, ex, ey, ez, ed, maxMm) {
    const nz = rz.length, ny = ry.length, nx = rx.length, nxy = ny * nx;
    const enz = ez.length, eny = ey.length, enx = ex.length, enxy = eny * enx;
    let dMax = 0;
    for (let i = 0; i < rd.length; i++) if (rd[i] > dMax) dMax = rd[i];
    const th = 0.15 * dMax;
    const pts = [];
    for (let k = 0; k < nz; k += 2)
      for (let j = 0; j < ny; j += 2)
        for (let i = 0; i < nx; i += 2) {
          const v = rd[k * nxy + j * nx + i];
          if (v >= th) pts.push([rx[i], ry[j], rz[k], v]);
        }
    const loss = (sx, sy, sz) => {
      let s = 0, c = 0;
      for (let p = 0; p < pts.length; p++) {
        const qx = pts[p][0] - sx, qy = pts[p][1] - sy, qz = pts[p][2] - sz;
        if (qx < ex[0] || qx > ex[enx - 1] || qy < ey[0] || qy > ey[eny - 1] || qz < ez[0] || qz > ez[enz - 1]) continue;
        const [x0, x1, wx] = findAxisIdx(ex, qx), [y0, y1, wy] = findAxisIdx(ey, qy), [z0, z1, wz] = findAxisIdx(ez, qz);
        const zb0 = z0 * enxy, zb1 = z1 * enxy;
        const c00 = ed[zb0 + y0 * enx + x0] * (1 - wx) + ed[zb0 + y0 * enx + x1] * wx;
        const c01 = ed[zb0 + y1 * enx + x0] * (1 - wx) + ed[zb0 + y1 * enx + x1] * wx;
        const c10 = ed[zb1 + y0 * enx + x0] * (1 - wx) + ed[zb1 + y0 * enx + x1] * wx;
        const c11 = ed[zb1 + y1 * enx + x0] * (1 - wx) + ed[zb1 + y1 * enx + x1] * wx;
        const dEv = (c00 * (1 - wy) + c01 * wy) * (1 - wz) + (c10 * (1 - wy) + c11 * wy) * wz;
        const diff = dEv - pts[p][3];
        s += diff * diff; c++;
      }
      return c > 0 ? s / c : 1e30;
    };
    let bx = 0, by = 0, bz = 0, best = loss(0, 0, 0);
    for (const step of [1.0, 0.35, 0.12]) {
      let improved = true;
      for (let it = 0; it < 8 && improved; it++) {
        improved = false;
        for (const [dx, dy, dz] of [[step,0,0],[-step,0,0],[0,step,0],[0,-step,0],[0,0,step],[0,0,-step]]) {
          const tx = Math.max(-maxMm, Math.min(maxMm, bx + dx));
          const ty = Math.max(-maxMm, Math.min(maxMm, by + dy));
          const tz = Math.max(-maxMm, Math.min(maxMm, bz + dz));
          const v = loss(tx, ty, tz);
          if (v < best - 1e-12) { best = v; bx = tx; by = ty; bz = tz; improved = true; }
        }
      }
    }
    return [bx, by, bz];
  }

  function alignDosePair(rtdose, measurement, rtplan, cfg) {
    const warnings = [];
    let sx = parseFloat(cfg.shift_x_mm || 0), sy = parseFloat(cfg.shift_y_mm || 0), sz = parseFloat(cfg.shift_z_mm || 0);
    const refIsMeas = (cfg.reference_role || "measurement") === "measurement";
    let mode = "";
    let orientOps = [];

    if (rtdose.ndim === 3 && measurement.ndim === 3) {
      mode = "3D Volumetric Comparison";
      const refObj = refIsMeas ? measurement : rtdose;
      const evObj = refIsMeas ? rtdose : measurement;
      if (cfg.auto_align_shift) {
        const [ax, ay, az] = optimizeShift3D(refObj.x_mm, refObj.y_mm, refObj.z_mm, refObj.dose, evObj.x_mm, evObj.y_mm, evObj.z_mm, evObj.dose, cfg.auto_align_max_mm || 3.0);
        sx = ax; sy = ay; sz = az;
      }
      const exS = evObj.x_mm.map((v) => v + sx), eyS = evObj.y_mm.map((v) => v + sy), ezS = evObj.z_mm.map((v) => v + sz);
      let evalRes = resample3D(evObj.dose, ezS, eyS, exS, refObj.z_mm, refObj.y_mm, refObj.x_mm, 0.0);
      let refArr = new Float64Array(refObj.dose);
      let unshiftedEval = (Math.abs(sx) + Math.abs(sy) + Math.abs(sz) > 1e-4)
        ? resample3D(evObj.dose, evObj.z_mm, evObj.y_mm, evObj.x_mm, refObj.z_mm, refObj.y_mm, refObj.x_mm, 0.0) : null;
      const scaleFactor = computeNormScale(refArr, evalRes, cfg.dose_norm_mode);
      if (scaleFactor !== 1.0) {
        for (let i = 0; i < evalRes.length; i++) evalRes[i] *= scaleFactor;
        if (unshiftedEval) for (let i = 0; i < unshiftedEval.length; i++) unshiftedEval[i] *= scaleFactor;
      }
      return {
        ndim: 3, shape: refObj.shape, ref_dose: refArr, eval_dose: evalRes, unshifted_eval: unshiftedEval,
        x_mm: refObj.x_mm, y_mm: refObj.y_mm, z_mm: refObj.z_mm, spacing_mm: refObj.spacing_mm,
        eval_native: null, unshifted_native: null, mode, orientation_ops: orientOps,
        applied_shift_mm: [roundN(sx, 3), roundN(sy, 3), roundN(sz, 3)], warnings,
      };
    }

    // 2D or 3D->2D Slicing
    let tps2 = rtdose, meas2 = measurement;
    const iso = rtplan?.primary_isocenter_mm || [0, 0, 0];
    const plane = (cfg.slice_plane || "coronal").toLowerCase();
    const defOff = plane === "axial" ? iso[2] : (plane === "sagittal" ? iso[0] : iso[1]);
    const offMm = (cfg.slice_offset_mm !== null && cfg.slice_offset_mm !== undefined) ? parseFloat(cfg.slice_offset_mm) : defOff;

    if (rtdose.ndim === 3 && measurement.ndim === 2) {
      const sl = extractSliceFrom3D(rtdose, plane, offMm);
      tps2 = { ...rtdose, ndim: 2, dose: sl.dose, shape: sl.shape, x_mm: sl.x_mm, y_mm: sl.y_mm, z_mm: null, spacing_mm: [medianDiff(sl.y_mm), medianDiff(sl.x_mm)] };
      mode = sl.mode;
    } else if (measurement.ndim === 3 && rtdose.ndim === 2) {
      const sl = extractSliceFrom3D(measurement, plane, offMm);
      meas2 = { ...measurement, ndim: 2, dose: sl.dose, shape: sl.shape, x_mm: sl.x_mm, y_mm: sl.y_mm, z_mm: null, spacing_mm: [medianDiff(sl.y_mm), medianDiff(sl.x_mm)] };
      mode = sl.mode;
    } else {
      mode = "2D Planar Comparison";
    }

    // Apply orientation ops to measurement
    const mOri = applyOrientation2D(meas2, cfg);
    orientOps = mOri.ops;
    meas2 = { ...meas2, dose: mOri.dose, shape: mOri.shape, x_mm: mOri.x_mm, y_mm: mOri.y_mm, spacing_mm: [medianDiff(mOri.y_mm), medianDiff(mOri.x_mm)] };

    const refObj = refIsMeas ? meas2 : tps2;
    const evObj = refIsMeas ? tps2 : meas2;
    if (cfg.auto_align_shift) {
      const [ax, ay] = optimizeShift2D(refObj.x_mm, refObj.y_mm, refObj.dose, evObj.x_mm, evObj.y_mm, evObj.dose, cfg.auto_align_max_mm || 3.0);
      sx = ax; sy = ay;
    }
    const exS = evObj.x_mm.map((v) => v + sx), eyS = evObj.y_mm.map((v) => v + sy);
    let evalRes = resample2D(evObj.dose, eyS, exS, refObj.y_mm, refObj.x_mm, 0.0);
    let refArr = new Float64Array(refObj.dose);
    let evNatDose = new Float64Array(evObj.dose);
    const hasShift = Math.abs(sx) + Math.abs(sy) > 1e-4;
    let unshiftedEval = hasShift ? resample2D(evObj.dose, evObj.y_mm, evObj.x_mm, refObj.y_mm, refObj.x_mm, 0.0) : null;

    const scaleFactor = computeNormScale(refArr, evalRes, cfg.dose_norm_mode);
    if (scaleFactor !== 1.0) {
      for (let i = 0; i < evalRes.length; i++) evalRes[i] *= scaleFactor;
      for (let i = 0; i < evNatDose.length; i++) evNatDose[i] *= scaleFactor;
      if (unshiftedEval) for (let i = 0; i < unshiftedEval.length; i++) unshiftedEval[i] *= scaleFactor;
    }

    return {
      ndim: 2, shape: refObj.shape, ref_dose: refArr, eval_dose: evalRes, unshifted_eval: unshiftedEval,
      x_mm: refObj.x_mm, y_mm: refObj.y_mm, z_mm: null, spacing_mm: refObj.spacing_mm,
      eval_native: { x_mm: exS, y_mm: eyS, dose: evNatDose },
      unshifted_native: hasShift ? { x_mm: evObj.x_mm, y_mm: evObj.y_mm, dose: evNatDose } : null,
      mode, orientation_ops: orientOps, applied_shift_mm: [roundN(sx, 3), roundN(sy, 3), 0], warnings,
    };
  }

  function computeNormScale(refArr, evalArr, mode) {
    if (!mode || mode === "absolute") return 1.0;
    let rm = 0, em = 0;
    for (let i = 0; i < refArr.length; i++) {
      if (refArr[i] > rm) rm = refArr[i];
      if (evalArr[i] > em) em = evalArr[i];
    }
    return em > 1e-12 ? rm / em : 1.0;
  }

  // =========================================================================
  // 5. RTSTRUCT Axial Polygon Rasterizer & Per-ROI DVH / Gamma / DCI
  // =========================================================================
  function pointInPolygon(px, py, ptsFlat) {
    let inside = false;
    const n = Math.floor(ptsFlat.length / 3);
    for (let i = 0, j = n - 1; i < n; j = i++) {
      const xi = ptsFlat[i * 3], yi = ptsFlat[i * 3 + 1];
      const xj = ptsFlat[j * 3], yj = ptsFlat[j * 3 + 1];
      const intersect = ((yi > py) !== (yj > py)) && (px < ((xj - xi) * (py - yi)) / ((yj - yi) || 1e-12) + xi);
      if (intersect) inside = !inside;
    }
    return inside;
  }
  function rasterizeRoi3D(roi, x_mm, y_mm, z_mm) {
    const nz = z_mm.length, ny = y_mm.length, nx = x_mm.length, nxy = ny * nx;
    const mask = new Uint8Array(nz * nxy);
    const dz = medianDiff(z_mm);
    for (const pts of roi.contours_mm) {
      const zc = pts[2];
      let iz = 0, bestD = Infinity;
      for (let k = 0; k < nz; k++) { const d = Math.abs(z_mm[k] - zc); if (d < bestD) { bestD = d; iz = k; } }
      if (bestD > 0.75 * dz + 1e-3) continue;
      // Bounding box acceleration
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (let t = 0; t < pts.length; t += 3) {
        if (pts[t] < minX) minX = pts[t]; if (pts[t] > maxX) maxX = pts[t];
        if (pts[t + 1] < minY) minY = pts[t + 1]; if (pts[t + 1] > maxY) maxY = pts[t + 1];
      }
      const zb = iz * nxy;
      for (let j = 0; j < ny; j++) {
        const py = y_mm[j]; if (py < minY || py > maxY) continue;
        for (let i = 0; i < nx; i++) {
          const px = x_mm[i]; if (px < minX || px > maxX) continue;
          if (pointInPolygon(px, py, pts)) mask[zb + j * nx + i] ^= 1;
        }
      }
    }
    return mask;
  }

  function computeDvhCurve(vals, dMaxAxis, nBins = 80) {
    const bins = Array.from(linspace(0, Math.max(dMaxAxis, 1e-6), nBins + 1));
    const fin = [];
    for (let i = 0; i < vals.length; i++) if (Number.isFinite(vals[i])) fin.push(vals[i]);
    if (!fin.length) return [bins.map((b) => roundN(b, 3)), bins.map(() => 0.0)];
    fin.sort((a, b) => a - b);
    const n = fin.length;
    const pct = bins.map((b) => {
      let lo = 0, hi = n;
      while (lo < hi) { const m = (lo + hi) >> 1; if (fin[m] < b) lo = m + 1; else hi = m; }
      return roundN(100.0 * (n - lo) / n, 2);
    });
    return [bins.map((b) => roundN(b, 3)), pct];
  }

  function evaluateRoiMasks(roiMasks, refDose, evalDose, gammaMap, voxCc, deltaD, dHigh) {
    let dAxisMax = 1e-6;
    for (let i = 0; i < refDose.length; i++) {
      if (refDose[i] > dAxisMax) dAxisMax = refDose[i];
      if (evalDose[i] > dAxisMax) dAxisMax = evalDose[i];
    }
    dAxisMax *= 1.04;
    const out = [];
    for (const [name, info] of Object.entries(roiMasks)) {
      const m = info.mask;
      const rV = [], eV = [], gFin = [];
      for (let i = 0; i < m.length; i++) {
        if (!m[i]) continue;
        rV.push(refDose[i]); eV.push(evalDose[i]);
        if (Number.isFinite(gammaMap[i])) gFin.push(gammaMap[i]);
      }
      if (rV.length < 3) continue;
      gFin.sort((a, b) => a - b);
      let gPass = 0; for (let i = 0; i < gFin.length; i++) if (gFin[i] <= 1.0) gPass++;
      const gpr = gFin.length ? (100.0 * gPass / gFin.length) : NaN;
      const g95 = gFin.length ? percentileSorted(gFin, 95) : NaN;
      const g999 = gFin.length ? percentileSorted(gFin, 99.9) : NaN;
      const gMax = gFin.length ? gFin[gFin.length - 1] : NaN;

      const rTyped = Float64Array.from(rV), eTyped = Float64Array.from(eV);
      let dciPr = null, dci95 = null;
      try {
        const dm = computeDci(rTyped, eTyped, { delta_d_pct: deltaD, d_high_pct: dHigh });
        dciPr = dm.dci_pass_rate !== null ? roundN(dm.dci_pass_rate, 2) : null;
        dci95 = dm.p95_dci;
      } catch (_) {}

      const rS = Float64Array.from(rV).sort(), eS = Float64Array.from(eV).sort();
      const meanOf = (a) => a.reduce((x, y) => x + y, 0) / a.length;
      const d95R = percentileSorted(rS, 5), dMeanR = meanOf(rV), d2R = percentileSorted(rS, 98);
      const d95E = percentileSorted(eS, 5), dMeanE = meanOf(eV), d2E = percentileSorted(eS, 98);
      const safeRel = (ev, rf) => (rf < 0.02 * dAxisMax ? null : roundN(100.0 * (ev - rf) / rf, 2));
      const [dBins, rDvh] = computeDvhCurve(rV, dAxisMax, 80);
      const [, eDvh] = computeDvhCurve(eV, dAxisMax, 80);
      out.push({
        name, roi_type: info.roi_type || "ORGAN", color_rgb: info.color_rgb || [59, 130, 246],
        n_voxels: rV.length, volume_cc: roundN(rV.length * voxCc, 2),
        gpr_pct: roundN(gpr, 2), gamma_95: roundN(g95, 3), gamma_999: roundN(g999, 3), gamma_max: roundN(gMax, 3),
        dci_pr_pct: dciPr, dci_95: dci95,
        ref_d98_gy: roundN(percentileSorted(rS, 2), 3), ref_d95_gy: roundN(d95R, 3),
        ref_dmean_gy: roundN(dMeanR, 3), ref_d2_gy: roundN(d2R, 3), ref_dmax_gy: roundN(rS[rS.length - 1], 3),
        eval_d95_gy: roundN(d95E, 3), eval_dmean_gy: roundN(dMeanE, 3), eval_d2_gy: roundN(d2E, 3),
        delta_d95_pct: safeRel(d95E, d95R), delta_dmean_pct: safeRel(dMeanE, dMeanR), delta_d2_pct: safeRel(d2E, d2R),
        dvh_dose_gy: dBins, dvh_ref_pct: rDvh, dvh_eval_pct: eDvh,
      });
    }
    return out;
  }

  // =========================================================================
  // 6. Zero-PHI Multi-Vendor Synthetic Demo Bundles (Matching Python Exactly!)
  // =========================================================================
  let _cached1mmField = null;
  function getBase2DField1mm() {
    if (_cached1mmField) return _cached1mmField;
    const gx = linspace(-150, 150, 301), gy = linspace(-150, 150, 301);
    const raw = new Float64Array(301 * 301);
    for (let j = 0; j < 301; j++) {
      const y = gy[j];
      for (let i = 0; i < 301; i++) {
        const x = gx[i];
        const l1 = Math.exp(-(Math.pow((x + 18) / 36, 4) + Math.pow((y - 5) / 48, 4)));
        const l2 = Math.exp(-(Math.pow((x - 22) / 32, 4) + Math.pow((y + 8) / 42, 4)));
        const br = Math.exp(-(Math.pow(x / 34, 4) + Math.pow((y - 26) / 22, 4)));
        const nt = 1.0 - 0.52 * Math.exp(-(Math.pow(x / 15, 2) + Math.pow((y + 18) / 16, 2)));
        raw[j * 301 + i] = Math.max(l1, l2, 0.92 * br) * nt;
      }
    }
    const sm = gaussianBlur2D(raw, 301, 301, 2.2);
    let mx = 0; for (let i = 0; i < sm.length; i++) if (sm[i] > mx) mx = sm[i];
    for (let i = 0; i < sm.length; i++) sm[i] /= Math.max(mx, 1e-12);
    _cached1mmField = { gx, gy, unit: sm };
    return _cached1mmField;
  }
  function sample2DImrt(x_mm, y_mm, peakGy, shiftX = 0, shiftY = 0) {
    const base = getBase2DField1mm();
    const qx = x_mm.map((v) => v + shiftX), qy = y_mm.map((v) => v + shiftY);
    const arr = resample2D(base.unit, base.gy, base.gx, qy, qx, 0.0);
    for (let i = 0; i < arr.length; i++) arr[i] *= peakGy;
    return arr;
  }

  function makeDemoRtplan(label, tech, nBeams) {
    const beams = [];
    if (tech === "VMAT") {
      const arcs = [[181, 179, 15, 312.4, 1.02], [179, 181, 345, 298.7, 0.98]];
      arcs.slice(0, nBeams).forEach(([g0, g1, col, mu, bd], idx) => {
        beams.push({
          beam_number: idx + 1, beam_name: `Arc ${idx + 1} (${idx === 0 ? "CW" : "CCW"})`,
          beam_type: "DYNAMIC", radiation_type: "PHOTON", energy_mv: "6 MV", technique: "VMAT",
          gantry_start_deg: g0, gantry_stop_deg: g1, collimator_deg: col, couch_deg: 0.0,
          n_control_points: 178, meterset_mu: mu, beam_dose_gy: bd, isocenter_mm: [0, 0, 0], mlc_leaf_pairs: 80,
        });
      });
    } else {
      [0, 52, 104, 156, 208, 260, 312].slice(0, nBeams).forEach((ga, idx) => {
        beams.push({
          beam_number: idx + 1, beam_name: `IMRT_G${ga}`, beam_type: "DYNAMIC", radiation_type: "PHOTON",
          energy_mv: "6 MV", technique: "IMRT", gantry_start_deg: ga, gantry_stop_deg: ga,
          collimator_deg: 0, couch_deg: 0, n_control_points: 42, meterset_mu: 115 + 7.5 * (idx + 1),
          beam_dose_gy: roundN(2.0 / nBeams, 3), isocenter_mm: [0, 0, 0], mlc_leaf_pairs: 60,
        });
      });
    }
    return {
      plan_label: label, plan_geometry: "PATIENT", delivery_technique: tech,
      n_beams: beams.length, n_fractions: 30, prescription_dose_gy: 60.0,
      total_mu: roundN(beams.reduce((a, b) => a + b.meterset_mu, 0), 2),
      primary_isocenter_mm: [0, 0, 0], machine_name: "Synthetic_Linac_6MV",
      beams, warnings: [], source_file: `${label}_RTPLAN.dcm`,
    };
  }

  let _cached3dBundle = null;
  function buildDemoBundle(presetId) {
    const randn = makeNormalRng(202604);
    if (presetId === "iba_2d_passing") {
      const xt = linspace(-130, 130, 261), yt = linspace(-130, 130, 261);
      const xd = linspace(-123.5, 123.5, 39), yd = linspace(-123.5, 123.5, 39);
      const dTps = sample2DImrt(xt, yt, 2.05);
      const dMeas = sample2DImrt(xd, yd, 2.05, -0.35, 0.25);
      for (let i = 0; i < dMeas.length; i++) dMeas[i] = Math.max(0, dMeas[i] * 1.003 + randn() * 0.004 * 2.05);
      return {
        case_id: "DEMO_IBA_2D_PASS", roi_masks: null, rtplan: makeDemoRtplan("DEMO_IBA_HN_VMAT", "VMAT", 2),
        rtdose: { ndim: 2, dose: dTps, shape: [261, 261], x_mm: xt, y_mm: yt, z_mm: null, spacing_mm: [1, 1], source_format: "IBA myQA TPS Plane (Synthetic Demo)", vendor: "TPS Reference", detector_model: "1.0 mm Verification Plane", original_dose_unit: "Gy", source_files: ["demo_iba_tps_1mm.csv"], warnings: [], metadata: {} },
        measurement: { ndim: 2, dose: dMeas, shape: [39, 39], x_mm: xd, y_mm: yd, z_mm: null, spacing_mm: [6.5, 6.5], source_format: "IBA myQA Patients CSV (Synthetic Demo)", vendor: "IBA Dosimetry", detector_model: "IBA MatriXX Resolution (6.50 mm)", original_dose_unit: "mGy", source_files: ["demo_iba_matrixx_res.csv"], warnings: [], metadata: {} },
      };
    }
    if (presetId === "mapcheck_2d_focal") {
      const xt = linspace(-110, 110, 221), yt = linspace(-110, 110, 221);
      const xd = linspace(-110, 110, 45), yd = linspace(-110, 110, 45);
      const dTps = sample2DImrt(xt, yt, 2.20);
      const dMeas = sample2DImrt(xd, yd, 2.20);
      for (let j = 0; j < 45; j++) {
        for (let i = 0; i < 45; i++) {
          const hs = 0.14 * 2.20 * Math.exp(-(((xd[i] + 20) ** 2 + (yd[j] - 10) ** 2) / (2 * 7.5 * 7.5)));
          dMeas[j * 45 + i] = Math.max(0, dMeas[j * 45 + i] + hs + randn() * 0.004 * 2.20);
        }
      }
      return {
        case_id: "DEMO_MAPCHECK_FOCAL", roi_masks: null, rtplan: makeDemoRtplan("DEMO_SNC_PELVIS_IMRT", "IMRT", 7),
        rtdose: { ndim: 2, dose: dTps, shape: [221, 221], x_mm: xt, y_mm: yt, z_mm: null, spacing_mm: [1, 1], source_format: "DICOM RTDOSE 2D Plane (Synthetic Demo)", vendor: "TPS Reference", detector_model: "1.0 mm TPS Dose Plane", original_dose_unit: "Gy", source_files: ["demo_pelvis_rtdose_2d.dcm"], warnings: [], metadata: {} },
        measurement: { ndim: 2, dose: dMeas, shape: [45, 45], x_mm: xd, y_mm: yd, z_mm: null, spacing_mm: [5, 5], source_format: "Sun Nuclear MapCHECK (.txt Synthetic Demo)", vendor: "Sun Nuclear Corporation", detector_model: "Sun Nuclear MapCHECK 2 (5.0 mm interp.)", original_dose_unit: "cGy", source_files: ["demo_mapcheck2_focal.txt"], warnings: [], metadata: {} },
      };
    }
    if (presetId === "ptw_mcc_2d_drift") {
      const xt = linspace(-130, 130, 261), yt = linspace(-130, 130, 261);
      const xd = linspace(-130, 130, 53), yd = linspace(-130, 130, 53);
      const dTps = sample2DImrt(xt, yt, 2.00);
      const dMeas = sample2DImrt(xd, yd, 2.00, -1.8, 0.6);
      for (let i = 0; i < dMeas.length; i++) dMeas[i] = Math.max(0, dMeas[i] * 1.024 + randn() * 0.005 * 2.00);
      return {
        case_id: "DEMO_PTW_2D_DRIFT", roi_masks: null, rtplan: makeDemoRtplan("DEMO_PTW_THORAX_VMAT", "VMAT", 2),
        rtdose: { ndim: 2, dose: dTps, shape: [261, 261], x_mm: xt, y_mm: yt, z_mm: null, spacing_mm: [1, 1], source_format: "DICOM RTDOSE 2D Plane (Synthetic Demo)", vendor: "TPS Reference", detector_model: "1.0 mm TPS Plane", original_dose_unit: "Gy", source_files: ["demo_thorax_rtdose.dcm"], warnings: [], metadata: {} },
        measurement: { ndim: 2, dose: dMeas, shape: [53, 53], x_mm: xd, y_mm: yd, z_mm: null, spacing_mm: [5, 5], source_format: "PTW VeriSoft MCC (Synthetic Demo)", vendor: "PTW-Freiburg", detector_model: "PTW OCTAVIUS Detector 1500 (5.0 mm)", original_dose_unit: "Gy", source_files: ["demo_ptw_octavius1500.mcc"], warnings: [], metadata: {} },
      };
    }

    if (_cached3dBundle) return _cached3dBundle;
    const n = 65, nxy = n * n, nTot = n * n * n;
    const coords = linspace(-96, 96, n);
    const dTps = new Float64Array(nTot);
    const rawN = new Float64Array(nTot);
    const mPtv = new Uint8Array(nTot), mSib = new Uint8Array(nTot), mCord = new Uint8Array(nTot), mPar = new Uint8Array(nTot);
    let pkVal = -1, pkZ = 0, pkY = 0, pkX = 0;

    for (let k = 0; k < n; k++) {
      const z = coords[k];
      for (let j = 0; j < n; j++) {
        const y = coords[j], row = k * nxy + j * n;
        for (let i = 0; i < n; i++) {
          const x = coords[i];
          const rEll = Math.sqrt((x / 44) ** 2 + (y / 36) ** 2 + (z / 48) ** 2);
          const base = 60.0 / (1.0 + Math.exp((rEll - 1.0) / 0.14));
          const sib = 6.0 * Math.exp(-(((x - 8) ** 2 + (y + 4) ** 2 + z * z) / (2 * 16 * 16)));
          const notch = 1.0 - 0.35 * Math.exp(-(((x + 24) ** 2 + (y - 16) ** 2 + (z / 1.4) ** 2) / (2 * 14 * 14)));
          const v = Math.max(0, (base + sib) * notch);
          dTps[row + i] = v;
          if (v > pkVal) { pkVal = v; pkZ = z; pkY = y; pkX = x; }
          rawN[row + i] = randn();
          if (rEll <= 0.85) mPtv[row + i] = 1;
          if (((x - 8) / 18) ** 2 + ((y + 4) / 18) ** 2 + (z / 18) ** 2 <= 1.0) mSib[row + i] = 1;
          if (((x + 24) / 10) ** 2 + ((y - 16) / 10) ** 2 <= 1.0 && Math.abs(z) <= 44.0) mCord[row + i] = 1;
          if (((x - 44) / 14) ** 2 + ((y - 6) / 16) ** 2 + (z / 22) ** 2 <= 1.0) mPar[row + i] = 1;
        }
      }
    }
    const corrN = gaussianBlur3D(rawN, n, n, n, 2.0);
    let sq = 0, cnt = 0;
    for (let i = 0; i < nTot; i++) if (dTps[i] >= 0.10 * pkVal) { sq += corrN[i] * corrN[i]; cnt++; }
    const rms = Math.sqrt(sq / Math.max(cnt, 1));
    const shifted = resample3D(dTps, coords, coords, coords, coords, coords.map((v) => v - 0.45), coords.map((v) => v + 0.60), 0.0);
    const dMeas = new Float64Array(nTot);
    for (let k = 0; k < n; k++) {
      const z = coords[k];
      for (let j = 0; j < n; j++) {
        const y = coords[j], row = k * nxy + j * n;
        for (let i = 0; i < n; i++) {
          const x = coords[i];
          const hs = 0.15 * pkVal * Math.exp(-(((x - pkX) ** 2 + (y - pkY) ** 2 + (z - pkZ) ** 2) / (2 * 6 * 6)));
          dMeas[row + i] = Math.max(0, shifted[row + i] + (corrN[row + i] / Math.max(rms, 1e-12)) * (0.008 * pkVal) + hs);
        }
      }
    }
    _cached3dBundle = {
      case_id: "DEMO_3D_VMAT_VOLUMETRIC",
      rtplan: makeDemoRtplan("DEMO_3D_VMAT_SIB", "VMAT", 2),
      roi_masks: {
        PTV_60Gy: { mask: mPtv, roi_type: "PTV", color_rgb: [220, 38, 38] },
        SIB_Boost_66Gy: { mask: mSib, roi_type: "GTV", color_rgb: [234, 88, 12] },
        OAR_SpinalCord: { mask: mCord, roi_type: "ORGAN", color_rgb: [16, 185, 129] },
        OAR_Parotid_L: { mask: mPar, roi_type: "ORGAN", color_rgb: [59, 130, 246] },
      },
      rtdose: { ndim: 3, dose: dTps, shape: [n, n, n], x_mm: coords, y_mm: coords, z_mm: coords, spacing_mm: [3, 3, 3], source_format: "DICOM RTDOSE 3D (Synthetic Demo)", vendor: "TPS Reference", detector_model: "3D Volumetric DICOM Grid (3.0 mm)", original_dose_unit: "Gy", plane_orientation: "3D", isocenter_mm: [0, 0, 0], source_files: ["demo_3d_vmat_rtdose.dcm"], warnings: [], metadata: {} },
      measurement: { ndim: 3, dose: dMeas, shape: [n, n, n], x_mm: coords, y_mm: coords, z_mm: coords, spacing_mm: [3, 3, 3], source_format: "3D Reconstructed Phantom RTDOSE (Synthetic Demo)", vendor: "PTW / Sun Nuclear 3D QA", detector_model: "3D Reconstructed Phantom Grid (3.0 mm)", original_dose_unit: "Gy", plane_orientation: "3D", isocenter_mm: [0, 0, 0], source_files: ["demo_3d_reconstructed_meas.dcm"], warnings: [], metadata: {} },
    };
    return _cached3dBundle;
  }

  // =========================================================================
  // 7. End-to-End Orchestrator, Slice Serializer & Client-Side Exports
  // =========================================================================
  const SESSIONS = new Map();

  function runQaAnalysis(rtdose, measurement, rtplan, rtstruct, prebuiltRoiMasks, cfgRaw, caseId) {
    const cfg = Object.assign({
      dd_pct: 3.0, dta_mm: 2.0, threshold_pct: 10.0, global_norm: true,
      gamma_search_step_2d_mm: 0.10, gamma_interp_factor_3d: 3, gamma_max_search_factor: 2.0,
      reference_role: "measurement", dci_delta_d_pct: 2.0, dci_formulation: "asymmetric",
      dci_d_low_pct: 10.0, dci_d_high_pct: 95.0, dci_step_pct: 1.0,
      dose_norm_mode: "absolute", slice_plane: "coronal", slice_offset_mm: null,
      flip_x: false, flip_y: false, rot90_k: 0, rot_deg: 0,
      shift_x_mm: 0, shift_y_mm: 0, shift_z_mm: 0, auto_align_shift: false, auto_align_max_mm: 3.0,
      run_multi_criteria: true,
    }, cfgRaw || {});

    // Cap browser 3D k for smooth interactive responsiveness (k=3 gives ~0.05% parity in <150 ms!)
    const browserK = Math.min(cfg.gamma_interp_factor_3d || 3, 3);
    const warnings = [...(rtdose.warnings || []), ...(measurement.warnings || [])];
    if (rtplan?.warnings) warnings.push(...rtplan.warnings);
    if (rtstruct?.warnings) warnings.push(...rtstruct.warnings);

    const aligned = alignDosePair(rtdose, measurement, rtplan, cfg);
    warnings.push(...aligned.warnings);

    const ndim = aligned.ndim, refArr = aligned.ref_dose, evalArr = aligned.eval_dose;
    let dMaxRef = 0, dMaxEval = 0;
    for (let i = 0; i < refArr.length; i++) {
      if (refArr[i] > dMaxRef) dMaxRef = refArr[i];
      if (evalArr[i] > dMaxEval) dMaxEval = evalArr[i];
    }
    const threshVal = (cfg.threshold_pct / 100.0) * dMaxRef;
    const diffPct = new Float64Array(refArr.length);
    let actCnt = 0, sumDiff = 0, sumSq = 0, maxAbs = 0;
    const actRef = [], actEval = [];
    for (let i = 0; i < refArr.length; i++) {
      const df = 100.0 * (evalArr[i] - refArr[i]) / Math.max(dMaxRef, 1e-12);
      diffPct[i] = df;
      if (refArr[i] >= threshVal) {
        actCnt++; sumDiff += df; sumSq += df * df;
        if (Math.abs(df) > maxAbs) maxAbs = Math.abs(df);
        actRef.push(refArr[i]); actEval.push(evalArr[i]);
      }
    }
    const meanDiff = actCnt ? sumDiff / actCnt : 0;
    const sdDiff = actCnt ? Math.sqrt(Math.max(0, sumSq / actCnt - meanDiff * meanDiff)) : 0;
    const rmse = actCnt ? Math.sqrt(sumSq / actCnt) : 0;
    const doseDiffStats = {
      n_active_points: actCnt, active_fraction_pct: roundN(100.0 * actCnt / Math.max(refArr.length, 1), 2),
      ref_max_gy: roundN(dMaxRef, 5), eval_max_gy: roundN(dMaxEval, 5),
      mean_signed_diff_pct: roundN(meanDiff, 3), sd_diff_pct: roundN(sdDiff, 3),
      rmse_pct: roundN(rmse, 3), max_abs_diff_pct: roundN(maxAbs, 3),
    };

    const gOpts = { dd_pct: cfg.dd_pct, dta_mm: cfg.dta_mm, threshold_pct: cfg.threshold_pct, global_norm: cfg.global_norm, search_step_mm: cfg.gamma_search_step_2d_mm, interp_factor: browserK, max_search_factor: cfg.gamma_max_search_factor };
    const primaryGamma = ndim === 2
      ? computeGamma2D(aligned.x_mm, aligned.y_mm, refArr, aligned.eval_native.x_mm, aligned.eval_native.y_mm, aligned.eval_native.dose, gOpts)
      : computeGamma3D(refArr, evalArr, aligned.shape, aligned.spacing_mm, gOpts);

    const primaryDci = computeDci(refArr, evalArr, { delta_d_pct: cfg.dci_delta_d_pct, formulation: cfg.dci_formulation, d_low_pct: cfg.dci_d_low_pct, d_high_pct: cfg.dci_d_high_pct, step_pct: cfg.dci_step_pct });

    // Mandatory TG-218 Before-vs-After Shift Transparency Audit
    let unshiftedComparison = null;
    if (aligned.unshifted_eval) {
      const gUn = ndim === 2
        ? computeGamma2D(aligned.x_mm, aligned.y_mm, refArr, aligned.unshifted_native.x_mm, aligned.unshifted_native.y_mm, aligned.unshifted_native.dose, gOpts)
        : computeGamma3D(refArr, aligned.unshifted_eval, aligned.shape, aligned.spacing_mm, { ...gOpts, interp_factor: 1 });
      const dUn = computeDci(refArr, aligned.unshifted_eval, { delta_d_pct: cfg.dci_delta_d_pct, formulation: cfg.dci_formulation, d_low_pct: cfg.dci_d_low_pct, d_high_pct: cfg.dci_d_high_pct, step_pct: cfg.dci_step_pct });
      unshiftedComparison = {
        applied_shift_mm: aligned.applied_shift_mm,
        unshifted_gpr_pct: roundN(gUn.gamma_pass_rate, 2), shifted_gpr_pct: roundN(primaryGamma.gamma_pass_rate, 2),
        delta_gpr_pp: roundN(primaryGamma.gamma_pass_rate - gUn.gamma_pass_rate, 2),
        unshifted_dci_pr_pct: dUn.dci_pass_rate, shifted_dci_pr_pct: primaryDci.dci_pass_rate,
        delta_dci_pr_pp: (primaryDci.dci_pass_rate != null && dUn.dci_pass_rate != null) ? roundN(primaryDci.dci_pass_rate - dUn.dci_pass_rate, 2) : null,
      };
    }

    // Multi-Criteria Sweeps
    const multiGamma = [], multiDci = [], multiDciCurves = {};
    if (cfg.run_multi_criteria) {
      const crits = [[3, 3], [3, 2], [2, 2], [2, 1], [1, 1]];
      if (!crits.some(([a, b]) => Math.abs(a - cfg.dd_pct) < 1e-6 && Math.abs(b - cfg.dta_mm) < 1e-6)) crits.push([cfg.dd_pct, cfg.dta_mm]);
      for (const [dd, dta] of crits) {
        let gm;
        if (Math.abs(dd - cfg.dd_pct) < 1e-6 && Math.abs(dta - cfg.dta_mm) < 1e-6) gm = primaryGamma;
        else if (ndim === 2) gm = computeGamma2D(aligned.x_mm, aligned.y_mm, refArr, aligned.eval_native.x_mm, aligned.eval_native.y_mm, aligned.eval_native.dose, { ...gOpts, dd_pct: dd, dta_mm: dta });
        else gm = computeGamma3D(refArr, evalArr, aligned.shape, aligned.spacing_mm, { ...gOpts, dd_pct: dd, dta_mm: dta, interp_factor: Math.min(browserK, 2) });
        multiGamma.push(gammaSummaryDict(gm));
      }
      for (const dt of [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]) {
        const dm = Math.abs(dt - cfg.dci_delta_d_pct) < 1e-6 ? primaryDci : computeDci(refArr, evalArr, { delta_d_pct: dt, formulation: cfg.dci_formulation, d_low_pct: cfg.dci_d_low_pct, d_high_pct: cfg.dci_d_high_pct, step_pct: cfg.dci_step_pct });
        if ([1.0, 1.5, 2.0, 3.0].includes(dt)) multiDciCurves[`${dt}%`] = dm.dci_values;
        const { levels_pct, dci_values, shell_counts, ...rest } = dm;
        multiDci.push(rest);
      }
    }

    const gammaHistogram = computeGammaHistogram(primaryGamma.g_act);
    const dAxisMax = Math.max(dMaxRef, dMaxEval, 1e-6) * 1.04;
    const [dvhDose, dvhRef] = computeDvhCurve(actRef, dAxisMax, 80);
    const [, dvhEval] = computeDvhCurve(actEval, dAxisMax, 80);
    const globalDvh = { label: ndim === 3 ? "Active Volume DVH (≥ Threshold)" : "Active Area DAH (≥ Threshold)", dose_gy: dvhDose, ref_pct: dvhRef, eval_pct: dvhEval };

    // Optional RTSTRUCT or Prebuilt Demo ROIs
    let roiMasksToEval = {};
    let rtstructSummary = null;
    if (ndim === 3 && rtstruct && aligned.z_mm) {
      rtstructSummary = { structure_set_label: rtstruct.structure_set_label, n_rois: rtstruct.rois.length, roi_names: rtstruct.rois.map((r) => r.name), source_file: rtstruct.source_file };
      for (const roi of rtstruct.rois) {
        const m = rasterizeRoi3D(roi, aligned.x_mm, aligned.y_mm, aligned.z_mm);
        roiMasksToEval[roi.name] = { mask: m, roi_type: roi.roi_type, color_rgb: roi.color_rgb };
      }
    } else if (prebuiltRoiMasks) {
      roiMasksToEval = prebuiltRoiMasks;
      rtstructSummary = { structure_set_label: "Synthetic Clinical Structures (Demo)", n_rois: Object.keys(prebuiltRoiMasks).length, roi_names: Object.keys(prebuiltRoiMasks), source_file: "demo_rtstruct.dcm" };
    }
    const voxCc = ndim === 3 ? (aligned.spacing_mm[0] * aligned.spacing_mm[1] * aligned.spacing_mm[2] / 1000.0) : (aligned.spacing_mm[0] * aligned.spacing_mm[1] / 100.0);
    const roiMetrics = Object.keys(roiMasksToEval).length
      ? evaluateRoiMasks(roiMasksToEval, refArr, evalArr, primaryGamma.gamma_map, voxCc, cfg.dci_delta_d_pct, cfg.dci_d_high_pct) : [];

    const gpr = primaryGamma.gamma_pass_rate;
    const tg218Status = gpr >= 95 ? "PASS (Tolerance ≥ 95%)" : gpr >= 90 ? "BORDERLINE (Action 90–95%)" : "ACTION REQUIRED (< 90%)";
    const dciFlag = (primaryDci.dci_pass_rate !== null && primaryDci.dci_pass_rate < 90) || (primaryDci.p95_dci === "Inf") || (typeof primaryDci.p95_dci === "number" && primaryDci.p95_dci > 1.5);
    const discordance = (gpr >= 95 && !dciFlag) ? "Concordant Pass"
      : (gpr >= 95 && dciFlag) ? "Type A Discordance (Gamma Pass / DCI Flag)"
        : (gpr < 95 && !dciFlag) ? "Type B Discordance (Gamma Fail / DCI Pass)" : "Concordant Fail";

    const clinicalFlags = {
      tg218_status: tg218Status, dci_flag: dciFlag, discordance_class: discordance,
      hot_cold_summary: `Hot fails (+γ>1): ${roundN(primaryGamma.pct_hot_fail, 2)}% · Cold fails (−γ<−1): ${roundN(primaryGamma.pct_cold_fail, 2)}%`,
      stratified_gamma_note: `Continuous tail: γ95 = ${roundN(primaryGamma.gamma_95, 3)}, γ99.9 = ${roundN(primaryGamma.gamma_999, 3)}, γmax = ${roundN(primaryGamma.max_gamma, 3)}`,
      sparse_shell_warning: primaryDci.n_low_shell > 0 ? `${primaryDci.n_low_shell}/${primaryDci.n_levels_total} dose levels have <5 reference elements (min shell = ${primaryDci.min_shell_count}).` : "Zero sparse dose shells (<5 elements).",
      high_dose_advisory: (ndim === 3 && cfg.dci_d_high_pct <= 95) ? "Recommended: raise D_high to 98–99% in 3D volumetric DCI to avoid >95% target-overdose blind spot." : "D_high upper cutoff covers high-dose target core.",
    };

    const sid = "loc_" + Math.random().toString(16).slice(2, 12);
    const sessionObj = {
      session_id: sid, case_id: caseId, analysis_ndim: ndim, config: cfg,
      rtdose: makeDoseSummary(rtdose), measurement: makeDoseSummary(measurement),
      rtplan: rtplan || null, rtstruct: rtstructSummary,
      registration: { mode: aligned.mode, orientation_ops: aligned.orientation_ops, applied_shift_mm: aligned.applied_shift_mm },
      primary_gamma: gammaSummaryDict(primaryGamma), primary_dci: primaryDci,
      multi_gamma: multiGamma, multi_dci: multiDci, multi_dci_curves: multiDciCurves,
      gamma_histogram: gammaHistogram, global_dvh: globalDvh, roi_metrics: roiMetrics,
      unshifted_comparison: unshiftedComparison, dose_diff_stats: doseDiffStats,
      clinical_flags: clinicalFlags, warnings,
      _arrays: { shape: aligned.shape, ref: refArr, eval: evalArr, diff: diffPct, gm: primaryGamma.gamma_map, sgm: primaryGamma.gamma_signed_map, x: aligned.x_mm, y: aligned.y_mm, z: aligned.z_mm },
    };
    if (SESSIONS.size > 16) SESSIONS.delete(SESSIONS.keys().next().value);
    SESSIONS.set(sid, sessionObj);

    const { _arrays, ...apiPayload } = sessionObj;
    apiPayload.initial_slice = getSlice(sid, "axial", null);
    return apiPayload;
  }

  function gammaSummaryDict(gm) {
    return {
      dd_pct: gm.dd_pct, dta_mm: gm.dta_mm, threshold_pct: gm.threshold_pct, global_norm: gm.global_norm,
      n_evaluated: gm.n_evaluated, gamma_pass_rate: roundN(gm.gamma_pass_rate, 3),
      mean_gamma: roundN(gm.mean_gamma, 4), median_gamma: roundN(gm.median_gamma, 4),
      gamma_95: roundN(gm.gamma_95, 4), gamma_99: roundN(gm.gamma_99, 4),
      gamma_999: roundN(gm.gamma_999, 4), max_gamma: roundN(gm.max_gamma, 4),
      pct_hot_fail: roundN(gm.pct_hot_fail, 2), pct_cold_fail: roundN(gm.pct_cold_fail, 2),
      elapsed_ms: gm.elapsed_ms, backend: gm.backend,
    };
  }

  function to2DMat(flat, rows, cols, ndigits) {
    const out = new Array(rows);
    for (let r = 0; r < rows; r++) {
      const row = new Array(cols), b = r * cols;
      for (let c = 0; c < cols; c++) row[c] = roundN(flat[b + c], ndigits);
      out[r] = row;
    }
    return out;
  }

  function getSlice(sid, plane = "axial", index = null) {
    const s = SESSIONS.get(sid);
    if (!s) throw new Error("Session expired.");
    const A = s._arrays;
    if (s.analysis_ndim === 2) {
      const [ny, nx] = A.shape;
      let dMax = 0; for (let i = 0; i < A.ref.length; i++) if (A.ref[i] > dMax) dMax = A.ref[i];
      return {
        plane: "2D", slice_index: 0, n_slices: 1, slice_coord_mm: 0.0, shape: [ny, nx],
        h_label: "X (mm)", v_label: "Y (mm)",
        h_axis_mm: Array.from(A.x).map((v) => roundN(v, 2)), v_axis_mm: Array.from(A.y).map((v) => roundN(v, 2)),
        dose_max_gy: roundN(dMax, 4),
        ref_dose: to2DMat(A.ref, ny, nx, 4), eval_dose: to2DMat(A.eval, ny, nx, 4),
        diff_pct: to2DMat(A.diff, ny, nx, 2), gamma_map: to2DMat(A.gm, ny, nx, 3), gamma_signed: to2DMat(A.sgm, ny, nx, 3),
      };
    }
    const [nz, ny, nx] = A.shape, nxy = ny * nx;
    const p = (plane || "axial").toLowerCase();
    let rows, cols, nSlices, idx, coord, hAx, vAx, hLbl, vLbl;
    const extract = (src) => {
      const out = new Float64Array(rows * cols);
      if (p === "axial") {
        const b = idx * nxy;
        for (let i = 0; i < nxy; i++) out[i] = src[b + i];
      } else if (p === "coronal") {
        for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) out[k * nx + i] = src[k * nxy + idx * nx + i];
      } else {
        for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) out[k * ny + j] = src[k * nxy + j * nx + idx];
      }
      return out;
    };
    if (p === "coronal") {
      nSlices = ny; idx = index === null ? (ny >> 1) : Math.max(0, Math.min(ny - 1, index));
      rows = nz; cols = nx; coord = A.y[idx]; hAx = A.x; vAx = A.z; hLbl = "X (mm)"; vLbl = "Z (mm)";
    } else if (p === "sagittal") {
      nSlices = nx; idx = index === null ? (nx >> 1) : Math.max(0, Math.min(nx - 1, index));
      rows = nz; cols = ny; coord = A.x[idx]; hAx = A.y; vAx = A.z; hLbl = "Y (mm)"; vLbl = "Z (mm)";
    } else {
      nSlices = nz; idx = index === null ? (nz >> 1) : Math.max(0, Math.min(nz - 1, index));
      rows = ny; cols = nx; coord = A.z[idx]; hAx = A.x; vAx = A.y; hLbl = "X (mm)"; vLbl = "Y (mm)";
    }
    let dMax = 0; for (let i = 0; i < A.ref.length; i++) if (A.ref[i] > dMax) dMax = A.ref[i];
    return {
      plane: p, slice_index: idx, n_slices: nSlices, slice_coord_mm: roundN(coord, 2), shape: [rows, cols],
      h_label: hLbl, v_label: vLbl,
      h_axis_mm: Array.from(hAx).map((v) => roundN(v, 2)), v_axis_mm: Array.from(vAx).map((v) => roundN(v, 2)),
      dose_max_gy: roundN(dMax, 4),
      ref_dose: to2DMat(extract(A.ref), rows, cols, 4), eval_dose: to2DMat(extract(A.eval), rows, cols, 4),
      diff_pct: to2DMat(extract(A.diff), rows, cols, 2), gamma_map: to2DMat(extract(A.gm), rows, cols, 3),
      gamma_signed: to2DMat(extract(A.sgm), rows, cols, 3),
    };
  }

  // ---- Client-Side Exports (PDF Print Report, Excel SpreadsheetML .xls, CSV, JSON) ----
  function triggerDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = filename; document.body.appendChild(a); a.click();
    setTimeout(() => { URL.revokeObjectURL(url); a.remove(); }, 500);
  }

  function exportSession(sid, fmt) {
    const s = SESSIONS.get(sid);
    if (!s) return;
    const cid = s.case_id.replace(/[^a-zA-Z0-9_-]/g, "_");
    if (fmt === "json") {
      const { _arrays, ...clean } = s;
      triggerDownload(new Blob([JSON.stringify(clean, null, 2)], { type: "application/json" }), `${cid}_QA_Summary.json`);
      return;
    }
    if (fmt === "csv") {
      const d = s.primary_dci;
      const lines = ["dose_level_pct,dci_value,ref_shell_count"];
      for (let i = 0; i < d.levels_pct.length; i++) lines.push(`${d.levels_pct[i]},${d.dci_values[i] ?? ""},${d.shell_counts[i]}`);
      triggerDownload(new Blob([lines.join("\n")], { type: "text/csv" }), `${cid}_DCI_Curve.csv`);
      return;
    }
    if (fmt === "xlsx") {
      const esc = (v) => String(v ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
      const sheetXml = (name, rows) => `<Worksheet ss:Name="${esc(name)}"><Table>` +
        rows.map((r) => "<Row>" + r.map((c) => {
          const isNum = typeof c === "number" && Number.isFinite(c);
          return `<Cell><Data ss:Type="${isNum ? "Number" : "String"}">${esc(c)}</Data></Cell>`;
        }).join("") + "</Row>").join("") + "</Table></Worksheet>";
      const g = s.primary_gamma, d = s.primary_dci;
      const sumRows = [
        ["Parameter", "Value"], ["Case ID", s.case_id], ["Dimension", `${s.analysis_ndim}D`],
        ["Gamma Criterion", `${g.dd_pct}%/${g.dta_mm} mm (${g.global_norm ? "Global" : "Local"})`],
        ["Gamma Pass Rate (%)", g.gamma_pass_rate], ["+Hot / -Cold Fail (%)", `+${g.pct_hot_fail} / -${g.pct_cold_fail}`],
        ["Gamma 95 / 99.9 / Max", `${g.gamma_95} / ${g.gamma_999} / ${g.max_gamma}`],
        ["DCI Pass Rate (%)", d.dci_pass_rate], ["DCI Mean / P95 / Max", `${d.mean_dci} / ${d.p95_dci} / ${d.max_dci}`],
        ["TG-218 Advisory", s.clinical_flags.tg218_status], ["Concordance", s.clinical_flags.discordance_class],
      ];
      const mgRows = [["Criterion", "GPR (%)", "Mean γ", "γ95", "γ99.9", "γmax", "+Hot %", "-Cold %"], ...(s.multi_gamma || []).map((r) => [`${r.dd_pct}%/${r.dta_mm} mm`, r.gamma_pass_rate, r.mean_gamma, r.gamma_95, r.gamma_999, r.max_gamma, r.pct_hot_fail, r.pct_cold_fail])];
      const dciRows = [["dose_level_pct", "dci_value", "ref_shell_count"], ...d.levels_pct.map((lv, i) => [lv, d.dci_values[i] ?? "", d.shell_counts[i]])];
      let sheets = sheetXml("Summary", sumRows) + sheetXml("Multi_Gamma", mgRows) + sheetXml("DCI_Curve", dciRows);
      if (s.roi_metrics?.length) {
        const roiRows = [["Structure", "Type", "Vol (cc)", "GPR (%)", "γ95", "γ99.9", "DCI-PR (%)", "Ref D95 (Gy)", "Ref Dmean (Gy)", "ΔD95 (%)", "ΔDmean (%)"],
          ...s.roi_metrics.map((r) => [r.name, r.roi_type, r.volume_cc, r.gpr_pct, r.gamma_95, r.gamma_999, r.dci_pr_pct ?? "", r.ref_d95_gy, r.ref_dmean_gy, r.delta_d95_pct ?? "", r.delta_dmean_pct ?? ""])];
        sheets += sheetXml("RTSTRUCT_ROIs", roiRows);
      }
      const xml = `<?xml version="1.0"?><?mso-application progid="Excel.Sheet"?><Workbook xmlns="urn:schemas-microsoft-com:office:spreadsheet" xmlns:ss="urn:schemas-microsoft-com:office:spreadsheet"><DocumentProperties xmlns="urn:schemas-microsoft-com:office:office"><Author>Thanh Tai Duong</Author><LastAuthor>Thanh Tai Duong</LastAuthor></DocumentProperties>${sheets}</Workbook>`;
      triggerDownload(new Blob([xml], { type: "application/vnd.ms-excel" }), `${cid}_QA_Results.xls`);
      return;
    }
    if (fmt === "pdf") {
      // Capture crisp canvases right from the live cockpit into a clean printable clinical PDF report!
      const snap = (id) => { const c = document.getElementById(id); return c ? c.toDataURL("image/png") : ""; };
      const g = s.primary_gamma, d = s.primary_dci;
      const w = window.open("", "_blank");
      if (!w) { alert("Please allow popups to open the printable PDF QA report."); return; }
      const roiHtml = s.roi_metrics?.length ? `<h3>Anatomy-Aware RTSTRUCT ROI Summary</h3><table><thead><tr><th>Structure</th><th>Type</th><th>Vol (cc)</th><th>GPR (%)</th><th>γ95/γ99.9</th><th>DCI-PR (%)</th><th>Ref D95/Dmean</th><th>ΔD95/ΔDmean</th></tr></thead><tbody>` +
        s.roi_metrics.map((r) => `<tr><td>${r.name}</td><td>${r.roi_type}</td><td>${r.volume_cc}</td><td>${r.gpr_pct}</td><td>${r.gamma_95}/${r.gamma_999}</td><td>${r.dci_pr_pct ?? "—"}</td><td>${r.ref_d95_gy}/${r.ref_dmean_gy} Gy</td><td>${r.delta_d95_pct ?? "—"}% / ${r.delta_dmean_pct ?? "—"}%</td></tr>`).join("") + `</tbody></table>` : "";
      w.document.write(`<!DOCTYPE html><html><head><title>DCI-QA Studio Report — ${s.case_id}</title><style>
        body{font-family:"Times New Roman",serif;color:#000;margin:24px;font-size:11pt;line-height:1.35}
        h1{font-size:14pt;margin:0 0 4px} h3{font-size:11.5pt;margin:12px 0 4px;border-bottom:1px solid #000}
        table{width:100%;border-collapse:collapse;margin:6px 0;font-size:9.5pt}
        th,td{border-bottom:0.5px solid #999;padding:3px 6px;text-align:center} th{border-top:1px solid #000;border-bottom:1px solid #000}
        .imgs{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin:8px 0} .imgs img{width:100%;border:1px solid #ccc}
        .charts{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:8px 0} .charts img{width:100%;border:1px solid #ccc}
        .disc{font-size:8.5pt;margin-top:14px;border-top:1px solid #000;padding-top:6px;text-align:justify}
      </style></head><body>
        <h1>DCI-QA Studio v2.0 Pro — Patient-Specific QA Report (${s.case_id})</h1>
        <div><strong>Dimension:</strong> ${s.analysis_ndim}D · <strong>Registration:</strong> ${s.registration.mode} · <strong>Status:</strong> ${s.clinical_flags.tg218_status} · <strong>Concordance:</strong> ${s.clinical_flags.discordance_class}</div>
        <table><thead><tr><th>Gamma (${g.dd_pct}%/${g.dta_mm} mm)</th><th>γ95 / γ99.9 / γmax</th><th>+Hot / −Cold Fail</th><th>DCI (δD=${d.delta_d_pct}%)</th><th>DCI95 / Mean</th><th>Signed ΔD / RMSE</th></tr></thead>
        <tbody><tr><td><strong>${g.gamma_pass_rate}%</strong></td><td>${g.gamma_95} / ${g.gamma_999} / ${g.max_gamma}</td><td>+${g.pct_hot_fail}% / −${g.pct_cold_fail}%</td><td><strong>${d.dci_pass_rate}%</strong></td><td>${d.p95_dci} / ${d.mean_dci}</td><td>${s.dose_diff_stats.mean_signed_diff_pct}% / ${s.dose_diff_stats.rmse_pct}%</td></tr></tbody></table>
        <div class="imgs"><img src="${snap("cvRef")}"/><img src="${snap("cvEval")}"/><img src="${snap("cvDiff")}"/><img src="${snap("cvGamma")}"/></div>
        <div class="charts"><img src="${snap("cvProfile")}"/><img src="${snap("cvDciQuick")}"/></div>
        ${roiHtml}
        <div class="disc"><strong>References &amp; Non-Clinical Governance Disclaimer:</strong> Low et al. (Med. Phys. 1998); Wendling et al. (Med. Phys. 2007); AAPM TG-218 (Miften et al., Med. Phys. 2018); Kuperman &amp; Altundal (Med. Phys. 2025;52:4804–4814). Executed 100% locally inside the user's web browser (zero cloud upload). Open-source academic research and secondary-verification software; NOT FDA/CE cleared to replace commissioned clinical QA systems.</div>
      </body></html>`);
      w.document.close();
      setTimeout(() => w.print(), 350);
    }
  }

  // Expose Clean Public Local API Matching FastAPI Endpoints 1:1
  window.DCIQALocalEngine = {
    health: () => ({ status: "ok", mode: "browser_local", numba_accelerated: false, supported_formats: SUPPORTED_FORMATS, demo_presets: DEMO_PRESETS }),
    runDemo: (presetId, cfg) => {
      const b = buildDemoBundle(presetId);
      return runQaAnalysis(b.rtdose, b.measurement, b.rtplan, null, b.roi_masks, cfg, b.case_id);
    },
    runBatchDemo: (cfg) => {
      const rows = DEMO_PRESETS.map((p) => {
        const b = buildDemoBundle(p.id);
        const res = runQaAnalysis(b.rtdose, b.measurement, b.rtplan, null, b.roi_masks, { ...cfg, run_multi_criteria: false }, b.case_id);
        const g = res.primary_gamma, d = res.primary_dci;
        return {
          session_id: res.session_id, preset_id: p.id, case_id: res.case_id, ndim: `${res.analysis_ndim}D`,
          vendor: res.measurement.vendor, detector: res.measurement.detector_model,
          gpr_pct: g.gamma_pass_rate, gamma_95: g.gamma_95, gamma_999: g.gamma_999,
          pct_hot_fail: g.pct_hot_fail, pct_cold_fail: g.pct_cold_fail,
          dci_pr_pct: d.dci_pass_rate, dci_95: d.p95_dci,
          tg218_status: res.clinical_flags.tg218_status, discordance: res.clinical_flags.discordance_class,
          runtime_ms: roundN(g.elapsed_ms + d.elapsed_ms, 1),
        };
      });
      return { n_cases: rows.length, cases: rows };
    },
    analyzeFiles: async (rtdFiles, measFiles, rtplanFile, rtstructFile, caseId, cfg) => {
      const rtdose = await parseUploadedDoseFiles(rtdFiles);
      const meas = await parseUploadedDoseFiles(measFiles);
      let rtplan = null, rtstruct = null;
      if (rtplanFile) {
        const pd = parseDicomBuffer(await rtplanFile.arrayBuffer(), rtplanFile.name);
        if (pd.modality !== "RTPLAN") throw new Error(`Expected RTPLAN in ${rtplanFile.name}, got ${pd.modality}`);
        rtplan = parseDicomRtplan(pd);
      }
      if (rtstructFile) {
        const pd = parseDicomBuffer(await rtstructFile.arrayBuffer(), rtstructFile.name);
        if (pd.modality !== "RTSTRUCT") throw new Error(`Expected RTSTRUCT in ${rtstructFile.name}, got ${pd.modality}`);
        rtstruct = parseDicomRtstruct(pd);
      }
      return runQaAnalysis(rtdose, meas, rtplan, rtstruct, null, cfg, caseId || "PSQA_Case");
    },
    getSlice,
    exportSession,
  };
})();
