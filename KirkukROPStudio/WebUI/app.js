(() => {
  'use strict';

  const bridge = {
    send(payload) {
      if (window.chrome && window.chrome.webview) {
        window.chrome.webview.postMessage(payload);
      }
    }
  };

  const state = {
    dataset: null,
    config: { nHidden: 4, alpha: 8.0, epochs: 500, cvMode: 'bitgroup' },
    training: null,
    glossary: [],
    figures: [],
    selectedParityModel: 'hybrid',
    selectedSweep: 'wob',
    glossaryCategory: 'All',
    lastSweeps: { wobSweep: [], rpmSweep: [] },
    lastHeatmap: null,
    charts: {}
  };

  const $ = (id) => document.getElementById(id);

  // ---------- Toast ----------
  function showToast(level, message) {
    const host = $('toastHost');
    const el = document.createElement('div');
    el.className = `toast toast-${level === 'error' ? 'error' : 'success'}`;
    el.textContent = message;
    host.appendChild(el);
    setTimeout(() => el.remove(), 4200);
  }

  // ---------- Tabs ----------
  function initTabs() {
    document.querySelectorAll('.tab-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const target = btn.dataset.tab;
        document.querySelectorAll('.tab-btn').forEach((b) => {
          const active = b.dataset.tab === target;
          b.classList.toggle('active', active);
          b.setAttribute('aria-selected', String(active));
        });
        document.querySelectorAll('.tab-panel').forEach((p) => {
          p.classList.toggle('active', p.id === `tab-${target}`);
        });
        // Resize Chart.js canvases cleanly on tab switch
        Object.values(state.charts).forEach((ch) => ch && ch.resize());
        if (target === 'predictor' && state.lastHeatmap) {
          drawHeatmap(state.lastHeatmap, getCurrentSimPoint());
        }
      });
    });
  }

  // ---------- Tab 1: Data & Multi-Well ----------
  function renderDataTab() {
    const ds = state.dataset;
    if (!ds) return;

    $('metaRows').textContent = `${ds.rowCount} Intervals · ${ds.distinctWells} Well${ds.distinctWells > 1 ? 's' : ''} · TD ${ds.maxDepthM.toLocaleString()} m`;
    $('badgeWellCount').textContent = `${ds.distinctWells} Well${ds.distinctWells > 1 ? 's' : ''}`;

    $('dataKpis').innerHTML = [
      { label: 'Total Clean Intervals', val: ds.rowCount, sub: `${ds.distinctWells} distinct well(s)` },
      { label: 'Total Depth (TD)', val: `${ds.maxDepthM.toLocaleString()} m`, sub: 'Measured depth' },
      { label: 'Mean ROP', val: `${ds.meanRop.toFixed(2)} m/h`, sub: 'On-bottom average' },
      { label: 'Median ROP', val: `${ds.medianRop.toFixed(2)} m/h`, sub: '50th percentile' },
      { label: 'Peak ROP', val: `${ds.peakRop.toFixed(2)} m/h`, sub: 'Max interval rate' }
    ].map((k) => `
      <div class="kpi-card">
        <span class="kpi-label">${k.label}</span>
        <strong class="kpi-val num">${k.val}</strong>
        <span class="kpi-sub">${k.sub}</span>
      </div>
    `).join('');

    $('wellsTable').querySelector('tbody').innerHTML = ds.wellSummaries.map((w) => `
      <tr>
        <td><strong>${escapeHtml(w.wellId)}</strong></td>
        <td class="num">${w.rows}</td>
        <td class="num">${w.minDepth.toFixed(0)} – ${w.maxDepth.toFixed(0)}</td>
        <td class="num">${w.bitRuns}</td>
        <td class="num">${w.meanRop.toFixed(2)}</td>
      </tr>
    `).join('');

    $('holeTable').querySelector('tbody').innerHTML = ds.holeSummary.map((h) => `
      <tr>
        <td class="num"><strong>${h.holeSizeIn}"</strong></td>
        <td class="num">${h.rows}</td>
        <td class="num">${h.depthFromM.toFixed(0)} – ${h.depthToM.toFixed(0)}</td>
        <td class="num">${h.meanRop.toFixed(2)}</td>
        <td class="num">${h.meanWob.toFixed(2)}</td>
        <td class="num">${h.meanRpm.toFixed(1)}</td>
        <td class="num">${h.meanMw.toFixed(2)}</td>
      </tr>
    `).join('');

    renderIntervalsTable($('dataFilterInput').value);
    updateSliderBoundsDisplay();
  }

  function renderIntervalsTable(filterText) {
    const ds = state.dataset;
    if (!ds) return;
    const q = (filterText || '').trim().toLowerCase();
    const rows = ds.previewRows.filter((r) => {
      if (!q) return true;
      return r.wellId.toLowerCase().includes(q) ||
        String(r.bitNo).includes(q) ||
        String(r.holeSizeIn).includes(q);
    });

    $('intervalsTable').querySelector('tbody').innerHTML = rows.map((r) => `
      <tr>
        <td>${escapeHtml(r.wellId)}</td>
        <td class="num">${r.day}</td>
        <td class="num">${r.holeSizeIn}"</td>
        <td class="num">${r.bitNo}</td>
        <td class="num">${r.depthFromM.toFixed(0)}</td>
        <td class="num">${r.depthToM.toFixed(0)}</td>
        <td class="num">${r.drillHr.toFixed(1)}</td>
        <td class="num"><strong>${r.ropMh.toFixed(2)}</strong></td>
        <td class="num">${r.wobTon.toFixed(1)}</td>
        <td class="num">${r.rpm.toFixed(0)}</td>
        <td class="num">${r.ppPsi.toFixed(0)}</td>
        <td class="num">${r.qLmin.toFixed(0)}</td>
        <td class="num">${r.mwGcc.toFixed(2)}</td>
        <td class="num">${r.bitCumHr.toFixed(1)}</td>
      </tr>
    `).join('');
  }

  // ---------- Tab 2: 4-Model Training & CV ----------
  function renderTrainingTab() {
    const tr = state.training;
    const ds = state.dataset;
    if (!tr || !ds) return;

    $('metaCvMode').textContent = tr.cvModeLabel;
    $('badgeCvSummary').textContent = `${tr.cvModeLabel} · ${tr.trainTimeMs} ms`;
    $('trainStatusText').textContent = `Trained in ${tr.trainTimeMs} ms`;

    // Sync CV buttons & Blind Well availability
    const blindBtn = $('btnCvBlindWell');
    const canBlind = ds.distinctWells >= 2;
    blindBtn.disabled = !canBlind;
    blindBtn.title = canBlind
      ? `Leave-One-Well-Out CV across ${ds.distinctWells} wells`
      : 'Disabled: requires at least 2 distinct Well IDs loaded (currently only 1 well).';

    document.querySelectorAll('[data-cv]').forEach((b) => {
      b.classList.toggle('active', b.dataset.cv === state.config.cvMode);
    });

    // Metrics Table
    const bestR2 = Math.max(...tr.metrics.map((m) => m.groupCvR2));
    $('metricsTable').querySelector('tbody').innerHTML = tr.metrics.map((m) => `
      <tr class="${m.groupCvR2 === bestR2 ? 'row-best' : ''}">
        <td>${escapeHtml(m.modelName)}</td>
        <td class="num">${m.groupCvR2.toFixed(4)}</td>
        <td class="num">${m.groupCvRmse.toFixed(3)}</td>
        <td class="num">${m.groupCvMae.toFixed(3)}</td>
        <td class="num">${m.groupCvAapePct.toFixed(2)}%</td>
        <td class="num">${m.randomCvR2.toFixed(4)}</td>
        <td class="num">${m.randomCvRmse.toFixed(3)}</td>
      </tr>
    `).join('');

    renderDepthTrackChart(tr.oofPoints);
    renderParityAndResidualCharts(tr.oofPoints, state.selectedParityModel);
    renderPfiChart(tr.featureImportance);
  }

  function renderDepthTrackChart(oof) {
    destroyChart('depthTrack');
    const s17 = [], s12 = [], s85 = [];
    oof.forEach((p) => {
      const pt = { x: p.actualRop, y: p.midDepthM };
      if (p.holeSizeIn >= 15) s17.push(pt);
      else if (p.holeSizeIn >= 10) s12.push(pt);
      else s85.push(pt);
    });

    state.charts.depthTrack = new Chart($('chartDepthTrack'), {
      type: 'scatter',
      data: {
        datasets: [
          { label: 'Actual 17.5"', data: s17, backgroundColor: '#1E40AF', pointRadius: 4 },
          { label: 'Actual 12.25"', data: s12, backgroundColor: '#0D9488', pointRadius: 4 },
          { label: 'Actual 8.5"', data: s85, backgroundColor: '#D97706', pointRadius: 4 },
          {
            label: 'Hybrid BYM-ANN',
            type: 'line',
            data: oof.map((p) => ({ x: p.hybridPred, y: p.midDepthM })),
            borderColor: '#1E40AF',
            borderWidth: 2,
            pointRadius: 0,
            tension: 0.15
          },
          {
            label: 'MLP-ANN',
            type: 'line',
            data: oof.map((p) => ({ x: p.annPred, y: p.midDepthM })),
            borderColor: '#0D9488',
            borderWidth: 1.6,
            borderDash: [4, 3],
            pointRadius: 0,
            tension: 0.15
          },
          {
            label: 'BYM (1974)',
            type: 'line',
            data: oof.map((p) => ({ x: p.bymPred, y: p.midDepthM })),
            borderColor: '#64748B',
            borderWidth: 1.4,
            borderDash: [2, 3],
            pointRadius: 0,
            tension: 0.15
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        scales: {
          x: { title: { display: true, text: 'ROP (m/h)' }, min: 0 },
          y: { title: { display: true, text: 'Measured Depth (m)' }, reverse: true }
        },
        plugins: {
          legend: { position: 'bottom', labels: { boxWidth: 10, font: { size: 11 } } }
        }
      }
    });
  }

  function renderParityAndResidualCharts(oof, modelKey) {
    const getPred = (p) => modelKey === 'bym' ? p.bymPred
      : modelKey === 'ridge' ? p.ridgePred
      : modelKey === 'ann' ? p.annPred
      : p.hybridPred;

    const maxVal = Math.ceil(Math.max(...oof.map((p) => Math.max(p.actualRop, getPred(p))), 5));

    destroyChart('parity');
    state.charts.parity = new Chart($('chartParity'), {
      type: 'scatter',
      data: {
        datasets: [
          {
            label: '1:1 Parity',
            type: 'line',
            data: [{ x: 0, y: 0 }, { x: maxVal, y: maxVal }],
            borderColor: '#94A3B8',
            borderDash: [5, 5],
            borderWidth: 1.5,
            pointRadius: 0
          },
          {
            label: 'Out-of-Fold Intervals',
            data: oof.map((p) => ({ x: p.actualRop, y: getPred(p) })),
            backgroundColor: 'rgba(30, 64, 175, 0.72)',
            borderColor: '#1E40AF',
            pointRadius: 4
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        scales: {
          x: { title: { display: true, text: 'Actual ROP (m/h)' }, min: 0, max: maxVal },
          y: { title: { display: true, text: 'Predicted ROP (m/h)' }, min: 0, max: maxVal }
        },
        plugins: { legend: { position: 'bottom', labels: { boxWidth: 10, font: { size: 11 } } } }
      }
    });

    destroyChart('residuals');
    state.charts.residuals = new Chart($('chartResiduals'), {
      type: 'scatter',
      data: {
        datasets: [
          {
            label: 'Zero Error',
            type: 'line',
            data: [{ x: 0, y: 0 }, { x: maxVal, y: 0 }],
            borderColor: '#DC2626',
            borderDash: [4, 4],
            borderWidth: 1.3,
            pointRadius: 0
          },
          {
            label: 'Residual (Actual − Pred)',
            data: oof.map((p) => {
              const pred = getPred(p);
              return { x: pred, y: p.actualRop - pred };
            }),
            backgroundColor: 'rgba(13, 148, 136, 0.75)',
            pointRadius: 4
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        scales: {
          x: { title: { display: true, text: 'Predicted ROP (m/h)' }, min: 0 },
          y: { title: { display: true, text: 'Residual (m/h)' } }
        },
        plugins: { legend: { position: 'bottom', labels: { boxWidth: 10, font: { size: 11 } } } }
      }
    });
  }

  function renderPfiChart(items) {
    destroyChart('pfi');
    state.charts.pfi = new Chart($('chartPfi'), {
      type: 'bar',
      data: {
        labels: items.map((i) => i.label),
        datasets: [{
          label: 'Relative Importance (%)',
          data: items.map((i) => i.relativePct),
          backgroundColor: '#1E40AF',
          borderRadius: 4
        }]
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        scales: {
          x: { title: { display: true, text: 'Relative Permutation Importance (%)' }, min: 0 }
        },
        plugins: { legend: { display: false } }
      }
    });
  }

  // ---------- Tab 3: Live Predictor & Optimizer ----------
  function getCurrentSimPoint() {
    return {
      depthM: parseFloat($('slDepth').value),
      wobTon: parseFloat($('slWob').value),
      rpm: parseFloat($('slRpm').value),
      qLmin: parseFloat($('slQ').value),
      mwGcc: parseFloat($('slMw').value),
      ppPsi: parseFloat($('slPp').value),
      holeSizeIn: parseFloat($('slHole').value),
      bitCumHr: parseFloat($('slWear').value),
      blindDrilling: $('chkBlind').checked
    };
  }

  function updateSliderLabels() {
    const pt = getCurrentSimPoint();
    $('valDepth').textContent = `${pt.depthM.toFixed(0)} m`;
    $('valWob').textContent = `${pt.wobTon.toFixed(1)} t`;
    $('valRpm').textContent = `${pt.rpm.toFixed(0)} rpm`;
    $('valQ').textContent = `${pt.qLmin.toFixed(0)} L/m`;
    $('valMw').textContent = `${pt.mwGcc.toFixed(2)} g/cc`;
    $('valPp').textContent = `${pt.ppPsi.toFixed(0)} psi`;
    $('valHole').textContent = `${pt.holeSizeIn} in`;
    $('valWear').textContent = `${pt.bitCumHr.toFixed(0)} hr`;
    checkExtrapolation(pt);
  }

  function updateSliderBoundsDisplay() {
    const b = state.dataset && state.dataset.bounds;
    if (!b) return;
    $('bndDepth').textContent = `Training range: ${b.depthM.min.toFixed(0)} – ${b.depthM.max.toFixed(0)} m`;
    $('bndWob').textContent = `Training range: ${b.wobTon.min.toFixed(1)} – ${b.wobTon.max.toFixed(1)} t`;
    $('bndRpm').textContent = `Training range: ${b.rpm.min.toFixed(0)} – ${b.rpm.max.toFixed(0)} rpm`;
    $('bndQ').textContent = `Training range: ${b.qLmin.min.toFixed(0)} – ${b.qLmin.max.toFixed(0)} L/m`;
    $('bndMw').textContent = `Training range: ${b.mwGcc.min.toFixed(2)} – ${b.mwGcc.max.toFixed(2)} g/cc`;
    $('bndPp').textContent = `Training range: ${b.ppPsi.min.toFixed(0)} – ${b.ppPsi.max.toFixed(0)} psi`;
    $('bndHole').textContent = `Training range: ${b.holeSizeIn.min}" – ${b.holeSizeIn.max}"`;
    $('bndWear').textContent = `Training range: ${b.bitCumHr.min.toFixed(1)} – ${b.bitCumHr.max.toFixed(1)} hr`;
    checkExtrapolation(getCurrentSimPoint());
  }

  function checkExtrapolation(pt) {
    const b = state.dataset && state.dataset.bounds;
    if (!b) return;

    const checks = [
      { id: 'slDepth', name: 'Depth', val: pt.depthM, min: b.depthM.min, max: b.depthM.max, unit: 'm' },
      { id: 'slWob', name: 'WOB', val: pt.wobTon, min: b.wobTon.min, max: b.wobTon.max, unit: 't' },
      { id: 'slRpm', name: 'RPM', val: pt.rpm, min: b.rpm.min, max: b.rpm.max, unit: 'rpm' },
      { id: 'slQ', name: 'Flow Rate Q', val: pt.qLmin, min: b.qLmin.min, max: b.qLmin.max, unit: 'L/m' },
      { id: 'slMw', name: 'Mud Weight', val: pt.mwGcc, min: b.mwGcc.min, max: b.mwGcc.max, unit: 'g/cc' },
      { id: 'slPp', name: 'Pump Pressure', val: pt.ppPsi, min: b.ppPsi.min, max: b.ppPsi.max, unit: 'psi' },
      { id: 'slHole', name: 'Bit Size', val: pt.holeSizeIn, min: b.holeSizeIn.min, max: b.holeSizeIn.max, unit: 'in' },
      { id: 'slWear', name: 'Bit Wear', val: pt.bitCumHr, min: b.bitCumHr.min, max: b.bitCumHr.max, unit: 'hr' }
    ];

    const out = [];
    checks.forEach((c) => {
      const exceeded = c.val < c.min - 1e-6 || c.val > c.max + 1e-6;
      const item = $(c.id).closest('.slider-item');
      if (item) item.classList.toggle('out-of-bounds', exceeded);
      if (exceeded) out.push(`${c.name} (${c.val} ${c.unit}, trained ${c.min.toFixed(1)}–${c.max.toFixed(1)})`);
    });

    const banner = $('extrapolationBanner');
    if (out.length > 0) {
      $('extrapolationText').textContent = `Out-of-domain input(s): ${out.join('; ')}. Neural predictions outside training bounds should be interpreted with caution.`;
      banner.classList.remove('hidden');
    } else {
      banner.classList.add('hidden');
    }
  }

  function applyPredictionResult(msg) {
    if (typeof msg.elapsedMs === 'number') {
      $('predLatency').textContent = `${msg.elapsedMs.toFixed(1)} ms`;
    }
    $('predHybrid').textContent = msg.hybrid.toFixed(2);
    $('predAnn').textContent = msg.ann.toFixed(2);
    $('predBym').textContent = msg.bym.toFixed(2);
    $('predRidge').textContent = msg.ridge.toFixed(2);

    $('effWobPerIn').textContent = `${msg.wobPerIn.toFixed(2)} ton/in`;
    $('effPpQ').textContent = `${msg.ppQProxy.toFixed(2)} (×10⁵ psi·L/m)`;
    $('effHhp').textContent = `Hydraulic Power: ${msg.hhp.toFixed(0)} HHP`;

    const safe = msg.wobPerIn <= 1.35;
    const badge = $('badgeEnvelopeStatus');
    badge.textContent = safe ? 'Safe Envelope' : 'High Bit Wear Risk';
    badge.className = `badge ${safe ? 'badge-ok' : 'badge-warn'}`;

    if (msg.wobSweep && msg.rpmSweep) {
      state.lastSweeps = { wobSweep: msg.wobSweep, rpmSweep: msg.rpmSweep };
      renderSensitivityChart();
    }
    if (msg.heatmap) {
      state.lastHeatmap = msg.heatmap;
      $('effOptPoint').textContent = `${msg.heatmap.safeOptWob.toFixed(1)} t · ${msg.heatmap.safeOptRpm.toFixed(0)} rpm`;
      $('effOptRop').textContent = `Safe Max ROP: ${msg.heatmap.safeOptRop.toFixed(2)} m/h`;
      drawHeatmap(msg.heatmap, getCurrentSimPoint());
    } else if (state.lastHeatmap) {
      drawHeatmap(state.lastHeatmap, getCurrentSimPoint());
    }
  }

  function renderSensitivityChart() {
    const isWob = state.selectedSweep === 'wob';
    const pts = isWob ? state.lastSweeps.wobSweep : state.lastSweeps.rpmSweep;
    if (!pts || pts.length === 0) return;

    destroyChart('sensitivity');
    state.charts.sensitivity = new Chart($('chartSensitivity'), {
      type: 'line',
      data: {
        labels: pts.map((p) => p.x),
        datasets: [
          { label: 'Hybrid BYM-ANN', data: pts.map((p) => p.hybrid), borderColor: '#1E40AF', borderWidth: 2.4, pointRadius: 0, tension: 0.25 },
          { label: 'MLP-ANN', data: pts.map((p) => p.ann), borderColor: '#0D9488', borderWidth: 2, pointRadius: 0, tension: 0.25 },
          { label: 'Bourgoyne-Young', data: pts.map((p) => p.bym), borderColor: '#D97706', borderWidth: 1.8, borderDash: [4, 3], pointRadius: 0, tension: 0.25 },
          { label: 'Ridge', data: pts.map((p) => p.ridge), borderColor: '#64748B', borderWidth: 1.5, borderDash: [2, 3], pointRadius: 0, tension: 0.25 }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        scales: {
          x: { title: { display: true, text: isWob ? 'WOB (ton)' : 'Rotary Speed (RPM)' } },
          y: { title: { display: true, text: 'Predicted ROP (m/h)' }, min: 0 }
        },
        plugins: { legend: { position: 'bottom', labels: { boxWidth: 10, font: { size: 11 } } } }
      }
    });
  }

  function drawHeatmap(hm, currentPt, targetCanvas = $('canvasHeatmap'), scale = 1) {
    const ctx = targetCanvas.getContext('2d');
    const w = targetCanvas.width;
    const h = targetCanvas.height;
    ctx.save();
    ctx.scale(scale, scale);
    const W = w / scale;
    const H = h / scale;

    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, W, H);

    const padL = 52, padR = 54, padT = 18, padB = 38;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const rows = hm.rpmAxis.length;
    const cols = hm.wobAxis.length;
    const cellW = plotW / cols;
    const cellH = plotH / rows;

    let minV = Infinity, maxV = -Infinity;
    hm.ropMatrix.forEach((row) => row.forEach((v) => { if (v < minV) minV = v; if (v > maxV) maxV = v; }));
    const span = Math.max(maxV - minV, 1e-6);

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const val = hm.ropMatrix[r][c];
        const t = (val - minV) / span;
        const y = padT + (rows - 1 - r) * cellH;
        const x = padL + c * cellW;
        ctx.fillStyle = heatColor(t);
        ctx.fillRect(x, y, cellW + 0.5, cellH + 0.5);

        if (!hm.safeMask[r][c]) {
          ctx.fillStyle = 'rgba(15, 23, 42, 0.22)';
          ctx.fillRect(x, y, cellW, cellH);
        }
      }
    }

    // Safe envelope cell outlines
    ctx.strokeStyle = 'rgba(255,255,255,0.65)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 2]);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        if (!hm.safeMask[r][c]) continue;
        const x = padL + c * cellW;
        const y = padT + (rows - 1 - r) * cellH;
        if (r === rows - 1 || !hm.safeMask[r + 1][c]) { ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + cellW, y); ctx.stroke(); }
        if (r === 0 || !hm.safeMask[r - 1][c]) { ctx.beginPath(); ctx.moveTo(x, y + cellH); ctx.lineTo(x + cellW, y + cellH); ctx.stroke(); }
        if (c === cols - 1 || !hm.safeMask[r][c + 1]) { ctx.beginPath(); ctx.moveTo(x + cellW, y); ctx.lineTo(x + cellW, y + cellH); ctx.stroke(); }
        if (c === 0 || !hm.safeMask[r][c - 1]) { ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x, y + cellH); ctx.stroke(); }
      }
    }
    ctx.setLineDash([]);

    // Axes & Labels
    ctx.fillStyle = '#334155';
    ctx.font = '11px Segoe UI, sans-serif';
    ctx.textAlign = 'center';
    for (let c = 0; c < cols; c += 2) {
      ctx.fillText(hm.wobAxis[c].toFixed(1), padL + (c + 0.5) * cellW, H - 20);
    }
    ctx.fillText('WOB (ton)', padL + plotW / 2, H - 5);

    ctx.textAlign = 'right';
    for (let r = 0; r < rows; r += 2) {
      const y = padT + (rows - 1 - r + 0.5) * cellH + 4;
      ctx.fillText(hm.rpmAxis[r].toFixed(0), padL - 6, y);
    }
    ctx.save();
    ctx.translate(14, padT + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.fillText('RPM', 0, 0);
    ctx.restore();

    // Colorbar
    const cbX = padL + plotW + 12;
    const cbW = 12;
    for (let i = 0; i < plotH; i++) {
      ctx.fillStyle = heatColor(1 - i / plotH);
      ctx.fillRect(cbX, padT + i, cbW, 1.5);
    }
    ctx.strokeStyle = '#CBD5E1';
    ctx.strokeRect(cbX, padT, cbW, plotH);
    ctx.fillStyle = '#334155';
    ctx.textAlign = 'left';
    ctx.fillText(maxV.toFixed(1), cbX + cbW + 4, padT + 9);
    ctx.fillText(minV.toFixed(1), cbX + cbW + 4, padT + plotH);

    // Helper to map WOB/RPM to canvas coords
    const mapX = (wob) => padL + ((wob - hm.wobAxis[0]) / Math.max(hm.wobAxis[cols - 1] - hm.wobAxis[0], 1e-6)) * plotW;
    const mapY = (rpm) => padT + (1 - (rpm - hm.rpmAxis[0]) / Math.max(hm.rpmAxis[rows - 1] - hm.rpmAxis[0], 1e-6)) * plotH;

    // Safe Optimum marker (green ring)
    const ox = mapX(hm.safeOptWob), oy = mapY(hm.safeOptRpm);
    ctx.beginPath();
    ctx.arc(ox, oy, 6, 0, Math.PI * 2);
    ctx.fillStyle = '#10B981';
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#FFFFFF';
    ctx.stroke();

    // Current Operating Point crosshair
    const cx = Math.min(Math.max(mapX(currentPt.wobTon), padL), padL + plotW);
    const cy = Math.min(Math.max(mapY(currentPt.rpm), padT), padT + plotH);
    ctx.beginPath();
    ctx.arc(cx, cy, 5, 0, Math.PI * 2);
    ctx.fillStyle = '#0F172A';
    ctx.fill();
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 1.8;
    ctx.stroke();

    ctx.restore();
  }

  function heatColor(t) {
    const c = Math.max(0, Math.min(1, t));
    // Clean engineering sequential blue -> teal -> amber
    if (c < 0.5) {
      const k = c * 2;
      const r = Math.round(239 + (13 - 239) * k);
      const g = Math.round(246 + (148 - 246) * k);
      const b = Math.round(255 + (136 - 255) * k);
      return `rgb(${r},${g},${b})`;
    }
    const k = (c - 0.5) * 2;
    const r = Math.round(13 + (30 - 13) * k);
    const g = Math.round(148 + (64 - 148) * k);
    const b = Math.round(136 + (175 - 136) * k);
    return `rgb(${r},${g},${b})`;
  }

  // ---------- Tab 4: Live KaTeX Equations ----------
  function renderEquationsTab() {
    const tr = state.training;
    if (!tr || typeof katex === 'undefined') return;

    const renderTex = (elId, tex) => {
      katex.render(tex, $(elId), { displayMode: true, throwOnError: false });
    };

    const a = tr.bymCoefficients || [0, 0, 0, 0, 0, 0, 0];
    $('elkatatnyMeta').textContent = `Auto-populated from live C# MLP-ANN (member 1 of ${tr.ensembleSize}-model ensemble, ${state.config.nHidden} hidden neurons, α=${state.config.alpha.toFixed(1)}).`;

    renderTex('eqElkatatny', tr.elkatatnyLatex);
    renderTex('eqZscore', String.raw`z_j = \frac{x_j - \mu_j^{\text{train}}}{\sigma_j^{\text{train}}}, \quad j \in \{D, D_b, W, N, P_p, Q, \rho_m, h, I_{\text{blind}}\}`);
    renderTex('eqBym', String.raw`\ln(\mathrm{ROP}) = a_1 + a_2\frac{10000 - D_{\text{ft}}}{10000} - a_3(\rho_m - 1) + a_4\ln\!\left(\frac{W}{D_b}\right) + a_5\ln\!\left(\frac{N}{60}\right) - a_6\frac{h}{50} + a_7\ln\!\left(\frac{P_p Q}{10^5}\right)`);
    renderTex('eqRidge', String.raw`\hat{y}_{\text{Ridge}} = w_0 + \mathbf{w}^\top \mathbf{z}, \qquad \mathbf{w}^* = \arg\min_{\mathbf{w}} \left(\|\mathbf{y} - \mathbf{Z}\mathbf{w}\|_2^2 + \alpha\|\mathbf{w}\|_2^2\right)`);
    renderTex('eqAnn', String.raw`\hat{y}_{\text{ANN}} = b^{(2)} + \sum_{k=1}^{H} w_k^{(2)}\tanh\!\left(b_k^{(1)} + \sum_{j=1}^{9} W_{j,k}^{(1)} z_j\right), \quad \mathcal{L} = \frac{1}{N}\sum_{i=1}^{N}(y_i - \hat{y}_i)^2 + \frac{\alpha}{N}\left(\|\mathbf{W}^{(1)}\|_F^2 + \|\mathbf{w}^{(2)}\|_2^2\right)`);
    renderTex('eqHybrid', String.raw`\mathbf{z}_{\text{hyb}} = \left[\mathbf{z}^\top,\; z(\widehat{\mathrm{ROP}}_{\text{BYM}})\right]^\top \;\Longrightarrow\; \widehat{\mathrm{ROP}}_{\text{Hybrid}} = f_{\text{ANN}}\!\left(\mathbf{z}_{\text{hyb}};\,\Theta\right)`);
    renderTex('eqMetrics', String.raw`R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}, \quad \mathrm{RMSE} = \sqrt{\frac{1}{N}\sum(y_i - \hat{y}_i)^2}, \quad \mathrm{AAPE} = \frac{100\%}{N}\sum\left|\frac{y_i - \hat{y}_i}{y_i}\right|`);

    $('bymCoefsList').innerHTML = a.map((v, idx) => `<span><strong>a<sub>${idx + 1}</sub></strong> = ${v.toFixed(4)}</span>`).join('');
  }

  function buildFullLatexDocument() {
    const tr = state.training;
    const a = (tr && tr.bymCoefficients) || [0, 0, 0, 0, 0, 0, 0];
    return [
      '% Kirkuk ROP Studio — Governing Equations & Live Trained MLP-ANN (Well K-429)',
      '\\begin{equation}',
      'z_j = \\frac{x_j - \\mu_j^{\\text{train}}}{\\sigma_j^{\\text{train}}}',
      '\\end{equation}',
      '',
      '% Constrained Bourgoyne & Young (1974) fitted coefficients: ' + a.map((v, i) => `a_${i + 1}=${v.toFixed(4)}`).join(', '),
      '\\begin{equation}',
      '\\ln(\\mathrm{ROP}) = a_1 + a_2\\frac{10000 - D_{\\text{ft}}}{10000} - a_3(\\rho_m - 1) + a_4\\ln\\!\\left(\\frac{W}{D_b}\\right) + a_5\\ln\\!\\left(\\frac{N}{60}\\right) - a_6\\frac{h}{50} + a_7\\ln\\!\\left(\\frac{P_p Q}{10^5}\\right)',
      '\\end{equation}',
      '',
      '% Closed-Form Trained MLP-ANN Equation (Elkatatny-Style)',
      '\\begin{equation}',
      tr ? tr.elkatatnyLatex : '',
      '\\end{equation}'
    ].join('\n');
  }

  // ---------- Tab 5: Research Figures Gallery ----------
  function renderFiguresTab() {
    $('figuresGrid').innerHTML = state.figures.map((f, idx) => `
      <article class="figure-card" data-fig-idx="${idx}" tabindex="0" role="button" aria-label="Inspect ${escapeHtml(f.title)}">
        <div class="figure-thumb">
          <img src="${f.url}" alt="${escapeHtml(f.title)}" loading="lazy" />
        </div>
        <div class="figure-meta">
          <h3>${escapeHtml(f.title)}</h3>
          <p>${escapeHtml(f.caption)}</p>
        </div>
      </article>
    `).join('');

    $('figuresGrid').querySelectorAll('.figure-card').forEach((card) => {
      const open = () => openLightbox(state.figures[Number(card.dataset.figIdx)]);
      card.addEventListener('click', open);
      card.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(); } });
    });
  }

  function openLightbox(fig) {
    if (!fig) return;
    $('lbTitle').textContent = fig.title;
    $('lbCaption').textContent = fig.caption;
    const img = $('lbImg');
    img.src = fig.url;
    img.alt = fig.title;
    setLightboxZoom('fit');
    $('lightbox').classList.remove('hidden');
  }

  function setLightboxZoom(mode) {
    const img = $('lbImg');
    if (mode === 'fit') {
      img.classList.remove('zoomed');
      img.style.width = '';
    } else {
      img.classList.add('zoomed');
      img.style.width = `${Number(mode)}%`;
    }
  }

  // ---------- Tab 6: Bilingual Glossary ----------
  function renderGlossaryTab() {
    const cats = ['All', ...new Set(state.glossary.map((g) => g.category))];
    $('glossaryCategories').innerHTML = cats.map((c) => `
      <button class="chip ${c === state.glossaryCategory ? 'active' : ''}" data-cat="${escapeHtml(c)}">${escapeHtml(c)}</button>
    `).join('');

    $('glossaryCategories').querySelectorAll('.chip').forEach((ch) => {
      ch.addEventListener('click', () => {
        state.glossaryCategory = ch.dataset.cat;
        renderGlossaryTab();
      });
    });

    const q = ($('glossarySearch').value || '').trim().toLowerCase();
    const filtered = state.glossary.filter((g) => {
      const catOk = state.glossaryCategory === 'All' || g.category === state.glossaryCategory;
      const qOk = !q || g.term.toLowerCase().includes(q) || g.englishDefinition.toLowerCase().includes(q) || g.arabicDefinition.includes(q);
      return catOk && qOk;
    });

    $('glossaryGrid').innerHTML = filtered.map((g) => `
      <article class="glossary-card">
        <div class="glossary-head">
          <strong>${escapeHtml(g.term)}</strong>
          <span class="badge">${escapeHtml(g.category)}</span>
        </div>
        <p class="glossary-en" dir="ltr">${escapeHtml(g.englishDefinition)}</p>
        <p class="glossary-ar" dir="rtl" lang="ar">${escapeHtml(g.arabicDefinition)}</p>
      </article>
    `).join('');
  }

  // ---------- High-DPI 2x PNG Export ----------
  function exportChartPng(chartKey, fileName) {
    const ch = state.charts[chartKey];
    if (!ch) return;
    const src = ch.canvas;
    const out = document.createElement('canvas');
    out.width = src.width * 2;
    out.height = src.height * 2;
    const ctx = out.getContext('2d');
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, out.width, out.height);
    ctx.scale(2, 2);
    ctx.drawImage(src, 0, 0);
    bridge.send({ type: 'exportPng', dataUrl: out.toDataURL('image/png'), fileName });
  }

  function exportHeatmapPng() {
    if (!state.lastHeatmap) return;
    const out = document.createElement('canvas');
    out.width = 920;
    out.height = 580;
    drawHeatmap(state.lastHeatmap, getCurrentSimPoint(), out, 2);
    bridge.send({ type: 'exportPng', dataUrl: out.toDataURL('image/png'), fileName: 'k429_wob_rpm_heatmap.png' });
  }

  function destroyChart(key) {
    if (state.charts[key]) {
      state.charts[key].destroy();
      state.charts[key] = null;
    }
  }

  function escapeHtml(str) {
    return String(str ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  // ---------- Event Wiring ----------
  function wireControls() {
    // Tab 1
    $('btnAppendWell').addEventListener('click', () => bridge.send({ type: 'importWell', mode: 'append' }));
    $('btnReplaceWell').addEventListener('click', () => bridge.send({ type: 'importWell', mode: 'replace' }));
    $('btnResetK429').addEventListener('click', () => bridge.send({ type: 'resetK429' }));
    $('dataFilterInput').addEventListener('input', (e) => renderIntervalsTable(e.target.value));

    // Tab 2
    document.querySelectorAll('[data-cv]').forEach((btn) => {
      btn.addEventListener('click', () => {
        if (btn.disabled) return;
        state.config.cvMode = btn.dataset.cv;
        document.querySelectorAll('[data-cv]').forEach((b) => b.classList.toggle('active', b === btn));
        triggerTrain();
      });
    });

    $('inpHidden').addEventListener('input', (e) => { state.config.nHidden = Number(e.target.value); $('lblHidden').textContent = e.target.value; });
    $('inpAlpha').addEventListener('input', (e) => { state.config.alpha = Number(e.target.value); $('lblAlpha').textContent = Number(e.target.value).toFixed(1); });
    $('inpEpochs').addEventListener('input', (e) => { state.config.epochs = Number(e.target.value); $('lblEpochs').textContent = e.target.value; });
    $('btnTrainModels').addEventListener('click', triggerTrain);

    $('selParityModel').addEventListener('change', (e) => {
      state.selectedParityModel = e.target.value;
      if (state.training) renderParityAndResidualCharts(state.training.oofPoints, state.selectedParityModel);
    });

    $('btnExportMetricsCsv').addEventListener('click', () => bridge.send({ type: 'exportCsv', kind: 'metrics' }));
    $('btnExportPredsCsv').addEventListener('click', () => bridge.send({ type: 'exportCsv', kind: 'predictions' }));
    $('btnExportWeightsCsv').addEventListener('click', () => bridge.send({ type: 'exportCsv', kind: 'weights' }));

    document.querySelectorAll('[data-export-chart]').forEach((btn) => {
      btn.addEventListener('click', () => exportChartPng(btn.dataset.exportChart, btn.dataset.exportName));
    });

    // Tab 3
    let predTimer = null;
    const onSliderChange = (includeHeatmap) => {
      updateSliderLabels();
      clearTimeout(predTimer);
      predTimer = setTimeout(() => {
        bridge.send({ type: 'predictLive', ...getCurrentSimPoint(), includeHeatmap });
      }, 25);
    };

    ['slDepth', 'slWob', 'slRpm', 'slQ', 'slMw', 'slPp', 'slWear'].forEach((id) => {
      $(id).addEventListener('input', () => onSliderChange(false));
      $(id).addEventListener('change', () => onSliderChange(true));
    });
    $('slHole').addEventListener('change', () => onSliderChange(true));
    $('chkBlind').addEventListener('change', () => onSliderChange(true));

    const presets = {
      '17.5': { depth: 220, hole: '17.5', wob: 6.5, rpm: 80, pp: 900, q: 1900, mw: 1.07, wear: 10 },
      '12.25': { depth: 710, hole: '12.25', wob: 8.5, rpm: 95, pp: 1300, q: 1450, mw: 1.12, wear: 22 },
      '8.5': { depth: 1220, hole: '8.5', wob: 9.0, rpm: 100, pp: 1450, q: 1100, mw: 1.18, wear: 32 }
    };
    document.querySelectorAll('.preset-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const p = presets[btn.dataset.preset];
        if (!p) return;
        $('slDepth').value = p.depth;
        $('slHole').value = p.hole;
        $('slWob').value = p.wob;
        $('slRpm').value = p.rpm;
        $('slPp').value = p.pp;
        $('slQ').value = p.q;
        $('slMw').value = p.mw;
        $('slWear').value = p.wear;
        $('chkBlind').checked = false;
        onSliderChange(true);
      });
    });

    $('btnOptimize').addEventListener('click', () => {
      bridge.send({ type: 'optimizeWobRpm', ...getCurrentSimPoint() });
    });

    document.querySelectorAll('[data-sweep]').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.selectedSweep = btn.dataset.sweep;
        document.querySelectorAll('[data-sweep]').forEach((b) => b.classList.toggle('active', b === btn));
        renderSensitivityChart();
      });
    });

    $('btnExportHeatmap').addEventListener('click', exportHeatmapPng);

    // Tab 4
    $('btnCopyElkatatny').addEventListener('click', () => {
      if (!state.training) return;
      bridge.send({ type: 'copyText', text: state.training.elkatatnyLatex, label: 'Elkatatny ANN LaTeX' });
    });
    $('btnCopyAllLatex').addEventListener('click', () => {
      bridge.send({ type: 'copyText', text: buildFullLatexDocument(), label: 'All Governing Equations (.tex)' });
    });

    // Tab 5 Lightbox
    $('lbClose').addEventListener('click', () => $('lightbox').classList.add('hidden'));
    document.querySelectorAll('[data-zoom]').forEach((btn) => {
      btn.addEventListener('click', () => setLightboxZoom(btn.dataset.zoom));
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') $('lightbox').classList.add('hidden');
    });

    // Tab 6
    $('glossarySearch').addEventListener('input', renderGlossaryTab);
  }

  function triggerTrain() {
    bridge.send({
      type: 'trainModels',
      nHidden: state.config.nHidden,
      alpha: state.config.alpha,
      epochs: state.config.epochs,
      cvMode: state.config.cvMode
    });
  }

  // ---------- Inbound Messages from C# ----------
  function initBridgeListener() {
    if (!(window.chrome && window.chrome.webview)) return;
    window.chrome.webview.addEventListener('message', (event) => {
      const msg = typeof event.data === 'string' ? JSON.parse(event.data) : event.data;
      if (!msg || !msg.type) return;

      switch (msg.type) {
        case 'trainingState':
          $('btnTrainModels').disabled = msg.isTraining;
          $('trainStatusText').textContent = msg.isTraining ? 'Training 4 C# models...' : 'Ready';
          break;

        case 'stateSync':
          state.dataset = msg.dataset;
          state.config = msg.config;
          state.training = msg.training;
          state.glossary = msg.glossary || [];
          state.figures = msg.figures || [];

          $('inpHidden').value = state.config.nHidden;
          $('lblHidden').textContent = state.config.nHidden;
          $('inpAlpha').value = state.config.alpha;
          $('lblAlpha').textContent = Number(state.config.alpha).toFixed(1);
          $('inpEpochs').value = state.config.epochs;
          $('lblEpochs').textContent = state.config.epochs;

          renderDataTab();
          renderTrainingTab();
          renderEquationsTab();
          renderFiguresTab();
          renderGlossaryTab();
          updateSliderLabels();
          if (msg.initialPrediction) applyPredictionResult(msg.initialPrediction);
          break;

        case 'predictionResult':
          applyPredictionResult(msg);
          break;

        case 'optimizationResult':
          $('slWob').value = msg.safeOptWob;
          $('slRpm').value = msg.safeOptRpm;
          updateSliderLabels();
          applyPredictionResult(msg);
          showToast('success', `Safe optimum applied: WOB ${msg.safeOptWob.toFixed(1)} t, RPM ${msg.safeOptRpm.toFixed(0)} (${msg.gainPct >= 0 ? '+' : ''}${msg.gainPct.toFixed(1)}% ROP).`);
          break;

        case 'toast':
          showToast(msg.level, msg.message);
          break;
      }
    });
  }

  // ---------- Boot ----------
  document.addEventListener('DOMContentLoaded', () => {
    initTabs();
    wireControls();
    initBridgeListener();
    bridge.send({ type: 'ready' });
  });
})();
