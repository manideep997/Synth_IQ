/* SynthIQ 2.0 — Real Cross-Validated ML Reaction Studio */
(function () {
  'use strict';

  const DATA = window.SYNTH_MODEL_DATA;
  if (!DATA) {
    console.error('SYNTH_MODEL_DATA not loaded');
    return;
  }

  const ORG = DATA.organic;
  const INORG = DATA.inorganic;

  // Helpers
  const $ = (id) => document.getElementById(id);
  const esc = (s) =>
    String(s ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');

  const toSub = (s) =>
    String(s)
      .replace(/2/g, '₂')
      .replace(/3/g, '₃')
      .replace(/4/g, '₄');

  function showToast(msg) {
    const t = $('toast');
    if (!t) return;
    t.textContent = '✓  ' + msg;
    t.classList.add('show');
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => t.classList.remove('show'), 3200);
  }

  function downloadCSV(filename, headers, rows) {
    const csv = [
      headers.map((h) => `"${String(h).replace(/"/g, '""')}"`).join(','),
      ...rows.map((r) => r.map((v) => `"${String(v ?? '').replace(/"/g, '""')}"`).join(',')),
    ].join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function yieldTier(y) {
    if (y < 25) return { label: 'Low Yield (<25%)', cls: 'pill-rose', color: '#fb7185' };
    if (y < 60) return { label: 'Moderate (25–60%)', cls: 'pill-amber', color: '#fbbf24' };
    return { label: 'Optimal / High (≥60%)', cls: 'pill-emerald', color: '#34d399' };
  }

  function heatmapColor(val, mode) {
    if (mode === 'err') {
      const a = Math.min(25, Math.abs(val)) / 25;
      return `rgba(251, 113, 133, ${(0.12 + a * 0.62).toFixed(2)})`;
    }
    const t = Math.max(0, Math.min(1, val / 92));
    if (t < 0.25) return `rgba(15, 29, 52, ${(0.65 + t).toFixed(2)})`;
    if (t < 0.55) {
      const k = (t - 0.25) / 0.3;
      return `rgba(${Math.round(14 + k * 0)}, ${Math.round(64 + k * 84)}, ${Math.round(108 + k * 36)}, 0.85)`;
    }
    const k = (t - 0.55) / 0.45;
    return `rgba(${Math.round(16 + k * 18)}, ${Math.round(150 + k * 62)}, ${Math.round(140 + k * 86)}, 0.9)`;
  }

  function textColorForYield(val, mode) {
    if (mode === 'err') return Math.abs(val) > 12 ? '#fff' : '#e2e8f0';
    return val > 58 ? '#02161c' : '#e6eef8';
  }

  // Row index layout from train_models.py:
  // [0:r1_i, 1:r2_i, 2:lig_i, 3:reg_i, 4:sol_i, 5:oof_pred, 6:unc_std, 7:actual, 8:temp, 9:ph, 10:press]
  const ROWS = ORG.rows;
  const VALID_R2_BY_R1 = {};
  ROWS.forEach((r) => {
    if (!VALID_R2_BY_R1[r[0]]) VALID_R2_BY_R1[r[0]] = new Set();
    VALID_R2_BY_R1[r[0]].add(r[1]);
  });

  // State
  let hmMode = 'pred';
  let expPage = 1;
  const EXP_PER_PAGE = 25;
  let currentFilteredExp = [];

  // ── Navigation ──
  function switchTab(tab) {
    document.querySelectorAll('.nav-tab').forEach((b) => {
      b.classList.toggle('active', b.dataset.tab === tab);
    });
    document.querySelectorAll('.view').forEach((v) => {
      v.classList.toggle('active', v.id === 'view-' + tab);
    });
    if (tab === 'models') renderModelLab();
    if (tab === 'explorer') renderExplorer();
    if (tab === 'inorganic') renderInorganic();
  }

  document.querySelectorAll('[data-tab]').forEach((el) => {
    el.addEventListener('click', () => {
      const tab = el.dataset.tab;
      switchTab(tab);
      const target = document.getElementById('view-' + tab);
      if (target) {
        const y = target.getBoundingClientRect().top + window.scrollY - 84;
        if (window.scrollY > y || el.classList.contains('photo-card') || el.tagName === 'BUTTON') {
          window.scrollTo({ top: Math.max(0, y), behavior: 'smooth' });
        }
      }
    });
  });

  // ── Hydrate Hero Telemetry from Real CV Metrics ──
  $('hero-r2').textContent = `R² ${ORG.stats.r2.toFixed(4)}`;
  $('hero-mae').textContent = `MAE ${ORG.stats.mae.toFixed(2)}%`;
  $('hero-inorg-acc').textContent = `${(INORG.stats.accuracy * 100).toFixed(1)}%`;
  $('hero-inorg-f1').textContent = `F1 ${INORG.stats.macroF1.toFixed(3)}`;
  $('hero-total-rxn').textContent = (ORG.stats.nRows + INORG.stats.nRows).toLocaleString();
  $('hero-top5').textContent = `${ORG.stats.top5HitPct.toFixed(0)}%`;
  $('inorg-banner-acc').textContent = `CV Acc: ${(INORG.stats.accuracy * 100).toFixed(1)}%`;
  $('inorg-audit-acc').textContent = `${(INORG.stats.accuracy * 100).toFixed(1)}%`;
  $('inorg-audit-r2').textContent = `R² ≈ ${INORG.stats.yieldR2Audit.toFixed(2)}`;
  $('scatter-r2').textContent = `R² ${ORG.stats.r2.toFixed(4)}`;

  // ── Organic Studio Setup ──
  const selR1 = $('org-r1');
  const selR2 = $('org-r2');
  const selLig = $('org-lig');
  const selReg = $('org-reg');
  const selSol = $('org-sol');
  const hmBaseFilter = $('hm-base-filter');

  ORG.r1.forEach((name, i) => selR1.add(new Option(name, String(i))));
  ORG.ligands.forEach((name, i) => selLig.add(new Option(name, String(i))));
  ORG.reagents.forEach((name, i) => {
    selReg.add(new Option(name, String(i)));
    hmBaseFilter.add(new Option(name, String(i)));
  });
  hmBaseFilter.add(new Option('Best across all bases', 'best'), 0);
  hmBaseFilter.value = 'best';

  function populateValidR2(r1Idx, preferIdx) {
    const valid = Array.from(VALID_R2_BY_R1[r1Idx] || []).sort((a, b) => a - b);
    selR2.innerHTML = '';
    valid.forEach((r2i) => selR2.add(new Option(ORG.r2[r2i], String(r2i))));
    selR2.value = String(valid.includes(preferIdx) ? preferIdx : valid[0]);
  }

  function populateValidSolvents(r1Idx, r2Idx, preferSol) {
    const sols = Array.from(
      new Set(ROWS.filter((r) => r[0] === r1Idx && r[1] === r2Idx).map((r) => r[4]))
    ).sort((a, b) => a - b);
    selSol.innerHTML = '';
    sols.forEach((si) => selSol.add(new Option(ORG.solvents[si], String(si))));
    selSol.value = String(sols.includes(preferSol) ? preferSol : sols[0]);
  }

  function getPairRows(r1Idx, r2Idx) {
    return ROWS.filter((r) => r[0] === r1Idx && r[1] === r2Idx);
  }

  function findRow(r1Idx, r2Idx, ligIdx, regIdx, solIdx) {
    return ROWS.find(
      (r) => r[0] === r1Idx && r[1] === r2Idx && r[2] === ligIdx && r[3] === regIdx && r[4] === solIdx
    );
  }

  function autoOptimize(toastIt = false) {
    const r1i = Number(selR1.value);
    const r2i = Number(selR2.value);
    const pairRows = getPairRows(r1i, r2i).sort((a, b) => b[5] - a[5]);
    if (!pairRows.length) return;
    const best = pairRows[0];
    selLig.value = String(best[2]);
    selReg.value = String(best[3]);
    populateValidSolvents(r1i, r2i, best[4]);
    renderStudio();
    if (toastIt) {
      showToast(
        `Optimal recipe locked: ${ORG.ligands[best[2]]} + ${ORG.reagents[best[3]]} in ${ORG.solvents[best[4]]} (${best[5].toFixed(1)}% ML pred)`
      );
    }
  }

  function renderStudio() {
    const r1i = Number(selR1.value);
    const r2i = Number(selR2.value);
    const ligi = Number(selLig.value);
    const regi = Number(selReg.value);
    const soli = Number(selSol.value);

    const r1Name = ORG.r1[r1i];
    const r2Name = ORG.r2[r2i];
    const r1m = ORG.r1Meta[r1Name] || {};
    const r2m = ORG.r2Meta[r2Name] || {};
    $('org-r1-meta').textContent = `${r1m.formula || ''} · ${r1m.role || ''} · LG: ${r1m.leaving_group || ''}`;
    $('org-r2-meta').textContent = `${r2m.short || ''} · ${r2m.role || ''}`;

    const pairRows = getPairRows(r1i, r2i);
    const plateBest = Math.max(...pairRows.map((r) => r[7]));
    const row = findRow(r1i, r2i, ligi, regi, soli) || pairRows[0];
    if (!row) return;

    const ligName = ORG.ligands[row[2]];
    const regName = ORG.reagents[row[3]];
    const solName = ORG.solvents[row[4]];
    const pred = row[5];
    const unc = row[6];
    const actual = row[7];
    const err = Math.abs(pred - actual);
    const tier = yieldTier(pred);
    const product = ORG.pairProducts[`${r1i}|${r2i}`] || 'Biaryl Coupling Product';

    $('org-tier-pill').className = `pill ${tier.cls}`;
    $('org-tier-pill').textContent = tier.label;

    $('org-eq').innerHTML = `
      <span class="eq-chip eq-r1">${esc(r1m.short || r1Name)}</span>
      <span style="color:var(--text-muted)">+</span>
      <span class="eq-chip eq-r2">${esc(r2m.short || r2Name)}</span>
      <span class="eq-arrow">Pd(OAc)₂ · ${esc(ligName)}<br/>───────────⟶<br/>${esc(regName)} / ${esc(solName)}</span>
      <span class="eq-chip eq-prod">${esc(product)}</span>
    `;

    $('org-pred-yield').textContent = `${pred.toFixed(1)}%`;
    $('org-pred-yield').style.color = tier.color;
    $('org-unc').textContent = `±${unc.toFixed(1)}%`;
    $('org-actual-badge').textContent = `Measured: ${actual.toFixed(1)}%`;
    $('org-err-note').textContent = `Abs Error: ${err.toFixed(2)}%`;
    $('org-plate-best').textContent = `Plate Best Actual: ${plateBest.toFixed(1)}%`;
    $('org-yield-fill').style.width = `${Math.min(100, pred)}%`;
    $('org-yield-fill').style.background =
      pred >= 60 ? 'linear-gradient(90deg,#22d3ee,#34d399)' : pred >= 25 ? 'linear-gradient(90deg,#f59e0b,#22d3ee)' : '#fb7185';

    const lm = ORG.ligandMeta[ligName] || {};
    const rm = ORG.reagentMeta[regName] || {};
    const sm = ORG.solventMeta[solName] || {};
    const tempCat = row[8] < 85 ? 'Low' : row[8] <= 100 ? 'Medium' : 'High';
    const phCat = row[9] < 6.5 ? 'Acidic' : row[9] <= 7.5 ? 'Neutral' : 'Basic';

    $('org-param-grid').innerHTML = `
      <div class="param-tile"><div class="k">Ligand · ${esc(lm.family || '')}</div><div class="v mono" style="color:#67e8f9">${esc(ligName)}</div><div class="s">${esc(lm.note || '')}</div></div>
      <div class="param-tile"><div class="k">Base · ${esc(rm.base_class || '')}</div><div class="v mono" style="color:#c4b5fd">${esc(regName)}</div><div class="s">${esc(rm.note || '')}</div></div>
      <div class="param-tile"><div class="k">Solvent · bp ${sm.bp_c || '—'}°C</div><div class="v mono" style="color:#6ee7b7">${esc(solName)}</div><div class="s">${esc(sm.note || '')}</div></div>
      <div class="param-tile"><div class="k">Temperature</div><div class="v mono">${row[8].toFixed(1)} °C</div><div class="s">${tempCat} heating regime</div></div>
      <div class="param-tile"><div class="k">Pressure</div><div class="v mono">${row[10].toFixed(3)} atm</div><div class="s">Near-ambient sealed vial</div></div>
      <div class="param-tile"><div class="k">Estimated pH</div><div class="v mono">${row[9].toFixed(2)}</div><div class="s">${phCat} reaction medium</div></div>
    `;

    renderTop10(pairRows, row);
    renderHeatmap(pairRows, row);
  }

  function renderTop10(pairRows, currentRow) {
    const top = [...pairRows].sort((a, b) => b[5] - a[5]).slice(0, 10);
    const tbody = $('top10-body');
    tbody.innerHTML = '';
    top.forEach((r, idx) => {
      const tr = document.createElement('tr');
      const isCur = r[2] === currentRow[2] && r[3] === currentRow[3] && r[4] === currentRow[4];
      tr.className = 'clickable' + (isCur ? ' highlight' : '');
      tr.innerHTML = `
        <td class="mono" style="color:var(--text-muted)">#${idx + 1}</td>
        <td class="mono" style="color:#67e8f9;font-weight:600">${esc(ORG.ligands[r[2]])}</td>
        <td class="mono">${esc(ORG.reagents[r[3]])}</td>
        <td class="mono">${esc(ORG.solvents[r[4]])}</td>
        <td class="mono" style="color:#34d399;font-weight:700">${r[5].toFixed(1)}%</td>
        <td class="mono">${r[7].toFixed(1)}%</td>
      `;
      tr.addEventListener('click', () => {
        selLig.value = String(r[2]);
        selReg.value = String(r[3]);
        selSol.value = String(r[4]);
        renderStudio();
      });
      tbody.appendChild(tr);
    });
  }

  function renderHeatmap(pairRows, currentRow) {
    const filter = hmBaseFilter.value;
    const solIdxs = Array.from(new Set(pairRows.map((r) => r[4]))).sort((a, b) => a - b);
    const table = $('hm-table');
    let html = '<thead><tr><th class="row-h">Ligand \\ Solvent</th>';
    solIdxs.forEach((si) => {
      html += `<th>${esc(ORG.solvents[si].replace('/H2O_V2 9:1', '/H₂O'))}</th>`;
    });
    html += '</tr></thead><tbody>';

    ORG.ligands.forEach((ligName, li) => {
      html += `<tr><th class="row-h">${esc(ligName)}</th>`;
      solIdxs.forEach((si) => {
        const candidates = pairRows.filter((r) => r[2] === li && r[4] === si);
        let cellRow = null;
        if (filter === 'best') {
          candidates.sort((a, b) => b[5] - a[5]);
          cellRow = candidates[0];
        } else {
          const regIdx = Number(filter);
          cellRow = candidates.find((r) => r[3] === regIdx) || null;
        }
        if (!cellRow) {
          html += `<td style="color:var(--text-muted);text-align:center;font-size:0.7rem;">—</td>`;
          return;
        }
        const val = hmMode === 'pred' ? cellRow[5] : hmMode === 'actual' ? cellRow[7] : cellRow[5] - cellRow[7];
        const bg = heatmapColor(val, hmMode);
        const fg = textColorForYield(val, hmMode);
        const isActive = cellRow[2] === currentRow[2] && cellRow[3] === currentRow[3] && cellRow[4] === currentRow[4];
        const txt = hmMode === 'err' ? `${val > 0 ? '+' : ''}${val.toFixed(1)}` : `${val.toFixed(0)}%`;
        html += `<td><button type="button" class="hm-cell ${isActive ? 'active' : ''}" data-l="${cellRow[2]}" data-b="${cellRow[3]}" data-s="${cellRow[4]}" title="${esc(ligName)} + ${esc(ORG.reagents[cellRow[3]])} / ${esc(ORG.solvents[si])} · Pred ${cellRow[5]}% | Actual ${cellRow[7]}%" style="width:100%;background:${bg};color:${fg}">${txt}</button></td>`;
      });
      html += '</tr>';
    });
    html += '</tbody>';
    table.innerHTML = html;

    table.querySelectorAll('.hm-cell').forEach((btn) => {
      btn.addEventListener('click', () => {
        selLig.value = btn.dataset.l;
        selReg.value = btn.dataset.b;
        selSol.value = btn.dataset.s;
        renderStudio();
      });
    });
  }

  selR1.addEventListener('change', () => {
    const r1i = Number(selR1.value);
    populateValidR2(r1i, Number(selR2.value));
    populateValidSolvents(r1i, Number(selR2.value), Number(selSol.value));
    autoOptimize(false);
  });
  selR2.addEventListener('change', () => {
    populateValidSolvents(Number(selR1.value), Number(selR2.value), Number(selSol.value));
    autoOptimize(false);
  });
  [selLig, selReg, selSol, hmBaseFilter].forEach((el) => el.addEventListener('change', renderStudio));

  $('hm-mode').querySelectorAll('button').forEach((btn) => {
    btn.addEventListener('click', () => {
      $('hm-mode').querySelectorAll('button').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      hmMode = btn.dataset.mode;
      renderStudio();
    });
  });

  $('btn-auto-opt').addEventListener('click', () => autoOptimize(true));
  $('hero-opt-btn').addEventListener('click', () => {
    switchTab('studio');
    autoOptimize(true);
    $('view-studio').scrollIntoView({ behavior: 'smooth', block: 'start' });
  });

  $('btn-export-top10').addEventListener('click', () => {
    const r1i = Number(selR1.value);
    const r2i = Number(selR2.value);
    const top = getPairRows(r1i, r2i).sort((a, b) => b[5] - a[5]).slice(0, 10);
    downloadCSV(
      `synthiq_top10_${ORG.r1Meta[ORG.r1[r1i]]?.short || 'rxn'}.csv`,
      ['Rank', 'Reactant 1', 'Reactant 2', 'Ligand', 'Reagent/Base', 'Solvent', 'ML Predicted Yield (%)', 'Ensemble Spread (±%)', 'Actual Yield (%)', 'Temp (C)', 'pH'],
      top.map((r, i) => [i + 1, ORG.r1[r[0]], ORG.r2[r[1]], ORG.ligands[r[2]], ORG.reagents[r[3]], ORG.solvents[r[4]], r[5], r[6], r[7], r[8], r[9]])
    );
    showToast('Exported Top-10 ML recipes to CSV');
  });

  // ── Inorganic Ionic Lab (Exact Client-Side Ion Parser) ──
  const CAT_Q = { H: 1, Li: 1, Na: 1, K: 1, Ag: 1, NH4: 1, Mg: 2, Ca: 2, Ba: 2, Fe: 2, Cu: 2, Zn: 2, Al: 3 };
  const AN_Q = { Cl: 1, Br: 1, I: 1, OH: 1, NO3: 1, CO3: 2, SO4: 2 };
  const gcd = (a, b) => (b === 0 ? a : gcd(b, a % b));
  const subNum = (n) => (n > 1 ? String(n).replace(/\d/g, (d) => '₀₁₂₃₄₅₆₇₈₉'[Number(d)]) : '');

  function parseIons(formula) {
    const s = String(formula).trim();
    if (['HCl', 'HBr', 'HI', 'HNO3', 'H2SO4'].includes(s)) return ['H', s.slice(1)];
    if (['NaOH', 'KOH', 'LiOH', 'Ca(OH)2', 'Ba(OH)2'].includes(s)) return [s.match(/^[A-Z][a-z]?/)[0], 'OH'];
    if (s === 'NH3') return ['NH4', 'NH2'];
    if (s.startsWith('NH4')) return ['NH4', s.includes('CO') ? 'CO3' : s.replace('NH4', '').replace(/^2/, '')];
    for (const an of ['CO3', 'NO3', 'SO4', 'Cl', 'Br', 'I']) {
      if (s.includes(an)) {
        const cat = s.slice(0, s.indexOf(an)).replace(/\d+$/, '').replace(/\($/, '');
        return [cat || 'Other', an];
      }
    }
    return ['Other', 'Other'];
  }

  function makeSalt(cat, an) {
    if (cat === 'H' && an === 'OH') return 'H₂O';
    if (cat === 'H' && an === 'CO3') return 'H₂O + CO₂↑';
    const cq = CAT_Q[cat] || 1;
    const aq = AN_Q[an] || 1;
    const g = gcd(cq, aq);
    const nc = aq / g;
    const na = cq / g;
    const cStr = nc > 1 && cat === 'NH4' ? `(NH₄)${subNum(nc)}` : `${toSub(cat)}${subNum(nc)}`;
    const aStr = na > 1 && ['OH', 'NO3', 'CO3', 'SO4'].includes(an) ? `(${toSub(an)})${subNum(na)}` : `${toSub(an)}${subNum(na)}`;
    return cStr + aStr;
  }

  function classifyInorg(r1, r2) {
    const [c1, a1] = parseIons(r1);
    const [c2, a2] = parseIons(r2);
    if (c1 === 'Other' || c2 === 'Other' || a1 === 'Other' || a2 === 'Other') {
      return { product: `${toSub(r1)} + ${toSub(r2)} (complex)`, rxnClass: 'Double_Displacement', driving: 'Complexation / Equilibrium', c1, a1, c2, a2 };
    }
    if (a1 === a2 || c1 === c2) {
      return { product: `No net exchange (${toSub(r1)} / ${toSub(r2)})`, rxnClass: 'Double_Displacement', driving: 'Common ion — spectator equilibrium', c1, a1, c2, a2 };
    }
    const p1 = makeSalt(c1, a2);
    const p2 = makeSalt(c2, a1);
    const eq = `${p1} + ${p2}`;
    if (eq.includes('CO₂')) return { product: eq, rxnClass: 'Gas_Evolution', driving: 'CO₂(g) effervescence shifts equilibrium forward', c1, a1, c2, a2 };
    if (eq.includes('H₂O')) return { product: eq, rxnClass: 'Neutralization', driving: 'Exothermic H⁺ + OH⁻ → H₂O formation', c1, a1, c2, a2 };
    if (['AgCl', 'AgBr', 'AgI', 'BaCO₃', 'CaCO₃', 'CuCO₃', 'FeCO₃', 'ZnCO₃', 'MgCO₃', 'BaSO₄'].some((x) => eq.includes(x))) {
      return { product: eq, rxnClass: 'Precipitation', driving: 'Insoluble solid precipitate formation (Ksp << 1)', c1, a1, c2, a2 };
    }
    return { product: eq, rxnClass: 'Double_Displacement', driving: 'Aqueous ionic metathesis', c1, a1, c2, a2 };
  }

  const inR1 = $('inorg-r1');
  const inR2 = $('inorg-r2');
  INORG.r1.forEach((n) => inR1.add(new Option(toSub(n), n)));
  INORG.r2.forEach((n) => inR2.add(new Option(toSub(n), n)));
  inR1.value = INORG.r1.includes('AgBr') ? 'AgBr' : INORG.r1[0];
  inR2.value = INORG.r2.includes('MgI2') ? 'MgI2' : INORG.r2[0];

  function renderInorganic() {
    const r1 = inR1.value;
    const r2 = inR2.value;
    const info = classifyInorg(r1, r2);
    const rec = INORG.records[`${r1}|${r2}`] || INORG.records[`${r2}|${r1}`];
    const clsLabel = info.rxnClass.replace(/_/g, ' ');
    const clsColor =
      info.rxnClass === 'Precipitation' ? 'pill-cyan' :
      info.rxnClass === 'Gas_Evolution' ? 'pill-amber' :
      info.rxnClass === 'Neutralization' ? 'pill-emerald' : 'pill-violet';

    $('inorg-class-pill').className = `pill ${clsColor}`;
    $('inorg-class-pill').textContent = clsLabel;
    $('inorg-source-note').textContent = rec
      ? 'Matched recorded experimental entry in inorganic_dataset.xlsx (balanced formula verified)'
      : 'Generalizing to unseen ionic pair via chemical ion-decomposition rules';

    $('inorg-eq').innerHTML = `
      <span class="eq-chip eq-r1">${esc(toSub(r1))}</span>
      <span style="color:var(--text-muted)">+</span>
      <span class="eq-chip eq-r2">${esc(toSub(r2))}</span>
      <span class="eq-arrow">${esc(rec ? rec.solvent : 'Aqueous')}<br/>──────⟶<br/>${esc(rec && rec.catalyst !== 'None' ? rec.catalyst : 'Ionic')}</span>
      <span class="eq-chip eq-prod">${esc(info.product)}</span>
    `;

    $('inorg-ions').innerHTML = `
      <span class="pill pill-cyan mono">Cation 1: ${esc(info.c1)}⁺</span>
      <span class="pill pill-muted mono">Anion 1: ${esc(toSub(info.a1))}⁻</span>
      <span class="pill pill-violet mono">Cation 2: ${esc(info.c2)}⁺</span>
      <span class="pill pill-muted mono">Anion 2: ${esc(toSub(info.a2))}⁻</span>
    `;

    const c = rec || {
      catalyst: 'Pt / None',
      ligand: 'NH₃ / None',
      reagent: info.rxnClass === 'Neutralization' ? 'H₂O' : 'K⁺/Na⁺ medium',
      solvent: 'Water',
      temp: INORG.stats.meanTemp,
      pressure: INORG.stats.meanPressure,
      ph: INORG.stats.meanPh,
      yield: INORG.stats.meanYield,
    };

    $('inorg-params').innerHTML = `
      <div class="param-tile"><div class="k">Driving Force</div><div class="v" style="font-size:0.86rem;color:#67e8f9">${esc(clsLabel)}</div><div class="s">${esc(info.driving)}</div></div>
      <div class="param-tile"><div class="k">Solvent (${rec ? 'recorded' : 'mean'})</div><div class="v mono">${esc(c.solvent)}</div><div class="s">Catalyst: ${esc(c.catalyst)}</div></div>
      <div class="param-tile"><div class="k">Ligand / Reagent</div><div class="v mono">${esc(c.reagent)}</div><div class="s">Ligand: ${esc(c.ligand)}</div></div>
      <div class="param-tile"><div class="k">Temp (${rec ? 'recorded' : 'dataset avg'})</div><div class="v mono">${c.temp} °C</div><div class="s">Exploratory column</div></div>
      <div class="param-tile"><div class="k">Pressure (${rec ? 'recorded' : 'dataset avg'})</div><div class="v mono">${c.pressure} atm</div><div class="s">Exploratory column</div></div>
      <div class="param-tile"><div class="k">Yield (${rec ? 'recorded' : 'dataset avg'})</div><div class="v mono" style="color:#fcd34d">${c.yield}%</div><div class="s">Mean: ${INORG.stats.meanYield}%</div></div>
    `;
  }

  inR1.addEventListener('change', renderInorganic);
  inR2.addEventListener('change', renderInorganic);
  $('inorg-random-btn').addEventListener('click', () => {
    inR1.value = INORG.r1[Math.floor(Math.random() * INORG.r1.length)];
    inR2.value = INORG.r2[Math.floor(Math.random() * INORG.r2.length)];
    renderInorganic();
  });
  document.querySelectorAll('[data-pair]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const [a, b] = btn.dataset.pair.split('|');
      if (INORG.r1.includes(a)) inR1.value = a;
      if (INORG.r2.includes(b)) inR2.value = b;
      renderInorganic();
    });
  });

  // ── Model Lab (Real 5-Fold CV Diagnostics) ──
  let modelLabRendered = false;
  function renderModelLab() {
    if (modelLabRendered) return;
    modelLabRendered = true;

    // Organic leaderboard
    $('org-lb-body').innerHTML = ORG.leaderboard
      .map((m) => {
        const isBest = m.model === 'Stacked Ensemble';
        return `<tr class="${isBest ? 'highlight' : ''}">
          <td style="font-weight:${isBest ? '700' : '500'};color:${isBest ? '#67e8f9' : '#e2e8f0'}">${esc(m.model)}</td>
          <td class="mono" style="color:#34d399;font-weight:700">${m.r2.toFixed(4)}</td>
          <td class="mono">${m.mae.toFixed(2)}%</td>
          <td class="mono">${m.rmse.toFixed(2)}%</td>
          <td class="mono">${(m.tierAcc * 100).toFixed(1)}%</td>
        </tr>`;
      })
      .join('');

    $('ens-weights').innerHTML = Object.entries(ORG.stats.weights)
      .filter(([, w]) => w > 0.001)
      .sort((a, b) => b[1] - a[1])
      .map(([k, w]) => `<span class="pill pill-cyan mono">${esc(k)}: ${(w * 100).toFixed(1)}%</span>`)
      .join('');

    // Predicted vs Actual SVG Scatter
    const W = 480, H = 270, pad = 38;
    const xPos = (v) => pad + (v / 100) * (W - pad - 18);
    const yPos = (v) => H - pad - (v / 100) * (H - pad - 18);
    let svg = `<svg viewBox="0 0 ${W} ${H}">`;
    [0, 25, 50, 75, 100].forEach((tick) => {
      svg += `<line x1="${pad}" y1="${yPos(tick)}" x2="${W - 18}" y2="${yPos(tick)}" stroke="rgba(255,255,255,0.06)" />`;
      svg += `<text x="${pad - 8}" y="${yPos(tick) + 3}" text-anchor="end" fill="#6c7d96" font-size="10" font-family="JetBrains Mono,monospace">${tick}</text>`;
      svg += `<text x="${xPos(tick)}" y="${H - pad + 16}" text-anchor="middle" fill="#6c7d96" font-size="10" font-family="JetBrains Mono,monospace">${tick}</text>`;
    });
    svg += `<line x1="${xPos(0)}" y1="${yPos(0)}" x2="${xPos(100)}" y2="${yPos(100)}" stroke="rgba(52,211,153,0.75)" stroke-width="1.5" stroke-dasharray="5 4" />`;
    ORG.scatter.forEach(([act, pred]) => {
      svg += `<circle cx="${xPos(act).toFixed(1)}" cy="${yPos(pred).toFixed(1)}" r="3.2" fill="rgba(34,211,238,0.62)"><title>Actual: ${act}% · Pred: ${pred}%</title></circle>`;
    });
    svg += `<text x="${W / 2}" y="${H - 4}" text-anchor="middle" fill="#94a3b8" font-size="10">Actual Measured HPLC UV Yield (%)</text>`;
    svg += `<text x="12" y="${H / 2}" text-anchor="middle" transform="rotate(-90 12 ${H / 2})" fill="#94a3b8" font-size="10">ML Predicted Yield (%)</text>`;
    svg += `</svg>`;
    $('scatter-container').innerHTML = svg;

    // Permutation Feature Importance
    $('feat-imp-list').innerHTML = ORG.featureImportances
      .map(
        (f) => `<div class="bar-row">
          <span style="font-weight:600;color:#dbe7f5">${esc(f.feature)}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${f.pct}%;background:linear-gradient(90deg,#22d3ee,#a78bfa)"></div></div>
          <span class="mono" style="text-align:right;color:#67e8f9">−${f.impact.toFixed(3)} R²</span>
        </div>`
      )
      .join('');

    // Ligand Yield Bars
    const maxL = Math.max(...ORG.ligandStats.map((x) => x.mean), 1);
    $('ligand-bars').innerHTML = ORG.ligandStats
      .map(
        (l) => `<div class="bar-row">
          <span class="mono" style="font-weight:600;color:#dbe7f5">${esc(l.name)}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${(l.mean / maxL) * 100}%;background:linear-gradient(90deg,#0ea5e9,#34d399)"></div></div>
          <span class="mono" style="text-align:right;color:#6ee7b7">${l.mean.toFixed(1)}%</span>
        </div>`
      )
      .join('');

    // Inorganic Leaderboard
    $('inorg-lb-body').innerHTML = INORG.leaderboard
      .map((m) => {
        const best = m.model === INORG.stats.bestModel;
        return `<tr class="${best ? 'highlight' : ''}">
          <td style="font-weight:${best ? '700' : '500'};color:${best ? '#c4b5fd' : '#e2e8f0'}">${esc(m.model)}</td>
          <td class="mono" style="color:#34d399;font-weight:700">${(m.accuracy * 100).toFixed(2)}%</td>
          <td class="mono">${m.macroF1.toFixed(4)}</td>
        </tr>`;
      })
      .join('');

    // Confusion Matrix
    const cls = INORG.classes;
    const cm = INORG.confusionMatrix;
    const n = cls.length;
    let cmHtml = `<div class="cm-grid" style="grid-template-columns: 110px repeat(${n}, 1fr);">`;
    cmHtml += `<div></div>`;
    cls.forEach((c) => {
      cmHtml += `<div class="mono" style="font-size:0.62rem;text-align:center;color:var(--text-muted);align-self:end">${esc(c.replace('_', ' '))}</div>`;
    });
    cm.forEach((row, r) => {
      const rSum = row.reduce((a, b) => a + b, 0) || 1;
      cmHtml += `<div class="mono" style="font-size:0.67rem;color:var(--text-sec);display:flex;align-items:center">${esc(cls[r].replace('_', ' '))}</div>`;
      row.forEach((v, c) => {
        const alpha = (v / rSum) * 0.72 + (v > 0 ? 0.1 : 0.02);
        const bg = r === c ? `rgba(16,185,129,${alpha.toFixed(2)})` : v > 0 ? `rgba(251,113,133,${alpha.toFixed(2)})` : 'rgba(255,255,255,0.03)';
        cmHtml += `<div class="cm-cell mono" style="background:${bg};font-weight:${r === c ? '700' : '500'}">${v}</div>`;
      });
    });
    cmHtml += `</div>`;
    $('cm-container').innerHTML = cmHtml;
  }

  // ── Dataset Explorer ──
  const expR1 = $('exp-r1');
  const expLig = $('exp-lig');
  expR1.add(new Option('All Reactant 1', 'all'));
  ORG.r1.forEach((n, i) => expR1.add(new Option(n, String(i))));
  expLig.add(new Option('All Ligands', 'all'));
  ORG.ligands.forEach((n, i) => expLig.add(new Option(n, String(i))));

  function renderExplorer() {
    const q = $('exp-search').value.trim().toLowerCase();
    const fR1 = expR1.value;
    const fLig = expLig.value;
    const minY = parseFloat($('exp-min-y').value) || 0;

    currentFilteredExp = ROWS.filter((r) => {
      if (fR1 !== 'all' && r[0] !== Number(fR1)) return false;
      if (fLig !== 'all' && r[2] !== Number(fLig)) return false;
      if (r[7] < minY) return false;
      if (q) {
        const blob = `${ORG.r1[r[0]]} ${ORG.r2[r[1]]} ${ORG.ligands[r[2]]} ${ORG.reagents[r[3]]} ${ORG.solvents[r[4]]}`.toLowerCase();
        if (!blob.includes(q)) return false;
      }
      return true;
    }).sort((a, b) => b[7] - a[7]);

    const totalPages = Math.max(1, Math.ceil(currentFilteredExp.length / EXP_PER_PAGE));
    if (expPage > totalPages) expPage = 1;
    const slice = currentFilteredExp.slice((expPage - 1) * EXP_PER_PAGE, expPage * EXP_PER_PAGE);

    $('exp-count').textContent = `${currentFilteredExp.length.toLocaleString()} rows`;
    $('exp-page-info').textContent = `Page ${expPage} of ${totalPages}`;
    $('exp-body').innerHTML = slice
      .map(
        (r) => `<tr>
          <td>${esc(ORG.r1Meta[ORG.r1[r[0]]]?.short || ORG.r1[r[0]])}</td>
          <td>${esc(ORG.r2[r[1]])}</td>
          <td class="mono" style="color:#67e8f9">${esc(ORG.ligands[r[2]])}</td>
          <td class="mono">${esc(ORG.reagents[r[3]])}</td>
          <td class="mono">${esc(ORG.solvents[r[4]])}</td>
          <td class="mono">${r[8].toFixed(1)}°C</td>
          <td class="mono" style="color:#34d399">${r[5].toFixed(1)}%</td>
          <td class="mono" style="font-weight:700">${r[7].toFixed(1)}%</td>
        </tr>`
      )
      .join('');
  }

  ['exp-search', 'exp-min-y'].forEach((id) =>
    $(id).addEventListener('input', () => {
      expPage = 1;
      renderExplorer();
    })
  );
  [expR1, expLig].forEach((el) =>
    el.addEventListener('change', () => {
      expPage = 1;
      renderExplorer();
    })
  );
  $('exp-prev').addEventListener('click', () => {
    if (expPage > 1) { expPage--; renderExplorer(); }
  });
  $('exp-next').addEventListener('click', () => {
    const totalPages = Math.max(1, Math.ceil(currentFilteredExp.length / EXP_PER_PAGE));
    if (expPage < totalPages) { expPage++; renderExplorer(); }
  });
  $('exp-export-btn').addEventListener('click', () => {
    downloadCSV(
      'synthiq_filtered_dataset.csv',
      ['Reactant 1', 'Reactant 2', 'Ligand', 'Base', 'Solvent', 'Temp (C)', 'pH', 'Pressure', 'ML Pred (%)', 'Actual (%)'],
      currentFilteredExp.slice(0, 5760).map((r) => [ORG.r1[r[0]], ORG.r2[r[1]], ORG.ligands[r[2]], ORG.reagents[r[3]], ORG.solvents[r[4]], r[8], r[9], r[10], r[5], r[7]])
    );
    showToast(`Exported ${currentFilteredExp.length} rows to CSV`);
  });

  // ── Model-Aware ChemBot ──
  const drawerBg = $('drawer-bg');
  const chatMsgs = $('chat-msgs');
  const chatChips = $('chat-chips');
  const starPrompts = [
    'What is the model CV R²?',
    'Best ligand overall?',
    'Explain Suzuki coupling',
    'Inorganic classifier audit',
  ];

  function appendMsg(text, who) {
    const div = document.createElement('div');
    div.className = `msg ${who}`;
    div.textContent = text;
    chatMsgs.appendChild(div);
    chatMsgs.scrollTop = chatMsgs.scrollHeight;
  }

  function botReply(q) {
    const s = q.toLowerCase();
    if (s.includes('r²') || s.includes('r2') || s.includes('accuracy') || s.includes('score') || s.includes('benchmark')) {
      return `Our 5-fold cross-validated Stacked Ensemble achieves R² = ${ORG.stats.r2.toFixed(4)} (MAE ${ORG.stats.mae.toFixed(2)}%, RMSE ${ORG.stats.rmse.toFixed(2)}%) across ${ORG.stats.nRows.toLocaleString()} Suzuki reactions, with a ${ORG.stats.top5HitPct.toFixed(0)}% Top-5 plate recommendation hit rate. The inorganic reaction-class classifier hits ${(INORG.stats.accuracy * 100).toFixed(1)}% accuracy (Macro-F1 ${INORG.stats.macroF1.toFixed(4)}).`;
    }
    if (s.includes('ligand') || s.includes('best')) {
      const top3 = ORG.ligandStats.slice(0, 3).map((l) => `${l.name} (${l.mean.toFixed(1)}% avg)`).join(', ');
      return `Top-performing phosphine ligands overall in the 5,760-reaction screen are: ${top3}. Use the Auto-Optimize button in Organic Studio to lock the highest-yield Ligand + Base + Solvent for your exact substrate pair.`;
    }
    if (s.includes('suzuki') || s.includes('organic')) {
      return `Suzuki-Miyaura cross-coupling forms C–C bonds between an aryl halide/triflate (e.g. 6-chloroquinoline) and a boron nucleophile using Pd(OAc)₂ catalyst, a phosphine ligand, and base. Ligand choice is the single strongest yield driver in our permutation importance audit!`;
    }
    if (s.includes('inorganic') || s.includes('audit') || s.includes('honest')) {
      return `On inorganic_dataset.xlsx (564 reactions), chemical ion-decomposition features allow ${INORG.stats.bestModel} to classify reaction mechanisms (Precipitation, Gas Evolution, Neutralization, Double Displacement) at ${(INORG.stats.accuracy * 100).toFixed(1)}% CV accuracy. Continuous yield/temp columns show R² ≈ ${INORG.stats.yieldR2Audit.toFixed(2)} (synthetic uniform noise), so we transparently report them as exploratory rather than fake predictions.`;
    }
    return `Ask me about our Stacked Ensemble CV R², top ligands (${ORG.ligandStats[0].name}), Suzuki cross-coupling conditions, or the inorganic reaction classifier audit.`;
  }

  appendMsg(
    `Welcome to SynthIQ. I'm grounded in the real 5-fold CV results (Organic R² ${ORG.stats.r2.toFixed(3)} · Inorganic ${(INORG.stats.accuracy * 100).toFixed(1)}% Acc). Ask me anything about the models or chemistry!`,
    'bot'
  );
  starPrompts.forEach((p) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'chat-chip';
    b.textContent = p;
    b.addEventListener('click', () => {
      appendMsg(p, 'user');
      setTimeout(() => appendMsg(botReply(p), 'bot'), 220);
    });
    chatChips.appendChild(b);
  });

  $('fab-chat').addEventListener('click', () => drawerBg.classList.add('open'));
  $('btn-close-chat').addEventListener('click', () => drawerBg.classList.remove('open'));
  drawerBg.addEventListener('click', (e) => { if (e.target === drawerBg) drawerBg.classList.remove('open'); });
  $('chat-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const val = $('chat-input').value.trim();
    if (!val) return;
    appendMsg(val, 'user');
    $('chat-input').value = '';
    setTimeout(() => appendMsg(botReply(val), 'bot'), 240);
  });

  // ── Optional Researcher Profile Modal ──
  const pfModal = $('profile-modal');
  try {
    const saved = JSON.parse(localStorage.getItem('synthiq-profile') || 'null');
    if (saved?.name) $('profile-label').textContent = saved.name;
  } catch {}
  $('btn-profile').addEventListener('click', () => pfModal.classList.add('open'));
  $('profile-close').addEventListener('click', () => pfModal.classList.remove('open'));
  pfModal.addEventListener('click', (e) => { if (e.target === pfModal) pfModal.classList.remove('open'); });
  $('profile-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const name = $('pf-name').value.trim() || 'Researcher';
    localStorage.setItem('synthiq-profile', JSON.stringify({ name, inst: $('pf-inst').value, role: $('pf-role').value }));
    $('profile-label').textContent = name;
    pfModal.classList.remove('open');
    showToast(`Signed in locally as ${name}`);
  });

  // ── Boot Organic Studio on 6-chloroquinoline + auto-optimized recipe ──
  const defaultR1 = Math.max(0, ORG.r1.indexOf('6-chloroquinoline'));
  selR1.value = String(defaultR1);
  populateValidR2(defaultR1, 0);
  populateValidSolvents(defaultR1, Number(selR2.value), 0);
  autoOptimize(false);
  renderInorganic();
})();
