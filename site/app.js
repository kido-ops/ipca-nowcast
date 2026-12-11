const C = { model: '#e07a2e', focus: '#3d8fd6', tx: '#e8e6e3', dim: '#8d8b88', line: '#232327', good: '#4cae6e' };
const pp = v => (v == null ? '–' : (v >= 0 ? '' : '−') + Math.abs(v).toFixed(2));
const pct = v => Math.round(v * 100) + '%';
const MONTHS = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
const mlabel = s => { const [y, m] = s.split('-'); return `${MONTHS[+m - 1]} ${y}`; };
const $ = id => document.getElementById(id);
const width = el => Math.max(280, el.clientWidth);
const axis = { style: { color: C.dim }, grid: false };

function legend(el, items) {
  el.innerHTML = items.map(([name, col, dot]) => `<span><i class="${dot ? 'dot' : ''}" style="background:${col}"></i>${name}</span>`).join('');
}

function render(d) {
  const T = Object.fromEntries(d.table.map(r => [r.name, r]));
  const m = T['Model'], f = d.table.find(r => r.name.startsWith('Focus (')), t = d.tests;

  $('stats').innerHTML = [
    [f.mae.toFixed(3), 'Focus mean error, p.p.'],
    [m.mae.toFixed(3), 'Model mean error, p.p.'],
    [pct(t.model_wins), 'Months the model was closer'],
    [d.n, `Months scored, ${mlabel(d.window[0])}–${mlabel(d.window[1])}`],
  ].map(([b, s]) => `<div class="stat"><b>${b}</b><span>${s}</span></div>`).join('');

  // Live
  const n = d.next;
  if (n) {
    const fl = n.focus_latest && n.focus_latest.median !== n.focus ? `latest survey ${n.focus_latest.date}: ${pp(n.focus_latest.median)}` : `survey before ${n.cutoff}`;
    // If this month is already frozen, the card shows the frozen numbers: those are what gets scored.
    const fz = (d.live_log || []).find(e => e.month === n.month);
    const shown = fz ? fz.model : n.model, band = fz ? fz.band80 : n.band80;
    const rel = n.release ? `IBGE publishes ${new Date(n.release + 'T12:00:00Z').toLocaleDateString('en-GB', { day: 'numeric', month: 'short' })}` : '';
    $('live-card').innerHTML = `
      <div class="main"><div class="k">IPCA ${mlabel(n.month)} · model nowcast${fz ? ` · frozen v${fz.model_version}` : ''}</div><div class="v" style="color:${C.model}">${pp(shown)}%</div><div class="s">80% band ${pp(band[0])} to ${pp(band[1])}${rel ? ' · ' + rel : ''}</div></div>
      <div><div class="k"><span class="sw" style="background:${C.focus}"></span>Focus median</div><div class="v">${pp(n.focus)}%</div><div class="s">${fl}</div></div>
      <div><div class="k">Focus + model blend</div><div class="v">${pp(fz && fz.blend != null ? fz.blend : n.blend)}%</div><div class="s">${Math.round(d.tests.blend_weight * 100)}% weight on the model</div></div>
      <div><div class="k">IPCA-15 ${mlabel(n.month)}</div><div class="v">${pp(n.ipca15)}%</div><div class="s">IPC-M ${pp(n.ipcm)}% · Top 5 ${pp(n.focus_top5)}%</div></div>`;
    const diff = shown - n.focus;
    $('live-note').innerHTML = `
      <p>The model expects <b>${pp(shown)}%</b> for ${mlabel(n.month)}, ${Math.abs(diff) < 0.02 ? 'in line with' : diff > 0 ? `${pp(diff)} p.p. above` : `${pp(-diff)} p.p. below`} the Focus median of ${pp(n.focus)}%. Both were frozen on ${n.cutoff}.</p>
      ${fz && fz.model_version !== d.model_version ? `<p>This month was frozen with model v${fz.model_version}. The current model (v${d.model_version}) would say ${pp(n.model)}%, but the frozen number is the one that counts. The group breakdown below is from v${d.model_version}.</p>` : ''}
      <p>History says to bet on Focus when they disagree. The model is here to show how far public data alone gets you.</p>
      <p style="color:${C.dim}">Last published IPCA: ${mlabel(d.last_ipca)}. This page rebuilds itself every day.</p>`;
    const g = n.groups.slice().sort((a, b) => b.contrib - a.contrib);
    const el = $('live-groups');
    el.replaceChildren(Plot.plot({
      width: width(el), height: 260, marginLeft: 140, marginRight: 40,
      x: { ...axis, label: null, tickFormat: v => v.toFixed(2), domain: [Math.min(0, d3.min(g, r => r.contrib)) * 1.1, d3.max(g, r => r.contrib) * 1.15] },
      y: { ...axis, label: null, domain: g.map(r => r.label), tickSize: 0 },
      marks: [
        Plot.ruleX([0], { stroke: C.line }),
        Plot.barX(g, { y: 'label', x: 'contrib', fill: C.model, rx: 2, insetTop: 3, insetBottom: 3 }),
        Plot.text(g.filter(r => r.contrib >= 0), { y: 'label', x: 'contrib', text: r => pp(r.contrib), dx: 5, textAnchor: 'start', fill: C.dim }),
        Plot.text(g.filter(r => r.contrib < 0), { y: 'label', x: 0, text: r => pp(r.contrib), dx: 5, textAnchor: 'start', fill: C.dim }),
        Plot.tip(g, Plot.pointerY({ y: 'label', x: 'contrib', title: r => `${r.label}\nweight ${r.weight.toFixed(1)}%\nnowcast ${pp(r.pred)}% m/m\nIPCA-15 ${pp(r.ipca15)}%\ncontribution ${pp(r.contrib)} p.p.` })),
      ],
    }));
  }

  // Scoreboard
  const dm = t.dm_model_vs_focus, enc = t.enc_model_into_focus;
  $('score-text').innerHTML = `Out-of-sample, ${mlabel(d.window[0])} to ${mlabel(d.window[1])}. The Focus median misses by <b>${f.mae.toFixed(3)}</b> p.p. on average; the model by <b>${m.mae.toFixed(3)}</b>. A Diebold-Mariano test rejects equal accuracy (p = ${dm.p < 0.001 ? '<0.001' : dm.p.toFixed(3)}). The encompassing test asks a sharper question: <i>does the model add anything to Focus?</i> The best blend puts λ = ${enc.lambda.toFixed(2)} on the model, not significantly different from zero (p = ${enc.p.toFixed(2)}). Almost everything the model knows, the consensus already priced in. Blending the two with a weight learned only from past months (currently ${Math.round(t.blend_weight * 100)}% on the model) edges Focus by a hair, which is not statistically significant (p = ${t.dm_blend_vs_focus.p.toFixed(2)}). That matches the literature: combinations are the realistic win.`;
  const best = k => Math.min(...d.table.map(r => k === 'hit_10bp' ? -r[k] : Math.abs(r[k])));
  const isBest = (r, k) => (k === 'hit_10bp' ? -r[k] : Math.abs(r[k])) === best(k);
  $('score-table').innerHTML = `<thead><tr><th>Forecast</th><th>MAE</th><th>RMSE</th><th>Bias</th><th>Within 0.10 p.p.</th></tr></thead><tbody>` +
    d.table.map(r => `<tr><td>${r.name === 'Model' ? `<span class="sw" style="background:${C.model}"></span>` : r.name.startsWith('Focus (') ? `<span class="sw" style="background:${C.focus}"></span>` : '<span class="sw"></span>'}${r.name}</td>` +
      ['mae', 'rmse', 'bias', 'hit_10bp'].map(k => `<td class="${isBest(r, k) ? 'best' : ''}">${k === 'hit_10bp' ? pct(r[k]) : (k === 'bias' && r[k] > 0 ? '+' : '') + r[k].toFixed(3)}</td>`).join('') + '</tr>').join('') + '</tbody>';

  const h = d.history.map(r => ({ ...r, date: new Date(r.month + '-15') }));
  legend($('leg1'), [['Actual IPCA', C.tx, true], ['Model', C.model], ['Focus median', C.focus]]);
  const long = h.flatMap(r => [{ date: r.date, s: 'Model', v: r.model }, { date: r.date, s: 'Focus median', v: r.focus }]);
  const el1 = $('ch-history');
  el1.replaceChildren(Plot.plot({
    width: width(el1), height: 320, marginLeft: 40,
    x: { ...axis, label: null },
    y: { ...axis, label: null, grid: true, tickFormat: v => v.toFixed(1) },
    color: { domain: ['Model', 'Focus median'], range: [C.model, C.focus] },
    marks: [
      Plot.gridY({ stroke: C.line, strokeOpacity: 1 }),
      Plot.ruleY([0], { stroke: '#3a3a3f' }),
      Plot.line(long, { x: 'date', y: 'v', stroke: 's', strokeWidth: 1.6 }),
      Plot.dot(h, { x: 'date', y: 'actual', r: 2.2, fill: C.tx }),
      Plot.ruleX(h, Plot.pointerX({ x: 'date', stroke: C.dim, strokeDasharray: '2,3' })),
      Plot.tip(h, Plot.pointerX({ x: 'date', y: 'actual', title: r => `${mlabel(r.month)}\nactual ${pp(r.actual)}%\nmodel ${pp(r.model)}  (err ${pp(r.model - r.actual)})\nFocus ${pp(r.focus)}  (err ${pp(r.focus - r.actual)})` })),
    ],
  }));

  const roll = (k) => h.map((r, i) => i < 11 ? null : { date: r.date, s: k === 'model' ? 'Model' : 'Focus median', v: d3.mean(h.slice(i - 11, i + 1), x => Math.abs(x[k] - x.actual)) }).filter(Boolean);
  const er = [...roll('model'), ...roll('focus')];
  legend($('leg2'), [['Model', C.model], ['Focus median', C.focus]]);
  const el2 = $('ch-error');
  el2.replaceChildren(Plot.plot({
    width: width(el2), height: 220, marginLeft: 40,
    x: { ...axis, label: null },
    y: { ...axis, label: null, grid: true, domain: [0, d3.max(er, r => r.v) * 1.1], tickFormat: v => v.toFixed(2) },
    color: { domain: ['Model', 'Focus median'], range: [C.model, C.focus] },
    marks: [
      Plot.gridY({ stroke: C.line, strokeOpacity: 1 }),
      Plot.line(er, { x: 'date', y: 'v', stroke: 's', strokeWidth: 2 }),
      Plot.tip(er, Plot.pointerX({ x: 'date', y: 'v', stroke: 's', title: r => `${r.s}\n${r.date.toISOString().slice(0, 7)}\n12m MAE ${r.v.toFixed(3)}` })),
    ],
  }));

  // Why
  const ab = d.ablation;
  const el3 = $('ch-ablation');
  el3.replaceChildren(Plot.plot({
    width: width(el3), height: 230, marginLeft: 170, marginRight: 50,
    x: { ...axis, label: null, domain: [0, Math.max(...ab.map(r => r.mae)) * 1.1], tickFormat: v => v.toFixed(2) },
    y: { ...axis, label: null, domain: ab.map(r => r.name) },
    marks: [
      Plot.barX(ab, { y: 'name', x: 'mae', fill: C.model, rx: 2, insetTop: 4, insetBottom: 4 }),
      Plot.ruleX([f.mae], { stroke: C.focus, strokeWidth: 2 }),
      Plot.text([f.mae], { x: d => d, frameAnchor: 'top', dy: -2, text: () => 'Focus', fill: C.focus, textAnchor: 'start', dx: 4 }),
      Plot.text(ab, { y: 'name', x: 'mae', text: r => r.mae.toFixed(3), dx: 5, textAnchor: 'start', fill: C.dim }),
    ],
  }));
  const gs = d.groups.slice().sort((a, b) => b.contrib_mae - a.contrib_mae);
  const el4 = $('ch-groups');
  el4.replaceChildren(Plot.plot({
    width: width(el4), height: 230, marginLeft: 150, marginRight: 50,
    x: { ...axis, label: null, tickFormat: v => v.toFixed(2) },
    y: { ...axis, label: null, domain: gs.map(r => r.label) },
    marks: [
      Plot.barX(gs, { y: 'label', x: 'contrib_mae', fill: C.model, rx: 2, insetTop: 3, insetBottom: 3 }),
      Plot.text(gs, { y: 'label', x: 'contrib_mae', text: r => r.contrib_mae.toFixed(3), dx: 5, textAnchor: 'start', fill: C.dim }),
      Plot.tip(gs, Plot.pointerY({ y: 'label', x: 'contrib_mae', title: r => `${r.label}\nweight ${r.weight.toFixed(1)}%\nshare of headline error ${r.contrib_mae.toFixed(3)} p.p.` })),
    ],
  }));
  const a0 = ab[0].mae, a1 = ab[1].mae;
  $('findings').innerHTML = `
    <li><b>The IPCA-15 does most of the work.</b> Seasonality and past inflation alone miss by ${a0.toFixed(2)} p.p. Adding IBGE's mid-month preview cuts that to ${a1.toFixed(2)}. FGV's IPC-M, FX, Brent, tariff flags and ANP pump prices take it to ${ab[ab.length - 1].mae.toFixed(3)}.</li>
    <li><b>Fuel was the blind spot.</b> Transport, mostly gasoline, is still the largest source of error. Adding ANP's weekly pump-price survey cut its share from ${(0.0835).toFixed(3)} to ${gs.find(r => r.key === 'transport').contrib_mae.toFixed(3)} p.p. What remains lines up with Petrobras repricings late in the month: economists hear them the day they happen, while the survey lags about a week.</li>
    <li><b>Ranking matters less than you'd think.</b> The Top 5 forecasters are not significantly better than the full median (DM p = ${t.dm_top5_vs_focus.p.toFixed(2)}). The consensus is hard to beat because it pools everyone's private calls.</li>`;

  // Live record
  const L = d.live_log || [];
  $('live-table').innerHTML = `<thead><tr><th>Month</th><th>Frozen</th><th>Model</th><th>80% band</th><th>Focus</th><th>Blend</th><th>Actual</th><th>Closer</th></tr></thead><tbody>` +
    L.slice().reverse().map(e => {
      const done = e.actual != null;
      const win = done ? (Math.abs(e.model - e.actual) < Math.abs(e.focus - e.actual) ? 'Model' : Math.abs(e.model - e.actual) > Math.abs(e.focus - e.actual) ? 'Focus' : 'Tie') : '';
      return `<tr><td>${mlabel(e.month)}</td><td>${e.frozen_at.slice(0, 10)} · v${e.model_version}</td><td>${pp(e.model)}</td><td>${pp(e.band80[0])} to ${pp(e.band80[1])}</td><td>${pp(e.focus)}</td><td>${e.blend == null ? '–' : pp(e.blend)}</td>` +
        `<td class="${done ? '' : 'pending'}">${done ? pp(e.actual) : 'awaiting IBGE'}</td><td>${win}</td></tr>`;
    }).join('') + '</tbody>';

  // Uncertainty
  const B = d.bands, dg = d.disagreement;
  $('band-text').innerHTML = `A band is useful only if it covers the outcome as often as it claims. Bands are rebuilt each month from past errors only. The model's conformal band is honest (${pct(B[0].coverage)} coverage) but wide. Focus economists' disagreement carries real information: the spread across forecasters correlates ${dg.corr_spread_abs_error.toFixed(2)} with the size of the consensus miss. Read naively as a normal band, though, it is overconfident. The interval score rewards narrow bands and penalises misses; lower is better.`;
  const bestScore = Math.min(...B.map(b => b.score));
  $('band-table').innerHTML = `<thead><tr><th>Band</th><th>Coverage (target 80%)</th><th>Mean width</th><th>Interval score</th></tr></thead><tbody>` +
    B.map(b => `<tr><td>${b.name}</td><td>${pct(b.coverage)}</td><td>${b.width.toFixed(3)}</td><td class="${b.score === bestScore ? 'best' : ''}">${b.score.toFixed(3)}</td></tr>`).join('') + `</tbody>`;

  // Negative results
  $('tried-table').innerHTML = `<thead><tr><th>Idea</th><th>MAE</th><th>Verdict</th></tr></thead><tbody>` +
    (d.tried || []).map(t => `<tr><td class="l">${t.idea}</td><td>${t.mae}</td><td class="l">${t.verdict}</td></tr>`).join('') + `</tbody>`;

  $('gen').textContent = `Data as of ${d.generated.replace('T', ' ').replace('Z', ' UTC')}`;
}

fetch('data.json?t=' + Date.now()).then(r => r.json()).then(d => {
  render(d);
  let w = innerWidth;
  addEventListener('resize', () => { if (Math.abs(innerWidth - w) > 40) { w = innerWidth; render(d); } });
});
