// SVG charts from bench/results/accuracy.json -> assets/separation.svg, assets/siblings.svg
import { readFile, writeFile } from 'node:fs/promises';

const acc = JSON.parse(await readFile(new URL('./results/accuracy.json', import.meta.url), 'utf8'));
const C = { rel: '#2a78d6', null: '#eb6834', ink: '#0b0b0b', ink2: '#52514e', grid: '#e7e6e2', bg: '#fcfcfb' };
const font = `font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif"`;

// 1. Separation: median cosine of every labeled pair, null vs related, on one axis.
{
  const W = 900, H = 360, L = 230, R = 30, T = 56;
  const x = (c: number) => L + ((c + 0.05) / 1.05) * (W - L - R);
  const rows = [
    { label: 'independent runs (tuning)', pts: acc.nullPairs.filter((p: any) => p.split === 'tune').map((p: any) => p.cos), color: C.null },
    { label: 'independent runs (held-out)', pts: acc.nullPairs.filter((p: any) => p.split === 'test').map((p: any) => p.cos), color: C.null },
    { label: 'same init or data order (measured)', pts: acc.measured.map((p: any) => p.cos), color: '#8a8984' },
    { label: 'documented parent/child', pts: acc.relatedPairs.map((p: any) => p.cos), color: C.rel },
  ];
  let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" ${font}><rect width="${W}" height="${H}" fill="${C.bg}"/>`;
  s += `<text x="20" y="28" font-size="16" font-weight="600" fill="${C.ink}">Shared weights vs independent training, from a few MB of each file</text>`;
  s += `<text x="20" y="46" font-size="12" fill="${C.ink2}">median cosine over 6 canonicalized, sketched weight slices; one dot per pair</text>`;
  for (const t of [0, 0.2, 0.4, 0.6, 0.8, 1]) s += `<line x1="${x(t)}" x2="${x(t)}" y1="${T}" y2="${H - 40}" stroke="${C.grid}"/><text x="${x(t)}" y="${H - 22}" font-size="11" fill="${C.ink2}" text-anchor="middle">${t.toFixed(1)}</text>`;
  s += `<line x1="${x(0.1)}" x2="${x(0.1)}" y1="${T - 4}" y2="${H - 40}" stroke="${C.ink}" stroke-dasharray="4 3"/><text x="${x(0.1) + 4}" y="${T + 4}" font-size="11" fill="${C.ink}">threshold 0.1</text>`;
  rows.forEach((r, i) => {
    const y = T + 34 + i * 60;
    s += `<text x="${L - 12}" y="${y + 4}" font-size="12" fill="${C.ink}" text-anchor="end">${r.label}</text><text x="${L - 12}" y="${y + 19}" font-size="11" fill="${C.ink2}" text-anchor="end">n = ${r.pts.length}</text>`;
    r.pts.forEach((c: number, k: number) => { s += `<circle cx="${x(c).toFixed(1)}" cy="${(y + ((k * 7919) % 17) - 8).toFixed(1)}" r="4" fill="${r.color}" fill-opacity="0.75" stroke="${C.bg}" stroke-width="1"/>`; });
  });
  s += `<text x="${(L + W - R) / 2}" y="${H - 6}" font-size="11" fill="${C.ink2}" text-anchor="middle">median slice cosine</text></svg>`;
  await writeFile(new URL('../assets/separation.svg', import.meta.url), s);
}

// 2. Exact-checkpoint calls by quantization: distance to the true parent vs the nearest sibling.
{
  const cs = acc.cases.filter((c: any) => (c.section === 'own') && c.dist !== undefined);
  const order = ['F16', 'Q8_0', 'Q6_K', 'Q5_K_M', 'Q5_0', 'Q4_K_M', 'Q4_0', 'IQ4_XS', 'Q3_K_M', 'Q2_K'];
  const W = 860, H = 340, L = 70, R = 30, T = 60, B = 50;
  const xs = (q: string) => L + (order.indexOf(q) + 0.5) * ((W - L - R) / order.length);
  const lo = -7, hi = -1;
  const y = (d: number) => T + ((hi - Math.log10(Math.max(d, 1e-7))) / (hi - lo)) * (H - T - B);
  let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" ${font}><rect width="${W}" height="${H}" fill="${C.bg}"/>`;
  s += `<text x="20" y="28" font-size="16" font-weight="600" fill="${C.ink}">Own quantizations: distance to the true parent at each quant level</text>`;
  s += `<text x="20" y="46" font-size="12" fill="${C.ink2}">1 − cosine (log scale); each dot is one file; labels under each level: files called "exact" for the right parent (9 parents)</text>`;
  for (let e = lo; e <= hi; e++) s += `<line x1="${L}" x2="${W - R}" y1="${y(10 ** e)}" y2="${y(10 ** e)}" stroke="${C.grid}"/><text x="${L - 8}" y="${y(10 ** e) + 4}" font-size="11" fill="${C.ink2}" text-anchor="end">1e${e}</text>`;
  for (const q of order) {
    const g = cs.filter((c: any) => c.quant === q);
    if (!g.length) continue;
    s += `<text x="${xs(q)}" y="${H - B + 18}" font-size="11" fill="${C.ink}" text-anchor="middle">${q}</text>`;
    s += `<text x="${xs(q)}" y="${H - B + 34}" font-size="11" fill="${C.ink2}" text-anchor="middle">${g.filter((c: any) => c.correct).length}/${g.length}</text>`;
    g.forEach((c: any, k: number) => { s += `<circle cx="${(xs(q) + (k - (g.length - 1) / 2) * 6).toFixed(1)}" cy="${y(c.dist).toFixed(1)}" r="4" fill="${C.rel}" stroke="${C.bg}" stroke-width="1"/>`; });
  }
  // sibling distances (documented base -> Instruct) for scale
  for (const [child, label] of [['Qwen/Qwen2.5-0.5B-Instruct', 'Qwen2.5-0.5B base vs Instruct'], ['Qwen/Qwen2.5-1.5B-Instruct', 'Qwen2.5-1.5B base vs Instruct']]) {
    const p = acc.relatedPairs.find((x: any) => x.a === child);
    if (!p) continue;
    const yy = y(1 - p.cos);
    s += `<line x1="${L}" x2="${W - R}" y1="${yy}" y2="${yy}" stroke="${C.null}" stroke-dasharray="5 4"/><text x="${W - R - 4}" y="${yy - 5}" font-size="11" fill="${C.ink}" text-anchor="end">${label} (${(1 - p.cos).toExponential(1)})</text>`;
  }
  s += `<text x="${xs('F16')}" y="${y(1e-7) - 10}" font-size="10" fill="${C.ink2}" text-anchor="middle">exactly 0</text>`;
  s += `</svg>`;
  await writeFile(new URL('../assets/siblings.svg', import.meta.url), s);
}
console.log('charts written');
