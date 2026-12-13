// assets/families.svg: the 12 base checkpoints with the most census repos declaring them, and what the
// weights say about those repos.
import { readFile, writeFile } from 'node:fs/promises';
const csv = await readFile(new URL('./results/census.csv', import.meta.url), 'utf8');
const [h, ...ls] = csv.trim().split('\n');
const cols = h.split(',');
const rows = ls.map((l) => { const o: string[] = []; let c = '', q = false; for (const ch of l) { if (ch === '"') q = !q; else if (ch === ',' && !q) { o.push(c); c = ''; } else c += ch; } o.push(c); return Object.fromEntries(cols.map((k, i) => [k, o[i] ?? ''])); });
const SEG: [string, string, (r: any) => boolean][] = [
  ['plain conversion', '#2a78d6', (r) => r.category === 'confirmed' && r.group === 'repack'],
  ['fine-tuned or edited', '#1baf7a', (r) => (r.category === 'confirmed' && r.group === 'fine-tune') || r.category === 'modified'],
  ['within noise of base (probe level)', '#eda100', (r) => r.category === 'identical-to-declared' || r.category === 'identical-to-other-upload'],
  ['not checkable', '#c9c8c3', (r) => ['unsupported', 'unverifiable', 'shape-differs', 'family-mismatch', 'adapter-only'].includes(r.category)],
];
const by = new Map<string, any[]>();
for (const r of rows) { if (!r.declared) continue; const b = r.declared.split(':').slice(1).join(':'); if (!by.has(b)) by.set(b, []); by.get(b)!.push(r); }
const top = [...by].sort((a, b) => b[1].length - a[1].length).slice(0, 12);
const W = 900, L = 260, R = 60, T = 84, RH = 26, H = T + top.length * RH + 30;
const max = Math.max(...top.map(([, v]) => v.length));
const x = (n: number) => (n / max) * (W - L - R);
let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif"><rect width="${W}" height="${H}" fill="#fcfcfb"/>`;
s += `<text x="20" y="28" font-size="16" font-weight="600" fill="#0b0b0b">The 12 most-derived checkpoints in the census, checked by weights</text>`;
s += `<text x="20" y="46" font-size="12" fill="#52514e">census repos whose card declares each base; segments are what modelprint measured</text>`;
let lx = 20;
for (const [label, color] of SEG) { s += `<rect x="${lx}" y="58" width="10" height="10" rx="2" fill="${color}"/><text x="${lx + 14}" y="67" font-size="11" fill="#0b0b0b">${label}</text>`; lx += 24 + label.length * 6.1; }
top.forEach(([base, rs], i) => {
  const y = T + i * RH;
  s += `<text x="${L - 10}" y="${y + 15}" font-size="12" fill="#0b0b0b" text-anchor="end">${base.length > 38 ? base.slice(0, 37) + '…' : base}</text>`;
  let cx = L;
  for (const [, color, f] of SEG) { const n = rs.filter(f).length; if (!n) continue; s += `<rect x="${cx.toFixed(1)}" y="${y + 4}" width="${Math.max(1, x(n) - 2).toFixed(1)}" height="16" rx="3" fill="${color}"><title>${n}</title></rect>`; cx += x(n); }
  s += `<text x="${(cx + 6).toFixed(1)}" y="${y + 16}" font-size="11" fill="#52514e">${rs.length}</text>`;
});
s += `</svg>`;
await writeFile(new URL('../assets/families.svg', import.meta.url), s);
console.log(top.map(([b, v]) => `${b} ${v.length}`).join('\n'));
