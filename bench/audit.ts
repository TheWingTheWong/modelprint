// Deep-verify every census "identical" claim worth reporting: all layers' o/down rows, not six probes.
// Writes bench/results/audit.csv. Input: bench/results/census.csv.
import { readFile, writeFile } from 'node:fs/promises';
import { openRepo } from '../src/hf.ts';
import { deepCompare } from '../src/deep.ts';
import { QUANT_NOISE, EXACT_FACTOR } from '../src/thresholds.ts';

const csv = await readFile(new URL('./results/census.csv', import.meta.url), 'utf8');
const [head, ...lines] = csv.trim().split('\n');
const cols = head.split(',');
const parse = (l: string) => { const out: string[] = []; let cur = '', q = false; for (const ch of l) { if (ch === '"') q = !q; else if (ch === ',' && !q) { out.push(cur); cur = ''; } else cur += ch; } out.push(cur); return Object.fromEntries(cols.map((c, i) => [c, out[i] ?? ''])); };
const rows = lines.map(parse);
const stem = (id: string) => id.split('/')[1].toLowerCase().replace(/[-_.](gguf|mlx|awq|gptq|fp8|bf16|f16|q\d\w*|i1|imatrix|\d+bit)\b/g, '').replace(/[^a-z0-9]/g, '');
const cands: { id: string; other: string; kind: string; downloads: number }[] = [];
for (const r of rows) {
  if (/tiny-random|test-model|models-moved|-test\b|_test/i.test(r.id + ' ' + r.match + ' ' + r.declared)) continue; // test fixtures and placeholders
  const dl = Number(r.downloads) || 0;
  if (r.category === 'identical-to-declared') cands.push({ id: r.id, other: r.declared.split(':').slice(1).join(':'), kind: 'identical-to-declared', downloads: dl });
  else if (r.category === 'identical-to-other-upload') cands.push({ id: r.id, other: r.identicalTo.split('@')[0], kind: 'identical-to-other-upload', downloads: dl });
  else if (r.category === 'matches-another-upload' && r.match) {
    const m = r.match.split('@')[0];
    if (m.split('/')[0] !== r.id.split('/')[0] && stem(m) !== stem(r.id)) cands.push({ id: r.id, other: m, kind: 'matches another upload (different name)', downloads: dl });
  }
}
cands.sort((a, b) => b.downloads - a.downloads);
{ // one entry per unordered pair
  const seen = new Set<string>();
  for (let i = cands.length - 1; i >= 0; i--) { const k = [cands[i].id, cands[i].other].sort().join('|'); if (seen.has(k)) cands.splice(i, 1); else seen.add(k); }
  cands.sort((a, b) => b.downloads - a.downloads);
}
const N = Number(process.argv[2] ?? 40);
const out: string[] = ['id,other,kind,downloads,slices,maxDist,verdict,coverage,mb,fileA,fileB'];
for (const c of cands.slice(0, N)) {
  try {
    const [a, b] = await Promise.all([openRepo(c.id), openRepo(c.other)]);
    if (!a.model || !b.model) throw new Error('no model');
    const d = await deepCompare(a.model, b.model, 4);
    const bound = (s: [string, string]) => EXACT_FACTOR * Math.max(QUANT_NOISE[s[0]] ?? 6e-2, QUANT_NOISE[s[1]] ?? 6e-2);
    const over = d.filter((x) => x.dist > bound(x.storage)).length;
    const mb = [...a.model.sources, ...b.model.sources].reduce((s, x) => s + x.bytesRead, 0) / 1e6;
    const fa = 'files' in a.pick ? a.pick.files[0] : '', fb = 'files' in b.pick ? b.pick.files[0] : '';
    const maxD = Math.max(...d.map((x) => x.dist));
    const verdict = !d.length ? 'nothing-comparable' : over ? `differs-in-${over}` : maxD < 1e-9 ? 'bit-identical-all-layers' : 'within-noise-all-layers';
    const coverage = d.some((x) => x.role.startsWith('down')) ? 'attention+mlp' : 'attention-only';
    out.push([c.id, c.other, c.kind, c.downloads, d.length, maxD.toExponential(2), verdict, coverage, mb.toFixed(1), fa, fb].join(','));
    console.log(out[out.length - 1]);
  } catch (e) { out.push([c.id, c.other, c.kind, c.downloads, 0, '', `error: ${String(e).slice(0, 60).replace(/,/g, ';')}`, '', 0, '', ''].join(',')); }
  await writeFile(new URL('./results/audit.csv', import.meta.url), out.join('\n') + '\n');
}
console.log(`audited ${Math.min(N, cands.length)} of ${cands.length} candidates`);
