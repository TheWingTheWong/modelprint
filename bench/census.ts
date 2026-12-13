// Census: weight-level lineage of the frozen top-downloaded Hub repos vs their declared base_model.
//   node bench/census.ts fetch    fingerprint every repo + every declared base (resumable, cached)
//   node bench/census.ts report   verdicts -> bench/results/census.csv, census.jsonl, census-summary.json
import { readFile, writeFile, mkdir, appendFile } from 'node:fs/promises';
import { cachedFingerprint, type CachedFp } from '../src/cache.ts';
import { repoInfo } from '../src/hf.ts';
import { compare } from '../src/fingerprint.ts';
import { identify, expectedNoise, sameCheckpoint, type Ref } from '../src/match.ts';
import { parseDb, serializeDb, type RefEntry } from '../src/refs.ts';
import { RELATED_COS, EXACT_FACTOR } from '../src/thresholds.ts';

const input = JSON.parse(await readFile(new URL('./census-input.json', import.meta.url), 'utf8'));
const RES = new URL('./results/', import.meta.url);
await mkdir(RES, { recursive: true });
const LOG = new URL('census-fetch.log', RES);
const mode = process.argv[2] ?? 'report';

type Decl = { relation: string; id: string };
const declOf = (r: any): Decl[] => {
  const m = new Map<string, string>();
  for (const t of r.declared as string[]) {
    const x = t.match(/^base_model:(?:(finetune|quantized|merge|adapter):)?(.+)$/);
    if (x && (!m.has(x[2]) || m.get(x[2]) === 'base')) m.set(x[2], x[1] ?? 'base');
  }
  return [...m].map(([id, relation]) => ({ id, relation }));
};

/** Gated vendors: read an ungated mirror whose LFS sha256s equal the original's. */
const MIRROR_ORGS = ['unsloth', 'NousResearch', 'mlx-community'];
const mirrorCache = new Map<string, { id: string; verified: boolean } | null>();
async function mirrorFor(id: string): Promise<{ id: string; verified: boolean } | null> {
  if (mirrorCache.has(id)) return mirrorCache.get(id)!;
  let found: { id: string; verified: boolean } | null = null;
  try {
    const orig = await repoInfo(id);
    const sha = (s: { rfilename: string; lfs?: { sha256: string } }[]) => new Map(s.filter((x) => x.rfilename.endsWith('.safetensors') && x.lfs).map((x) => [x.rfilename, x.lfs!.sha256]));
    const o = sha(orig.siblings);
    for (const org of MIRROR_ORGS.slice(0, 2)) {
      const mid = `${org}/${id.split('/')[1]}`;
      try {
        const mi = await repoInfo(mid);
        if (mi.gated) continue;
        const m = sha(mi.siblings);
        const verified = o.size > 0 && o.size === m.size && [...o].every(([f, h]) => m.get(f) === h);
        found = { id: mid, verified };
        if (verified) break;
      } catch {}
    }
  } catch {}
  mirrorCache.set(id, found);
  return found;
}

async function fpWithMirror(id: string): Promise<CachedFp & { mirror?: { id: string; verified: boolean } }> {
  const r = await cachedFingerprint(id);
  if (r.fp || !/HTTP 40[13]|gated/i.test(r.error ?? '')) return r;
  const m = await mirrorFor(id);
  if (!m || !m.verified) return { ...r, error: `${r.error}; no verified ungated mirror` };
  return { ...(await cachedFingerprint(m.id)), mirror: m };
}

async function pool<T>(items: T[], n: number, fn: (t: T, i: number) => Promise<void>) {
  let i = 0;
  await Promise.all(Array.from({ length: n }, async () => { while (i < items.length) { const k = i++; await fn(items[k], k); } }));
}

if (mode === 'fetch') {
  const rev = process.env.REVERSE === '1';
  const repos = rev ? [...input.repos].reverse() : (input.repos as any[]);
  const bases = [...new Set((input.repos as any[]).flatMap((r) => declOf(r).map((d) => d.id)))];
  if (rev) bases.reverse();
  const t0 = Date.now();
  let done = 0;
  const tick = async (what: string, r: CachedFp) => {
    done++;
    if (done % 25 === 0) await appendFile(LOG, `${new Date().toISOString()} ${done} ${what} ${((Date.now() - t0) / 60000).toFixed(1)} min\n`);
    if (r.error && /HTTP (429|5\d\d)/.test(r.error)) await new Promise((s) => setTimeout(s, 5000));
  };
  await pool(repos, 4, async (r) => tick('repo', await cachedFingerprint(r.id)));
  await pool(bases, 4, async (b) => tick('base', await fpWithMirror(b)));
  await appendFile(LOG, `${new Date().toISOString()} fetch complete: ${repos.length} repos, ${bases.length} declared bases\n`);
}

if (mode === 'report' || (mode === 'fetch' && process.env.REVERSE !== '1')) {
  const repos = input.repos as any[];
  const db = parseDb(await readFile(new URL('../data/refs.json', import.meta.url), 'utf8'));
  const fps = new Map<string, CachedFp & { mirror?: { id: string; verified: boolean } }>();
  await pool(repos, 8, async (r) => { fps.set(r.id, await cachedFingerprint(r.id)); });
  const bases = [...new Set(repos.flatMap((r) => declOf(r).map((d) => d.id)))];
  await pool(bases, 8, async (b) => { if (!fps.has(b)) fps.set(b, await fpWithMirror(b)); });
  // reference pool: curated refs + every fingerprinted repo and base
  const poolRefs = new Map<string, Ref>();
  for (const r of db.refs) poolRefs.set(r.id, r);
  for (const [id, f] of fps) if (f.fp) poolRefs.set(id, { id, sha: f.sha, file: f.file, fp: f.fp });
  const refIds = new Set(db.refs.map((r) => r.id));
  const rows: any[] = [];
  for (const r of repos) {
    const f = fps.get(r.id)!;
    const decl = declOf(r);
    const primary = decl.find((d) => d.relation !== 'base') ?? decl[0];
    const row: any = { id: r.id, sha: f.sha, kind: r.kind, downloads: r.downloads, file: f.file, quant: f.quant, declared: primary ? `${primary.relation}:${primary.id}` : '', bytesRead: f.fp?.bytesRead ?? 0 };
    rows.push(row);
    if (!f.fp) {
      row.category = f.kind === 'adapter' ? 'adapter-only' : 'unsupported';
      row.note = f.error ?? f.kind;
      const e = row.note as string;
      row.reason = /HTTP 40[13]/.test(e) ? 'gated or private' : /dtype (U8|U32|I32|I8)/.test(e) ? 'int-packed weights (GPTQ/AWQ/bitsandbytes)'
        : /no recognizable|no probe/.test(e) ? 'no text-decoder layers (audio/image/ASR model or unknown architecture)' : /mixture-of-experts/.test(e) ? 'MoE without recognizable attention/shared-expert tensors'
        : /no weight files|\.bin|\.pt/.test(e) ? 'no readable weight files' : /quant type/.test(e) ? 'unsupported GGML type' : 'other';
      continue;
    }
    const others = [...poolRefs.values()].filter((p) => p.id !== r.id && p.fp.sig === f.fp!.sig);
    const v = identify(f.fp, others);
    row.match = v.best ? `${v.best.ref.id}@${v.best.ref.sha.slice(0, 7)}` : '';
    row.matchStatus = v.status;
    row.matchCos = v.best?.cos;
    row.z = Number.isFinite(v.z) ? +v.z.toFixed(1) : '';
    if (refIds.has(r.id)) { row.category = 'reference'; continue; }
    if (!primary) {
      if (v.status === 'exact' || v.status === 'ambiguous') row.category = 'undeclared-copy';
      else if (v.status === 'derived' || v.status === 'merge') row.category = 'undeclared-derivative';
      else if (v.status === 'unrelated') row.category = 'original-or-unreferenced';
      else row.category = 'no-comparable-reference';
      continue;
    }
    const b = fps.get(primary.id);
    if (!b?.fp) { row.category = 'unverifiable'; row.note = `declared base: ${b?.error ?? 'not fetched'}`; continue; }
    row.declaredSha = b.sha; if (b.mirror) row.note = `base read from verified mirror ${b.mirror.id}`;
    const c = compare(f.fp, b.fp);
    if (!c.comparable) { row.category = 'shape-differs'; continue; }
    row.cosDeclared = +c.median.toFixed(5);
    const noise = expectedNoise(f.fp);
    const exactToDecl = 1 - c.median <= EXACT_FACTOR * noise;
    const exactOther = (v.status === 'exact' || v.status === 'ambiguous') && v.best && !sameCheckpoint(v.best.ref.fp, b.fp);
    if (c.median < RELATED_COS) row.category = 'family-mismatch';
    else if (primary.relation === 'quantized') row.category = exactToDecl ? 'confirmed' : exactOther ? 'checkpoint-differs' : 'modified';
    else row.category = exactToDecl ? 'identical-to-declared' : exactOther ? 'checkpoint-differs' : 'confirmed';
    row.group = primary.relation === 'quantized' ? 'repack' : 'fine-tune';
  }
  // re-check every flagged row with the disjoint probe set B
  const FLAG = new Set(['family-mismatch', 'checkpoint-differs', 'modified', 'identical-to-declared', 'undeclared-copy', 'undeclared-derivative']);
  await pool(rows.filter((x) => FLAG.has(x.category)), 4, async (row) => {
    const other = row.category.startsWith('undeclared') ? row.match.split('@')[0] : row.declared.split(':').slice(1).join(':');
    const otherId = fps.get(other)?.mirror?.id ?? other;
    const [a, b] = await Promise.all([cachedFingerprint(row.id, 'B'), cachedFingerprint(otherId, 'B')]);
    if (a.fp && b.fp) { const c = compare(a.fp, b.fp); row.recheckCos = c.comparable ? +c.median.toFixed(5) : 'n/a'; }
  });
  const cols = ['id', 'sha', 'kind', 'downloads', 'file', 'quant', 'declared', 'declaredSha', 'category', 'reason', 'group', 'cosDeclared', 'recheckCos', 'match', 'matchStatus', 'matchCos', 'z', 'bytesRead', 'note'];
  const esc = (v: unknown) => { const s = v === undefined ? '' : String(typeof v === 'number' && !Number.isInteger(v) ? +v.toFixed(5) : v); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
  await writeFile(new URL('census.csv', RES), [cols.join(','), ...rows.map((x) => cols.map((c) => esc(x[c])).join(','))].join('\n') + '\n');
  const count = (pred: (x: any) => boolean) => rows.filter(pred).length;
  const cats = [...new Set(rows.map((x) => x.category))];
  const summary = {
    input: { created: input.created, repos: repos.length },
    categories: Object.fromEntries(cats.map((c) => [c, count((x) => x.category === c)])),
    byGroup: Object.fromEntries(['repack', 'fine-tune'].map((g) => [g, Object.fromEntries(cats.map((c) => [c, count((x) => x.group === g && x.category === c)]).filter(([, n]) => n))])),
    unsupportedReasons: Object.fromEntries([...new Set(rows.filter((x) => x.reason).map((x) => x.reason))].map((r) => [r, count((x) => x.reason === r)])),
    medianMB: (() => { const b = rows.filter((x) => x.bytesRead).map((x) => x.bytesRead / 1e6).sort((a, b) => a - b); return { p10: b[Math.floor(b.length * 0.1)], p50: b[b.length >> 1], p90: b[Math.floor(b.length * 0.9)], max: b[b.length - 1] }; })(),
    declaredBaseCoverage: { declared: count((x) => x.declared), baseFingerprinted: count((x) => x.declared && x.category !== 'unverifiable') },
  };
  await writeFile(new URL('census-summary.json', RES), JSON.stringify(summary, null, 1));
  // reference pool for the browser: every fingerprinted declared base and every repo without a declared base
  const webRefs: RefEntry[] = [];
  const seenRef = new Set<string>();
  for (const id of [...bases, ...repos.filter((r) => !declOf(r).length).map((r) => r.id)]) {
    const f = fps.get(id);
    if (!f?.fp || seenRef.has(id)) continue;
    seenRef.add(id);
    webRefs.push({ id: f.mirror ? id : f.id, sha: f.sha, file: f.file, fp: f.fp, ...(f.mirror ? { mirrorOf: id, mirrorVerified: f.mirror.verified } : {}) });
  }
  await writeFile(new URL('../data/refs-census.json', import.meta.url), serializeDb(webRefs));
  console.log(JSON.stringify(summary, null, 1));
}
