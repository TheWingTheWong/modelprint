// Shard the reference pool by shape signature for the browser: web/refs/index.json + one file per shape.
import { readFile, writeFile, mkdir, rm } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { parseDb, serializeDb, type RefEntry } from '../src/refs.ts';
import { normSig } from '../src/fingerprint.ts';

const db = parseDb(await readFile(new URL('../data/refs.json', import.meta.url), 'utf8'));
try {
  const extra = parseDb(await readFile(new URL('../data/refs-census.json', import.meta.url), 'utf8'));
  const have = new Set(db.refs.map((r) => r.id));
  for (const r of extra.refs) if (!have.has(r.id)) { db.refs.push(r); have.add(r.id); }
} catch {}
const dir = new URL('../web/refs/', import.meta.url);
await rm(dir, { recursive: true, force: true });
await mkdir(dir, { recursive: true });
const by = new Map<string, RefEntry[]>();
for (const r of db.refs) { const k = normSig(r.fp.sig); const a = by.get(k) ?? []; a.push(r); by.set(k, a); }
const sigs: Record<string, string> = {};
for (const [sig, refs] of by) {
  const f = createHash('sha1').update(sig).digest('hex').slice(0, 12) + '.json';
  sigs[sig] = f;
  await writeFile(new URL(f, dir), serializeDb(refs));
}
await writeFile(new URL('index.json', dir), JSON.stringify({ count: db.refs.length, sigs }));
console.log(`${db.refs.length} refs in ${by.size} shape shards`);
