// Build data/refs.json from bench/refs-list.json (+ any extra ids on the command line).
// Each reference is pinned to the commit SHA that was read.
import { readFile, writeFile } from 'node:fs/promises';
import { cachedFingerprint } from '../src/cache.ts';
import { serializeDb, type RefEntry } from '../src/refs.ts';

const list: { id: string; mirrorOf?: string }[] = JSON.parse(await readFile(new URL('./refs-list.json', import.meta.url), 'utf8'));
for (const id of process.argv.slice(2)) list.push({ id });
const out: RefEntry[] = [];
const seen = new Set<string>();
for (let i = 0; i < list.length; i += 6) {
  const batch = list.slice(i, i + 6).filter((e) => !seen.has(e.id));
  batch.forEach((e) => seen.add(e.id));
  const res = await Promise.all(batch.map((e) => cachedFingerprint(e.id).then((r) => ({ e, r }))));
  for (const { e, r } of res) {
    if (!r.fp) { console.log(`skip ${e.id}: ${r.error}`); continue; }
    out.push({ id: r.id, sha: r.sha, file: r.file, fp: r.fp, ...(e.mirrorOf ? { mirrorOf: e.mirrorOf } : {}) });
  }
  process.stdout.write(`\r${Math.min(i + 6, list.length)}/${list.length}`);
}
await writeFile(new URL('../data/refs.json', import.meta.url), serializeDb(out));
console.log(`\nwrote ${out.length} references`);
