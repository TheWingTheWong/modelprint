#!/usr/bin/env node
// modelprint command line.
import { openRepo, parseRef } from './src/hf.ts';
import { fileSource } from './src/source.ts';
import { openFile } from './src/model.ts';
import { fingerprint, compare, type Fingerprint } from './src/fingerprint.ts';
import { identify } from './src/match.ts';
import { parseDb } from './src/refs.ts';
import { describe } from './src/report.ts';
import { readFile } from 'node:fs/promises';

async function fpOf(ref: string): Promise<{ label: string; fp: Fingerprint }> {
  if (/^(\.|\/)/.test(ref) || ref.endsWith('.gguf') && !ref.includes('/') ) {
    const m = await openFile(await fileSource(ref));
    return { label: ref, fp: await fingerprint(m) };
  }
  const { id, rev, file } = parseRef(ref);
  const r = await openRepo(id, rev, { token: process.env.HF_TOKEN }, file);
  if (!r.model) throw new Error(`${id}: ${r.pick.kind === 'none' ? r.pick.reason : r.pick.kind}`);
  const fp = await fingerprint(r.model);
  return { label: `${r.info.id}@${r.info.sha.slice(0, 7)}${r.pick.kind === 'gguf' ? ` [${r.pick.files[0]}]` : ''}`, fp };
}

async function main() {
  const [cmd, ...args] = process.argv.slice(2);
  if (cmd === 'compare' && args.length >= 2) {
    const fps = await Promise.all(args.map(fpOf));
    for (const f of fps) console.log(`${f.label}  sig=${f.fp.sig}  read=${(f.fp.bytesRead / 1e6).toFixed(2)} MB`);
    for (let i = 0; i < fps.length; i++)
      for (let j = i + 1; j < fps.length; j++) {
        const c = compare(fps[i].fp, fps[j].fp);
        console.log(`${fps[i].label}  vs  ${fps[j].label}:  ${c.comparable ? `median cos ${c.median.toFixed(4)}  min ${c.min.toFixed(4)}  [${c.perSlice.map((p) => p.cos.toFixed(3)).join(' ')}]` : 'not comparable (different shapes)'}`);
      }
    return;
  }
  if (cmd === 'id' && args.length >= 1) {
    const ri = args.indexOf('--refs');
    const dbPath = ri >= 0 ? args.splice(ri, 2)[1] : new URL('./data/refs.json', import.meta.url);
    const db = parseDb(await readFile(dbPath, 'utf8'));
    for (const ref of args) {
      const { label, fp } = await fpOf(ref);
      const v = identify(fp, db.refs.filter((r) => !label.startsWith(`${r.id}@`)));
      console.log(`\n${label}  [${fp.format}${fp.fileType ? ' ' + fp.fileType : ''}, ${(fp.bytesRead / 1e6).toFixed(1)} MB read]`);
      console.log(`  verdict: ${v.status}`);
      for (const l of describe(v)) console.log(`  ${l}`);
    }
    return;
  }
  console.log('usage: modelprint id <ref|file> [...] [--refs refs.json]\n       modelprint compare <ref> <ref> [...]');
  process.exit(2);
}
main().catch((e) => { console.error(String(e?.stack ?? e)); process.exit(1); });
