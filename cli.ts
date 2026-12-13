#!/usr/bin/env node
// modelprint command line.
import { openRepo, parseRef } from './src/hf.ts';
import { fileSource } from './src/source.ts';
import { openFile } from './src/model.ts';
import { fingerprint, compare, normSig, type Fingerprint } from './src/fingerprint.ts';
import { identify } from './src/match.ts';
import { deepCompare } from './src/deep.ts';
import { QUANT_NOISE, EXACT_FACTOR } from './src/thresholds.ts';
import type { Model } from './src/model.ts';
import { parseDb } from './src/refs.ts';
import { describe } from './src/report.ts';
import { readFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';

async function modelOf(ref: string): Promise<{ label: string; m: Model }> {
  if (existsSync(ref)) return { label: ref, m: await openFile(await fileSource(ref)) };
  const { id, rev, file } = parseRef(ref);
  const r = await openRepo(id, rev, { token: process.env.HF_TOKEN }, file);
  if (!r.model) throw new Error(`${id}: no readable weights`);
  return { label: `${r.info.id}@${r.info.sha.slice(0, 7)}${r.pick.kind === 'gguf' ? ` [${r.pick.files[0]}]` : ''}`, m: r.model };
}

async function fpOf(ref: string): Promise<{ label: string; fp: Fingerprint }> {
  if (existsSync(ref)) {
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
  if (cmd === 'deep' && args.length === 2) {
    const [a, b] = await Promise.all(args.map(modelOf));
    const d = await deepCompare(a.m, b.m);
    const bound = (s: [string, string]) => EXACT_FACTOR * Math.max(QUANT_NOISE[s[0]] ?? 6e-2, QUANT_NOISE[s[1]] ?? 6e-2);
    const over = d.filter((x) => x.dist > bound(x.storage));
    const mb = (a.m.sources.concat(b.m.sources)).reduce((s, x) => s + x.bytesRead, 0) / 1e6;
    console.log(`${a.label}\n${b.label}\n${d.length} layer slices compared (${mb.toFixed(1)} MB read); max distance ${Math.max(...d.map((x) => x.dist)).toExponential(2)}`);
    console.log(over.length ? `DIFFERENT in ${over.length} slices: ${over.slice(0, 12).map((x) => `L${x.layer}.${x.role} ${x.dist.toExponential(1)}`).join(', ')}` : `identical within quantization noise in every layer`);
    return;
  }
  if (cmd === 'id' && args.length >= 1) {
    const ri = args.indexOf('--refs');
    const dbPath = ri >= 0 ? args.splice(ri, 2)[1] : new URL('./data/refs.json', import.meta.url);
    const db = parseDb(await readFile(dbPath, 'utf8'));
    const index = ri >= 0 ? undefined : JSON.parse(await readFile(new URL('./web/refs/index.json', import.meta.url), 'utf8').catch(() => '{"sigs":{}}'));
    for (const ref of args) {
      const { label, fp } = await fpOf(ref);
      // curated references + the census reference shard for this shape (same data the web page uses)
      const refs = [...db.refs];
      const shard = index?.sigs[normSig(fp.sig)];
      if (shard) for (const r of parseDb(await readFile(new URL(`./web/refs/${shard}`, import.meta.url), 'utf8')).refs) if (!refs.some((x) => x.id === r.id)) refs.push(r);
      const v = identify(fp, refs.filter((r) => !label.startsWith(`${r.id}@`)));
      console.log(`\n${label}  [${fp.format}${fp.fileType ? ' ' + fp.fileType : ''}, ${(fp.bytesRead / 1e6).toFixed(1)} MB read]`);
      console.log(`  verdict: ${v.status}`);
      for (const l of describe(v)) console.log(`  ${l}`);
    }
    return;
  }
  console.log('usage: modelprint id <ref|file> [...] [--refs refs.json]\n       modelprint compare <ref> <ref> [...]\n       modelprint deep <ref> <ref>      (every layer, backs "identical" claims)');
  process.exit(2);
}
main().catch((e) => { console.error(String(e?.stack ?? e)); process.exit(1); });
