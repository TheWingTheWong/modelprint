// Node-only fingerprint cache keyed by repo@sha[:file] and probe set.
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { openRepo, parseRef, EXCLUDED_GGUF, type OpenedRepo } from './hf.ts';
import { fingerprint, type Fingerprint, type ProbeSet } from './fingerprint.ts';
import { fromJSON, toJSON } from './fpio.ts';

const DIR = new URL('../.cache/fp/', import.meta.url);
const CACHE_V = 3; // bump to retry cached errors after adding format/architecture support

export interface CachedFp { ref: string; id: string; sha: string; file?: string; quant?: string; declared: { relation: string; id: string }[]; fp?: Fingerprint; error?: string; kind: string }

export async function cachedFingerprint(ref: string, set: ProbeSet = 'A', refresh = false): Promise<CachedFp> {
  const { id, rev, file } = parseRef(ref);
  await mkdir(DIR, { recursive: true });
  const key = `${id}@${rev}${file ? ':' + file : ''}#${set}`.replace(/[^\w.@#:-]/g, '_');
  const path = new URL(encodeURIComponent(key) + '.json', DIR);
  try {
    if (refresh) throw new Error('refresh requested');
    const j = JSON.parse(await readFile(path, 'utf8'));
    if (j.kind === 'gguf' && j.file && EXCLUDED_GGUF.test(j.file) && !file) throw new Error('stale: picked a non-main GGUF');
    if (j.error && (j.v ?? 1) < CACHE_V) throw new Error('stale error from an older version');
    if (j.kind === 'gguf' && (j.v ?? 1) < 3) throw new Error('stale: GGUF layer count now excludes nextn blocks');
    if (j.fp) j.fp = fromJSON(j.fp);
    return j;
  } catch {}
  let r: OpenedRepo | undefined;
  let out: CachedFp;
  try {
    r = await openRepo(id, rev, { token: process.env.HF_TOKEN }, file);
    const base = { ref, id: r.info.id, sha: r.info.sha, declared: r.info.declared, kind: r.pick.kind, file: 'files' in r.pick ? r.pick.files[0] : undefined, quant: r.pick.kind === 'gguf' ? r.pick.quant : undefined };
    if (!r.model) out = { ...base, error: r.pick.kind === 'none' ? r.pick.reason : r.pick.kind };
    else if (r.model.unsupported) out = { ...base, error: r.model.unsupported };
    else out = { ...base, fp: await fingerprint(r.model, set) };
  } catch (e) {
    out = { ref, id, sha: r?.info.sha ?? rev, declared: r?.info.declared ?? [], kind: 'error', error: String((e as Error).message ?? e) };
  }
  // only cache pinned-content results (errors that look transient are not cached)
  if (!(out.error && /(HTTP|API) (429|5\d\d)|fetch failed|ECONN|timeout/i.test(out.error)))
    await writeFile(path, JSON.stringify({ ...out, v: CACHE_V, fp: out.fp ? toJSON(out.fp) : undefined }));
  return out;
}
