// Hugging Face Hub resolution: repo metadata, file choice, declared lineage, range-readable URLs.

import { HttpSource, type ByteSource, type HttpOptions } from './source.ts';
import { parseSafetensors } from './safetensors.ts';
import { parseGguf } from './gguf.ts';
import { fromGguf, fromSafetensors, fromTorch, dropTrailing, type Model, type TensorView } from './model.ts';
import { parseTorchZip } from './torchzip.ts';

export const HUB = 'https://huggingface.co';

export interface Sibling { rfilename: string; size?: number; lfs?: { sha256: string; size: number } }
export interface RepoInfo {
  id: string;
  sha: string;
  gated: boolean | string;
  tags: string[];
  downloads?: number;
  likes?: number;
  createdAt?: string;
  siblings: Sibling[];
  declared: { relation: string; id: string }[];
}

export interface HubOptions extends HttpOptions { token?: string }

function headers(o: HubOptions): Record<string, string> {
  return o.token ? { Authorization: `Bearer ${o.token}` } : {};
}

export async function repoInfo(id: string, rev = 'main', o: HubOptions = {}): Promise<RepoInfo> {
  const f = o.fetchImpl ?? fetch;
  const url = `${HUB}/api/models/${id}/revision/${encodeURIComponent(rev)}?blobs=true`;
  let res: Response | undefined;
  for (let a = 0; a < 5; a++) {
    res = await f(url, { headers: headers(o) });
    if (res.status !== 429 && res.status < 500) break;
    await new Promise((r) => setTimeout(r, 2000 * 2 ** a));
  }
  if (!res || !res.ok) throw new Error(`HF API ${res?.status} for ${id}@${rev}`);
  const j = await res.json();
  const declared: { relation: string; id: string }[] = [];
  for (const t of (j.tags ?? []) as string[]) {
    const m = t.match(/^base_model:(?:(finetune|quantized|merge|adapter):)?(.+)$/);
    if (m) declared.push({ relation: m[1] ?? 'base', id: m[2] });
  }
  // keep the most specific relation per base id
  const byId = new Map<string, string>();
  for (const d of declared) if (!byId.has(d.id) || byId.get(d.id) === 'base') byId.set(d.id, d.relation);
  return {
    id: j.id ?? id,
    sha: j.sha,
    gated: j.gated ?? false,
    tags: j.tags ?? [],
    downloads: j.downloads,
    likes: j.likes,
    createdAt: j.createdAt,
    siblings: j.siblings ?? [],
    declared: [...byId].map(([id, relation]) => ({ id, relation })),
  };
}

export function fileUrl(id: string, sha: string, file: string): string {
  return `${HUB}/${id}/resolve/${sha}/${file.split('/').map(encodeURIComponent).join('/')}`;
}

const GGUF_PREF = ['F16', 'BF16', 'Q8_0', 'Q6_K', 'Q5_K_M', 'Q5_K_S', 'Q5_K', 'Q4_K_M', 'Q4_K_S', 'Q4_K', 'Q5_0', 'Q5_1', 'Q4_0', 'Q4_1', 'Q3_K_L', 'Q3_K_M', 'Q3_K_S', 'Q3_K', 'Q2_K', 'IQ4_NL', 'IQ4_XS'];

function ggufRank(name: string): number {
  const u = name.toUpperCase().replace(/[-.]/g, '_');
  for (let i = 0; i < GGUF_PREF.length; i++) if (new RegExp(`(^|_)${GGUF_PREF[i]}(_|$)`).test(u.replace(/_GGUF$/, ''))) return i;
  return 99;
}

/** GGUF files that are not the main language model of a repo. */
export const EXCLUDED_GGUF = /mmproj|imatrix|vision|draft|dflash|eagle|ngram|engram|mtp|unet|vae|clip|t5xxl|text_encoder|encoder/i;

export type Pick =
  | { kind: 'gguf'; files: string[]; quant: string; alternates?: string[][] }
  | { kind: 'safetensors'; files: string[] }
  | { kind: 'torch'; files: string[] }
  | { kind: 'adapter' }
  | { kind: 'none'; reason: string };

export function pickFiles(siblings: Sibling[]): Pick {
  const names = siblings.map((s) => s.rfilename);
  const ggufs = names.filter((n) => n.endsWith('.gguf') && !EXCLUDED_GGUF.test(n));
  const st = names.filter((n) => n.endsWith('.safetensors'));
  if (st.length && !ggufs.length) {
    if (names.includes('adapter_model.safetensors') && !st.some((n) => /^model/.test(n))) return { kind: 'adapter' };
    const main = st.filter((n) => !/adapter|consolidated|original\//.test(n) && !n.includes('/'));
    const use = main.length ? main : st.filter((n) => !/adapter/.test(n));
    if (!use.length) return { kind: 'none', reason: 'no weight files' };
    return { kind: 'safetensors', files: use.sort() };
  }
  if (ggufs.length) {
    // group split files (-00001-of-00003) by stem, rank stems by preferred quant
    const stems = new Map<string, string[]>();
    for (const g of ggufs) {
      const stem = g.replace(/-\d{5}-of-\d{5}\.gguf$/, '.gguf');
      if (!stems.has(stem)) stems.set(stem, []);
      stems.get(stem)!.push(g);
    }
    // prefer root-level files (or quant-named folders such as unsloth's BF16/), then the best quant
    const depth = (f: string) => (f.includes('/') && !/^(BF16|F16|Q\d|IQ\d|UD-)/i.test(f) ? 1 : 0);
    const best = [...stems.keys()].sort((a, b) => depth(a) - depth(b) || ggufRank(a) - ggufRank(b) || a.localeCompare(b))[0];
    const order = [...stems.keys()].sort((a, b) => depth(a) - depth(b) || ggufRank(a) - ggufRank(b) || a.localeCompare(b));
    const r = ggufRank(best);
    // alternates: the best file of every other "model" in the repo (sidecars such as per-layer embeddings,
    // drafts or encoders sometimes share the quant suffix), tried if the first has no decoder layers
    const alternates = order.slice(1).filter((st) => st.replace(/[-_.](BF16|F16|F32|Q\d\w*|IQ\d\w*)\.gguf$/i, '') !== best.replace(/[-_.](BF16|F16|F32|Q\d\w*|IQ\d\w*)\.gguf$/i, '')).slice(0, 2).map((st) => stems.get(st)!.sort());
    return { kind: 'gguf', files: stems.get(best)!.sort(), quant: r < 99 ? GGUF_PREF[r] : 'unknown', ...(alternates.length ? { alternates } : {}) };
  }
  if (names.includes('adapter_model.bin')) return { kind: 'adapter' };
  const bins = names.filter((n) => /^pytorch_model(-\d{5}-of-\d{5})?\.bin$/.test(n));
  if (bins.length) return { kind: 'torch', files: bins.sort() };
  if (names.some((n) => n.endsWith('.bin') || n.endsWith('.pt'))) return { kind: 'none', reason: 'unrecognized .bin/.pt layout' };
  return { kind: 'none', reason: 'no weight files' };
}

async function pool<T, R>(items: T[], n: number, fn: (t: T) => Promise<R>): Promise<R[]> {
  const out: R[] = new Array(items.length);
  let i = 0;
  await Promise.all(Array.from({ length: Math.min(n, items.length) }, async () => {
    while (i < items.length) { const k = i++; out[k] = await fn(items[k]); }
  }));
  return out;
}

export interface OpenedRepo { info: RepoInfo; pick: Pick; model?: Model; urls: string[] }

/** Resolve a repo (optionally pinned) and open its preferred weight file(s) for range reads. */
export async function openRepo(id: string, rev = 'main', o: HubOptions = {}, file?: string): Promise<OpenedRepo> {
  const info = await repoInfo(id, rev, o);
  const pick: Pick = file
    ? file.endsWith('.gguf') ? { kind: 'gguf', files: [file], quant: 'given' } : { kind: 'safetensors', files: [file] }
    : pickFiles(info.siblings);
  if (pick.kind === 'adapter' || pick.kind === 'none') return { info, pick, urls: [] };
  const urls = pick.files.map((f) => fileUrl(info.id, info.sha, f));
  const srcs: ByteSource[] = urls.map((u) => new HttpSource(u, { ...o, headers: headers(o) }));
  let model: Model;
  if (pick.kind === 'gguf') {
    for (const alt of [pick.files, ...(pick.alternates ?? [])]) {
      const parsed0 = await pool(alt.map((f) => new HttpSource(fileUrl(info.id, info.sha, f), { ...o, headers: headers(o) })), 4, parseGguf);
      const ms0 = await Promise.all(parsed0.map(fromGguf));
      if (ms0.some((m) => m.tensors.size)) { if (alt !== pick.files) { pick.files = alt; urls.splice(0, urls.length, ...alt.map((f) => fileUrl(info.id, info.sha, f))); srcs.splice(0, srcs.length, ...parsed0.map((p) => p.src)); } break; }
    }
    const parsed = await pool(srcs, 4, parseGguf);
    const ms = await Promise.all(parsed.map(fromGguf));
    model = ms[0];
    for (const m of ms.slice(1)) for (const [k, v] of m.tensors) model.tensors.set(k, v as TensorView);
    model.sources = srcs;
    if (ms.length > 1) {
      delete model.unsupported;
      model.nLayers = Math.max(...ms.map((m) => m.nLayers));
      const blocks = Number(parsed[0].kv.get(`${model.arch}.block_count`) ?? 0);
      if (model.nextn && blocks > model.nextn) dropTrailing(model, blocks - model.nextn);
      if (!model.tensors.size) model.unsupported = ms[0].unsupported;
    }
  } else if (pick.kind === 'torch') {
    const sizes = pick.files.map((f) => { const s = info.siblings.find((x) => x.rfilename === f); return s?.lfs?.size ?? s?.size; });
    model = await fromTorch(await pool(srcs.map((s, i) => [s, sizes[i]] as const), 4, ([s, n]) => parseTorchZip(s, n)));
  } else {
    model = await fromSafetensors(await pool(srcs, 4, parseSafetensors));
  }
  if (pick.kind !== 'gguf') await trimNextn(model, info, o);
  return { info, pick, model, urls };
}

/** HF checkpoints of models with multi-token prediction (GLM, DeepSeek) keep those blocks as extra
 *  trailing model.layers.N; config.json says how many. GGUF conversions drop/flag them the same way. */
async function trimNextn(model: Model, info: RepoInfo, o: HubOptions): Promise<void> {
  if (!info.siblings.some((s) => s.rfilename === 'config.json')) return;
  try {
    const f = o.fetchImpl ?? fetch;
    const res = await f(fileUrl(info.id, info.sha, 'config.json'), { headers: headers(o) });
    if (!res.ok) return;
    const cfg = await res.json();
    const c = cfg.text_config ?? cfg;
    const k = Number(c.num_nextn_predict_layers ?? c.num_mtp_layers ?? 0);
    const n = Number(c.num_hidden_layers ?? 0);
    if (k > 0 && n > 0 && model.nLayers > n) dropTrailing(model, n);
    else if (k > 0 && n > 0 && model.nLayers === n + k) dropTrailing(model, n);
  } catch {}
}

/** Parse "org/name", "org/name@rev", "org/name:file.gguf" or a full hf URL. */
export function parseRef(ref: string): { id: string; rev: string; file?: string } {
  let s = ref.replace(/^https?:\/\/(huggingface\.co|hf\.co)\//, '');
  const m = s.match(/^([^/]+\/[^/@:]+)\/(?:resolve|blob)\/([^/]+)\/(.+)$/);
  if (m) return { id: m[1], rev: m[2], file: decodeURIComponent(m[3]) };
  let file: string | undefined;
  const ci = s.indexOf(':');
  if (ci > 0) { file = s.slice(ci + 1); s = s.slice(0, ci); }
  const [id, rev] = s.split('@');
  return { id: id.replace(/\/tree\/.*$/, ''), rev: rev ?? 'main', file };
}
