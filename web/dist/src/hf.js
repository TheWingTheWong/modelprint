// Hugging Face Hub resolution: repo metadata, file choice, declared lineage, range-readable URLs.

import { HttpSource,                                   } from './source.js';
import { parseSafetensors } from './safetensors.js';
import { parseGguf } from './gguf.js';
import { fromGguf, fromSafetensors, fromTorch,                             } from './model.js';
import { parseTorchZip } from './torchzip.js';

export const HUB = 'https://huggingface.co';

                                                                                                     
                           
             
              
                          
                 
                     
                 
                     
                      
                                               
 

                                                                  

function headers(o            )                         {
  return o.token ? { Authorization: `Bearer ${o.token}` } : {};
}

export async function repoInfo(id        , rev = 'main', o             = {})                    {
  const f = o.fetchImpl ?? fetch;
  const url = `${HUB}/api/models/${id}/revision/${encodeURIComponent(rev)}?blobs=true`;
  let res                      ;
  for (let a = 0; a < 5; a++) {
    res = await f(url, { headers: headers(o) });
    if (res.status !== 429 && res.status < 500) break;
    await new Promise((r) => setTimeout(r, 2000 * 2 ** a));
  }
  if (!res || !res.ok) throw new Error(`HF API ${res?.status} for ${id}@${rev}`);
  const j = await res.json();
  const declared                                     = [];
  for (const t of (j.tags ?? [])            ) {
    const m = t.match(/^base_model:(?:(finetune|quantized|merge|adapter):)?(.+)$/);
    if (m) declared.push({ relation: m[1] ?? 'base', id: m[2] });
  }
  // keep the most specific relation per base id
  const byId = new Map                ();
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

export function fileUrl(id        , sha        , file        )         {
  return `${HUB}/${id}/resolve/${sha}/${file.split('/').map(encodeURIComponent).join('/')}`;
}

const GGUF_PREF = ['F16', 'BF16', 'Q8_0', 'Q6_K', 'Q5_K_M', 'Q5_K_S', 'Q5_K', 'Q4_K_M', 'Q4_K_S', 'Q4_K', 'Q5_0', 'Q5_1', 'Q4_0', 'Q4_1', 'Q3_K_L', 'Q3_K_M', 'Q3_K_S', 'Q3_K', 'Q2_K', 'IQ4_NL', 'IQ4_XS'];

function ggufRank(name        )         {
  const u = name.toUpperCase().replace(/[-.]/g, '_');
  for (let i = 0; i < GGUF_PREF.length; i++) if (new RegExp(`(^|_)${GGUF_PREF[i]}(_|$)`).test(u.replace(/_GGUF$/, ''))) return i;
  return 99;
}

                  
                                                    
                                            
                                      
                       
                                     

export function pickFiles(siblings           )       {
  const names = siblings.map((s) => s.rfilename);
  const ggufs = names.filter((n) => n.endsWith('.gguf') && !/mmproj|imatrix|vision|draft/i.test(n));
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
    const stems = new Map                  ();
    for (const g of ggufs) {
      const stem = g.replace(/-\d{5}-of-\d{5}\.gguf$/, '.gguf');
      if (!stems.has(stem)) stems.set(stem, []);
      stems.get(stem) .push(g);
    }
    const best = [...stems.keys()].sort((a, b) => ggufRank(a) - ggufRank(b) || a.localeCompare(b))[0];
    const r = ggufRank(best);
    return { kind: 'gguf', files: stems.get(best) .sort(), quant: r < 99 ? GGUF_PREF[r] : 'unknown' };
  }
  if (names.includes('adapter_model.bin')) return { kind: 'adapter' };
  const bins = names.filter((n) => /^pytorch_model(-\d{5}-of-\d{5})?\.bin$/.test(n));
  if (bins.length) return { kind: 'torch', files: bins.sort() };
  if (names.some((n) => n.endsWith('.bin') || n.endsWith('.pt'))) return { kind: 'none', reason: 'unrecognized .bin/.pt layout' };
  return { kind: 'none', reason: 'no weight files' };
}

async function pool      (items     , n        , fn                      )               {
  const out      = new Array(items.length);
  let i = 0;
  await Promise.all(Array.from({ length: Math.min(n, items.length) }, async () => {
    while (i < items.length) { const k = i++; out[k] = await fn(items[k]); }
  }));
  return out;
}

                                                                                         

/** Resolve a repo (optionally pinned) and open its preferred weight file(s) for range reads. */
export async function openRepo(id        , rev = 'main', o             = {}, file         )                      {
  const info = await repoInfo(id, rev, o);
  const pick       = file
    ? file.endsWith('.gguf') ? { kind: 'gguf', files: [file], quant: 'given' } : { kind: 'safetensors', files: [file] }
    : pickFiles(info.siblings);
  if (pick.kind === 'adapter' || pick.kind === 'none') return { info, pick, urls: [] };
  const urls = pick.files.map((f) => fileUrl(info.id, info.sha, f));
  const srcs               = urls.map((u) => new HttpSource(u, { ...o, headers: headers(o) }));
  let model       ;
  if (pick.kind === 'gguf') {
    const parsed = await pool(srcs, 4, parseGguf);
    const ms = await Promise.all(parsed.map(fromGguf));
    model = ms[0];
    for (const m of ms.slice(1)) for (const [k, v] of m.tensors) model.tensors.set(k, v              );
    model.sources = srcs;
    if (ms.length > 1) { delete model.unsupported; model.nLayers = Math.max(...ms.map((m) => m.nLayers)); if (!model.tensors.size) model.unsupported = ms[0].unsupported; }
  } else if (pick.kind === 'torch') {
    const sizes = pick.files.map((f) => { const s = info.siblings.find((x) => x.rfilename === f); return s?.lfs?.size ?? s?.size; });
    model = await fromTorch(await pool(srcs.map((s, i) => [s, sizes[i]]         ), 4, ([s, n]) => parseTorchZip(s, n)));
  } else {
    model = await fromSafetensors(await pool(srcs, 4, parseSafetensors));
  }
  return { info, pick, model, urls };
}

/** Parse "org/name", "org/name@rev", "org/name:file.gguf" or a full hf URL. */
export function parseRef(ref        )                                             {
  let s = ref.replace(/^https?:\/\/(huggingface\.co|hf\.co)\//, '');
  const m = s.match(/^([^/]+\/[^/@:]+)\/(?:resolve|blob)\/([^/]+)\/(.+)$/);
  if (m) return { id: m[1], rev: m[2], file: decodeURIComponent(m[3]) };
  let file                    ;
  const ci = s.indexOf(':');
  if (ci > 0) { file = s.slice(ci + 1); s = s.slice(0, ci); }
  const [id, rev] = s.split('@');
  return { id: id.replace(/\/tree\/.*$/, ''), rev: rev ?? 'main', file };
}
