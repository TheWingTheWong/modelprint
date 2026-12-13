// A format-independent view of a decoder-only transformer checkpoint: canonical per-layer
// tensor names ("L12.down", "L12.o", ...) mapped onto safetensors or GGUF storage.

                                              
import { parseSafetensors, readStRows,                            } from './safetensors.js';
import { parseGguf, readGgufRows,                                } from './gguf.js';
import { TYPE_NAME, isSupported, rowBytes } from './quant.js';
import { readTorchRows,                } from './torchzip.js';

                                                                                                      

                             
               
               
                                             
                                                     
                                                                                  
                                                       
 

                        
                                           
               
                  
                
                    
                                   
                        
                                                                                         
                 
                                                          
                       
 

const HF_ROLE                   = [
  [/^(mlp\.down_proj|mlp\.dense_4h_to_h|feed_forward\.w2|mlp\.fc2|ffn\.down_proj|mlp\.w2)\.weight$/, 'down'],
  [/^(self_attn\.o_proj|attention\.dense|attn\.out_proj|self_attn\.dense|attention\.wo|attn\.o_proj|self_attention\.dense)\.weight$/, 'o'],
  [/^(self_attn\.v_proj|attention\.wv|attn\.v_proj)\.weight$/, 'v'],
  [/^(self_attn\.q_proj|attention\.wq|attn\.q_proj)\.weight$/, 'q'],
  [/^(mlp\.up_proj|feed_forward\.w3|mlp\.w3)\.weight$/, 'up'],
  [/^(mlp\.gate_proj|feed_forward\.w1|mlp\.w1)\.weight$/, 'gate'],
  [/^mlp\.shared_experts?\.down_proj\.weight$/, 'down_sh'],
  [/^(mlp|block_sparse_moe)\.experts\.0\.(down_proj|w2)\.weight$/, 'down_e0'],
  [/^linear_attn\.out_proj\.weight$/, 'o_lin'],
];
const GG_ROLE                       = { ffn_down: 'down', attn_output: 'o', attn_v: 'v', attn_q: 'q', ffn_up: 'up', ffn_gate: 'gate', ffn_down_shexp: 'down_sh', ffn_down_exps: 'down_e0', ssm_out: 'o_lin', attn_output_b: 'o_b' };
const SKIP = /(vision|visual|audio|mm_projector|multi_modal|image|encoder\.|mtp|nextn|draft|dflash|eagle)/i;

const LAYER_RE = /^(.*?)(?:^|\.)?(?:layers|h|blocks|block)\.(\d+)\.(.+)$/;

/** Prefix (before "layers.N") of the largest decoder stack in a checkpoint; bundled draft models,
 *  speculative heads and vision towers form smaller stacks and are ignored. */
export function mainStackPrefix(names                  )                     {
  const layers = new Map                     ();
  for (const n of names) {
    if (SKIP.test(n)) continue;
    const m = n.match(LAYER_RE);
    if (!m) continue;
    if (!layers.has(m[1])) layers.set(m[1], new Set());
    layers.get(m[1]) .add(m[2]);
  }
  let best                    , bn = -1;
  for (const [p, ls] of layers) if (ls.size > bn) { best = p; bn = ls.size; }
  return best;
}

function hfCanon(name        , prefix         )                     {
  if (SKIP.test(name)) return undefined;
  const m0 = name.match(LAYER_RE);
  if (!m0 || (prefix !== undefined && m0[1] !== prefix)) return undefined;
  const m = [m0[0], m0[2], m0[3]];
  for (const [re, role] of HF_ROLE) if (re.test(m[2])) return `L${m[1]}.${role}`;
  return undefined;
}

function ggCanon(name        )                     {
  const m = name.match(/^blk\.(\d+)\.([a-z_]+)\.weight$/);
  if (!m || !(m[2] in GG_ROLE)) return undefined;
  return `L${m[1]}.${GG_ROLE[m[2]]}`;
}

function finish(m       , hasExperts         )        {
  let n = 0;
  for (const k of m.tensors.keys()) n = Math.max(n, Number(k.slice(1, k.indexOf('.'))) + 1);
  m.nLayers = n;
  if (!m.tensors.size) m.unsupported = hasExperts ? 'mixture-of-experts (out of scope)' : 'no recognizable decoder layers';
  return m;
}

export async function fromSafetensors(files          )                 {
  const m        = { format: 'safetensors', arch: 'unknown', nLayers: 0, tensors: new Map(), sources: files.map((f) => f.src) };
  let experts = false;
  const prefix = mainStackPrefix(files.flatMap((f) => [...f.tensors.keys()]));
  for (const f of files) {
    for (const t of f.tensors.values()) {
      if (/experts?\./.test(t.name)) experts = true;
      const c = hfCanon(t.name, prefix);
      if (!c || t.shape.length !== 2) continue;
      const sc = f.tensors.get(t.name.replace(/\.weight$/, '.weight_scale_inv'));
      m.tensors.set(c, stView(f, t, sc));
    }
  }
  return finish(m, experts);
}

export async function fromTorch(files             )                 {
  const m        = { format: 'torch', arch: 'unknown', nLayers: 0, tensors: new Map(), sources: files.map((f) => f.src) };
  let experts = false;
  const prefix = mainStackPrefix(files.flatMap((f) => [...f.tensors.keys()]));
  for (const f of files)
    for (const t of f.tensors.values()) {
      if (/experts?\./.test(t.name)) experts = true;
      const c = hfCanon(t.name, prefix);
      if (!c || t.shape.length !== 2) continue;
      m.tensors.set(c, { rows: t.shape[0], cols: t.shape[1], storage: t.dtype, read: (r0, n) => readTorchRows(f, t.name, r0, n) });
    }
  return finish(m, experts);
}

function stView(f        , t          , scaleInv           )             {
  const read = async (r0        , n        ) => {
    const x = await readStRows(f, t, r0, n);
    if (scaleInv && scaleInv.shape.length === 2) {
      // block-wise FP8 scales (e.g. 128x128): W = Q * S[r / br, c / bc]
      const br = Math.ceil(t.shape[0] / scaleInv.shape[0]), bc = Math.ceil(t.shape[1] / scaleInv.shape[1]);
      const r1 = Math.floor(r0 / br), r2 = Math.floor((r0 + n - 1) / br);
      const S = await readStRows(f, scaleInv, r1, r2 - r1 + 1);
      const C = t.shape[1], SC = scaleInv.shape[1];
      for (let i = 0; i < n; i++) for (let j = 0; j < C; j++) x[i * C + j] *= S[(Math.floor((r0 + i) / br) - r1) * SC + Math.floor(j / bc)];
    }
    return x;
  };
  return { rows: t.shape[0], cols: t.shape[1], storage: t.dtype, read };
}

const FILE_TYPE                         = { 0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 7: 'Q8_0', 8: 'Q5_0', 9: 'Q5_1', 10: 'Q2_K', 11: 'Q3_K_S', 12: 'Q3_K_M', 13: 'Q3_K_L', 14: 'Q4_K_S', 15: 'Q4_K_M', 16: 'Q5_K_S', 17: 'Q5_K_M', 18: 'Q6_K', 19: 'IQ2_XXS', 20: 'IQ2_XS', 21: 'Q2_K_S', 22: 'IQ3_XS', 23: 'IQ3_XXS', 24: 'IQ1_S', 25: 'IQ4_NL', 26: 'IQ3_S', 27: 'IQ3_M', 28: 'IQ2_S', 29: 'IQ2_M', 30: 'IQ4_XS', 31: 'IQ1_M', 32: 'BF16', 36: 'TQ1_0', 37: 'TQ2_0', 38: 'MXFP4' };

export async function fromGguf(f          )                 {
  const ft = f.kv.get('general.file_type');
  const m        = {
    format: 'gguf',
    arch: String(f.kv.get('general.architecture') ?? 'unknown'),
    nLayers: 0,
    name: f.kv.get('general.name')                      ,
    fileType: typeof ft === 'number' ? FILE_TYPE[ft] ?? String(ft) : undefined,
    tensors: new Map(),
    sources: [f.src],
  };
  let experts = false;
  for (const t of f.tensors.values()) {
    if (/_exps\./.test(t.name)) experts = true;
    const c = ggCanon(t.name);
    if (!c || !(t.ne.length === 2 || (t.ne.length === 3 && c.endsWith('.down_e0')))) continue;
    m.tensors.set(c, ggView(f, t)); // 3-D expert tensors: rows of expert 0 come first
  }
  finish(m, experts);
  // GGUF stores multi-token-prediction ("nextn") blocks as extra trailing blk.N; HF keeps them under a
  // separate mtp.* prefix. Drop them so both formats of one model get the same layer count.
  const nextn = Number(f.kv.get(`${m.arch}.nextn_predict_layers`) ?? 0);
  const blocks = Number(f.kv.get(`${m.arch}.block_count`) ?? 0);
  if (nextn > 0) m.nextn = nextn;
  if (nextn > 0 && blocks > nextn) dropTrailing(m, blocks - nextn);
  return m;
}

/** Keep only layers [0, keep). */
export function dropTrailing(m       , keep        )       {
  for (const k of [...m.tensors.keys()]) if (Number(k.slice(1, k.indexOf('.'))) >= keep) m.tensors.delete(k);
  m.nLayers = Math.min(m.nLayers, keep);
}

function ggView(f          , t            )             {
  return {
    rows: t.ne[1],
    cols: t.ne[0],
    storage: TYPE_NAME[t.type] ?? String(t.type),
    read: (r0, n) => {
      if (!isSupported(t.type)) throw new Error(`unsupported quant type ${TYPE_NAME[t.type] ?? t.type} (pick a Q8_0/Q6_K/Q5_K/Q4_K/F16 file)`);
      return readGgufRows(f, t, r0, n);
    },
    readRaw: (r0, n) => {
      const rb = rowBytes(t.type, t.ne[0]);
      return f.src.read(t.start + r0 * rb, n * rb);
    },
  };
}

/** Open one file of either format by sniffing its first bytes. */
export async function openFile(src            )                 {
  const head = await src.read(0, 4);
  if (new TextDecoder().decode(head) === 'GGUF') return fromGguf(await parseGguf(src));
  return fromSafetensors([await parseSafetensors(src)]);
}
