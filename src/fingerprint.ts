// Weight fingerprints: a few row slices of a few tensors, canonicalized so that diagonal rescaling
// on either side (folded norms, SwiGLU up/down rescaling, per-tensor scale) does not change them,
// then compressed with a seeded CountSketch so cosines between fingerprints are preserved.

import type { Model, Role } from './model.ts';

export const ROWS = 64;
export const SKETCH_K = 2048;
export const BALANCE_ITERS = 4;

export interface Slice {
  key: string; // e.g. "50%.down"
  layer: number;
  rows: number; // rows read
  cols: number;
  storage: string;
  sketch: Float32Array; // unit norm
}

export interface Fingerprint {
  sig: string; // shape signature: models are comparable only when equal
  nLayers: number;
  format: string;
  fileType?: string;
  slices: Slice[];
  bytesRead: number;
}

export type ProbeSet = 'A' | 'B';
// Each probe is a list of interchangeable tensor variants, tried in order; the key records the variant
// used so only like is compared with like. Plain dense names keep their historic keys.
const PROBES: Record<ProbeSet, { fracs: number[]; roles: Role[][] }> = {
  A: { fracs: [0.25, 0.5, 0.75], roles: [['down', 'down_sh', 'down_e0'], ['o', 'o_lin', 'o_b']] },
  B: { fracs: [0.375, 0.625, 0.875], roles: [['up', 'gate'], ['v']] },
};

export function probeKeys(m: Model, set: ProbeSet = 'A'): { key: string; canon: string; layer: number }[] {
  const out: { key: string; canon: string; layer: number }[] = [];
  const p = PROBES[set];
  const span = Math.max(1, Math.ceil(m.nLayers / 8));
  for (const f of p.fracs) {
    const target = Math.min(m.nLayers - 1, Math.floor(m.nLayers * f));
    for (const alts of p.roles) {
      // nearest layer to the target depth that has one of the variants (hybrid/MoE stacks skip some)
      found: for (const role of alts)
        for (let d = 0; d <= span; d++)
          for (const layer of d ? [target - d, target + d] : [target]) {
            if (layer < 0 || layer >= m.nLayers || !m.tensors.has(`L${layer}.${role}`)) continue;
            const key = `${Math.round(f * 1000) / 10}%.${role === alts[0] ? alts[0] : role}${layer === target ? '' : `@L${layer}`}`;
            out.push({ key, canon: `L${layer}.${role}`, layer });
            break found;
          }
    }
  }
  return out;
}

export function signature(m: Model): string {
  const d = m.tensors.get(`L0.down`), o = m.tensors.get(`L0.o`);
  if (d || o) return `L${m.nLayers}|down${d ? `${d.rows}x${d.cols}` : '-'}|o${o ? `${o.rows}x${o.cols}` : '-'}`;
  // MoE / hybrid stacks: describe the probe tensors instead
  return `L${m.nLayers}|` + probeKeys(m).map((k) => { const t = m.tensors.get(k.canon)!; return `${k.canon.split('.')[1]}${t.rows}x${t.cols}`; }).join('|');
}

/** Alternating row/column L2 balancing, in place. Invariant to D1 * X * D2 at the fixed point. */
export function canonicalize(x: Float32Array, R: number, C: number, iters = BALANCE_ITERS): void {
  const col = new Float64Array(C);
  for (let it = 0; it < iters; it++) {
    for (let r = 0; r < R; r++) {
      let s = 0;
      const o = r * C;
      for (let c = 0; c < C; c++) s += x[o + c] * x[o + c];
      const inv = s > 0 ? 1 / Math.sqrt(s / C) : 0;
      for (let c = 0; c < C; c++) x[o + c] *= inv;
    }
    col.fill(0);
    for (let r = 0; r < R; r++) {
      const o = r * C;
      for (let c = 0; c < C; c++) col[c] += x[o + c] * x[o + c];
    }
    for (let c = 0; c < C; c++) col[c] = col[c] > 0 ? 1 / Math.sqrt(col[c] / R) : 0;
    for (let r = 0; r < R; r++) {
      const o = r * C;
      for (let c = 0; c < C; c++) x[o + c] *= col[c];
    }
  }
}

function fnv(s: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 0x01000193);
  return h >>> 0;
}

function mix(h: number): number {
  h ^= h >>> 16; h = Math.imul(h, 0x85ebca6b);
  h ^= h >>> 13; h = Math.imul(h, 0xc2b2ae35);
  h ^= h >>> 16;
  return h >>> 0;
}

/** Seeded CountSketch to K buckets, normalized to unit length. */
export function countSketch(x: Float32Array, seed: string, K = SKETCH_K): Float32Array {
  const out = new Float64Array(K);
  const s = fnv(seed);
  for (let i = 0; i < x.length; i++) {
    const h = mix((i ^ s) + Math.imul(s, 0x9e3779b1));
    const b = h % K;
    out[b] += h & 0x80000000 ? -x[i] : x[i];
  }
  let n = 0;
  for (let i = 0; i < K; i++) n += out[i] * out[i];
  n = Math.sqrt(n) || 1;
  const f = new Float32Array(K);
  for (let i = 0; i < K; i++) f[i] = out[i] / n;
  return f;
}

export async function fingerprint(m: Model, set: ProbeSet = 'A', rows = ROWS): Promise<Fingerprint> {
  if (m.unsupported) throw new Error(`unsupported model: ${m.unsupported}`);
  const before = m.sources.reduce((a, s) => a + s.bytesRead, 0);
  const keys = probeKeys(m, set);
  if (!keys.length) throw new Error('no probe tensors found');
  const slices = await Promise.all(keys.map(async ({ key, canon, layer }) => {
    const t = m.tensors.get(canon)!;
    const R = Math.min(rows, t.rows);
    const x = await t.read(0, R);
    canonicalize(x, R, t.cols);
    return { key, layer, rows: R, cols: t.cols, storage: t.storage, sketch: countSketch(x, `${key}|${R}x${t.cols}`) };
  }));
  return {
    sig: signature(m),
    nLayers: m.nLayers,
    format: m.format,
    fileType: m.fileType,
    slices,
    bytesRead: m.sources.reduce((a, s) => a + s.bytesRead, 0) - before,
  };
}

export function dot(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export interface Comparison {
  comparable: boolean;
  perSlice: { key: string; cos: number }[];
  median: number; // median cosine over matching slices
  min: number;
}

/** Signatures with a dense down_proj compare on layer count + down shape only, so a checkpoint whose
 *  attention output projection is named differently in one format still matches on shared slices. */
export const normSig = (s: string) => (/\|down\d+x\d+/.test(s) ? s.replace(/\|o[^|]*$/, '') : s);

export function compare(a: Fingerprint, b: Fingerprint): Comparison {
  if (normSig(a.sig) !== normSig(b.sig)) return { comparable: false, perSlice: [], median: NaN, min: NaN };
  const bm = new Map(b.slices.map((s) => [`${s.key}|${s.rows}x${s.cols}`, s]));
  const per: { key: string; cos: number }[] = [];
  for (const s of a.slices) {
    const t = bm.get(`${s.key}|${s.rows}x${s.cols}`);
    if (t) per.push({ key: s.key, cos: dot(s.sketch, t.sketch) });
  }
  if (!per.length) return { comparable: false, perSlice: [], median: NaN, min: NaN };
  const c = per.map((p) => p.cos).sort((x, y) => x - y);
  const mid = c.length >> 1;
  return { comparable: true, perSlice: per, median: c.length % 2 ? c[mid] : (c[mid - 1] + c[mid]) / 2, min: c[0] };
}
