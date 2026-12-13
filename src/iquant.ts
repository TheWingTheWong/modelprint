// IQ1/IQ2/IQ3 block dequantizers (codebook formats). Layouts follow ggml-common.h; arithmetic is
// rounded to float32 in the same order as gguf-py's reference so results match bit for bit.
import { f16ToF32 } from './f16.ts';
import * as G from './iqgrids.ts';

const fr = Math.fround;
function unb64(s: string): Uint8Array {
  const b = atob(s);
  const o = new Uint8Array(b.length);
  for (let i = 0; i < b.length; i++) o[i] = b.charCodeAt(i);
  return o;
}
type Grid = { v: Float32Array; w: number };
const cache = new Map<string, Grid>();
function grid(name: 'IQ2_XXS' | 'IQ2_XS' | 'IQ2_S' | 'IQ3_XXS' | 'IQ3_S' | 'IQ1_S'): Grid {
  let g = cache.get(name);
  if (!g) {
    const t = G[name];
    const idx = unb64(t.data);
    const v = new Float32Array(idx.length);
    for (let i = 0; i < idx.length; i++) v[i] = t.map[idx[i]];
    g = { v, w: t.width };
    cache.set(name, g);
  }
  return g;
}
let KS: Uint8Array | undefined;
const ksigns = () => (KS ??= unb64(G.KSIGNS));
const h16 = (b: Uint8Array, o: number) => f16ToF32(b[o] | (b[o + 1] << 8));
const u16 = (b: Uint8Array, o: number) => b[o] | (b[o + 1] << 8);
const u32 = (b: Uint8Array, o: number) => (b[o] | (b[o + 1] << 8) | (b[o + 2] << 16) | (b[o + 3] << 24)) >>> 0;

/** Write 8 (or 4) grid values * scale * sign into y. */
function put(y: Float32Array, yo: number, g: Grid, index: number, db: number, signBits: number, n: number) {
  const base = index * g.w;
  for (let j = 0; j < n; j++) {
    const v = fr(db * g.v[base + j]);
    y[yo + j] = (signBits >> j) & 1 ? -v : v;
  }
}

export const IQ_BLOCK: Record<number, [number, number]> = {
  16: [256, 66], // IQ2_XXS
  17: [256, 74], // IQ2_XS
  22: [256, 82], // IQ2_S
  18: [256, 98], // IQ3_XXS
  21: [256, 110], // IQ3_S
  19: [256, 50], // IQ1_S
  29: [256, 56], // IQ1_M
};

export function dequantIQ(type: number, b: Uint8Array, o: number, y: Float32Array, yo: number): void {
  switch (type) {
    case 16: { // IQ2_XXS: d, 8 x (4 grid bytes, u32 scale/signs)
      const g = grid('IQ2_XXS'), ks = ksigns(), d = h16(b, o);
      for (let ib = 0; ib < 8; ib++) {
        const q = o + 2 + 8 * ib, aux = u32(b, q + 4);
        const db = fr(fr(d * fr(0.5 + (aux >>> 28))) * 0.25);
        for (let l = 0; l < 4; l++) put(y, yo + 32 * ib + 8 * l, g, b[q + l], db, ks[(aux >>> (7 * l)) & 127], 8);
      }
      return;
    }
    case 17: { // IQ2_XS: d, qs u16[32], scales[8]
      const g = grid('IQ2_XS'), ks = ksigns(), d = h16(b, o);
      for (let i = 0; i < 32; i++) {
        const q = u16(b, o + 2 + 2 * i), sc = (b[o + 66 + (i >> 2)] >> (4 * ((i >> 1) & 1))) & 15;
        put(y, yo + 8 * i, g, q & 511, fr(fr(d * fr(0.5 + sc)) * 0.25), ks[q >> 9], 8);
      }
      return;
    }
    case 22: { // IQ2_S: d, qs[32], signs[32], qh[8], scales[8]
      const g = grid('IQ2_S'), d = h16(b, o);
      for (let i = 0; i < 32; i++) {
        const idx = b[o + 2 + i] | (((b[o + 66 + (i >> 2)] >> (2 * (i & 3))) & 3) << 8);
        const sc = (b[o + 74 + (i >> 2)] >> (4 * ((i >> 1) & 1))) & 15;
        put(y, yo + 8 * i, g, idx, fr(fr(d * fr(0.5 + sc)) * 0.25), b[o + 34 + i], 8);
      }
      return;
    }
    case 18: { // IQ3_XXS: d, qs[64], 8 x u32 scale/signs
      const g = grid('IQ3_XXS'), ks = ksigns(), d = h16(b, o);
      for (let ib = 0; ib < 8; ib++) {
        const aux = u32(b, o + 66 + 4 * ib), db = fr(fr(d * fr(0.5 + (aux >>> 28))) * 0.5);
        for (let l = 0; l < 4; l++) {
          const s = ks[(aux >>> (7 * l)) & 127];
          put(y, yo + 32 * ib + 8 * l, g, b[o + 2 + 8 * ib + 2 * l], db, s, 4);
          put(y, yo + 32 * ib + 8 * l + 4, g, b[o + 2 + 8 * ib + 2 * l + 1], db, s >> 4, 4);
        }
      }
      return;
    }
    case 21: { // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
      const g = grid('IQ3_S'), d = h16(b, o);
      for (let i = 0; i < 64; i++) {
        const idx = b[o + 2 + i] | (((b[o + 66 + (i >> 3)] >> (i & 7)) & 1) << 8);
        const sc = (b[o + 106 + (i >> 4)] >> (4 * ((i >> 3) & 1))) & 15;
        const sbyte = b[o + 74 + (i >> 1)] >> (4 * (i & 1));
        put(y, yo + 4 * i, g, idx, fr(d * (1 + 2 * sc)), sbyte, 4);
      }
      return;
    }
    case 19: { // IQ1_S: d, qs[32], qh u16[8]
      const g = grid('IQ1_S'), d = h16(b, o);
      for (let ib = 0; ib < 8; ib++) {
        const qh = u16(b, o + 34 + 2 * ib), dl = fr(d * (2 * ((qh >> 12) & 7) + 1)), delta = qh & 0x8000 ? -0.125 : 0.125;
        for (let l = 0; l < 4; l++) {
          const idx = b[o + 2 + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8);
          for (let j = 0; j < 8; j++) y[yo + 32 * ib + 8 * l + j] = fr(dl * fr(g.v[idx * 8 + j] + delta));
        }
      }
      return;
    }
    case 29: { // IQ1_M: qs[32], qh[16], scales u16[4] (f16 scale spread over their top nibbles)
      const g = grid('IQ1_S');
      const s = [0, 1, 2, 3].map((k) => u16(b, o + 48 + 2 * k));
      const d = f16ToF32(((s[0] & 0xf000) >> 12) | ((s[1] & 0xf000) >> 8) | ((s[2] & 0xf000) >> 4) | (s[3] & 0xf000));
      for (let i = 0; i < 32; i++) {
        const nib = (b[o + 32 + (i >> 1)] >> (4 * (i & 1))) & 15;
        const idx = b[o + i] | ((nib & 7) << 8);
        const sc = (s[i >> 3] >> (3 * ((i >> 1) & 3))) & 7;
        const dl = fr(d * (2 * sc + 1)), delta = nib & 8 ? -0.125 : 0.125;
        for (let j = 0; j < 8; j++) y[yo + 8 * i + j] = fr(dl * fr(g.v[idx * 8 + j] + delta));
      }
      return;
    }
  }
  throw new Error(`unsupported IQ type ${type}`);
}
