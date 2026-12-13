// GGML block dequantizers, written from the block layouts in ggml-common.h / ggml-quants.c.
// Arithmetic is rounded to float32 at every step (Math.fround) so results match the
// float32 reference implementations bit for bit.

import { f16ToF32, decodeBF16, decodeF16, decodeF32 } from './f16.js';
import { IQ_BLOCK, dequantIQ } from './iquant.js';

export const GGML = {
  F32: 0, F16: 1, Q4_0: 2, Q4_1: 3, Q5_0: 6, Q5_1: 7, Q8_0: 8, Q8_1: 9,
  Q2_K: 10, Q3_K: 11, Q4_K: 12, Q5_K: 13, Q6_K: 14, Q8_K: 15,
  IQ2_XXS: 16, IQ2_XS: 17, IQ3_XXS: 18, IQ1_S: 19, IQ4_NL: 20, IQ3_S: 21, IQ2_S: 22, IQ4_XS: 23,
  Q4_0_4_4: 31, Q4_0_4_8: 32, Q4_0_8_8: 33, I8: 24, I16: 25, I32: 26, I64: 27, F64: 28, IQ1_M: 29, BF16: 30, TQ1_0: 34, TQ2_0: 35, MXFP4: 39,
}         ;

export const TYPE_NAME                         = Object.fromEntries(
  Object.entries(GGML).map(([k, v]) => [v, k]),
);

/** [elements per block, bytes per block] for supported types. */
export const BLOCK                                   = {
  [GGML.F32]: [1, 4],
  [GGML.F16]: [1, 2],
  [GGML.BF16]: [1, 2],
  [GGML.Q4_0]: [32, 18],
  [GGML.Q4_1]: [32, 20],
  [GGML.Q5_0]: [32, 22],
  [GGML.Q5_1]: [32, 24],
  [GGML.Q8_0]: [32, 34],
  [GGML.Q2_K]: [256, 84],
  [GGML.Q3_K]: [256, 110],
  [GGML.Q4_K]: [256, 144],
  [GGML.Q5_K]: [256, 176],
  [GGML.Q6_K]: [256, 210],
  [GGML.IQ4_NL]: [32, 18],
  [GGML.IQ4_XS]: [256, 136],
  ...IQ_BLOCK,
};

export function isSupported(type        )          {
  return type in BLOCK;
}

/** Bytes needed to store `n` elements (n must be a multiple of the block size). */
export function rowBytes(type        , n        )         {
  const b = BLOCK[type];
  if (!b) throw new Error(`unsupported ggml type ${TYPE_NAME[type] ?? type}`);
  if (n % b[0]) throw new Error(`row length ${n} not a multiple of block ${b[0]}`);
  return (n / b[0]) * b[1];
}

const fr = Math.fround;
const KVALUES_IQ4NL = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

const h16 = (b            , o        ) => f16ToF32(b[o] | (b[o + 1] << 8));
const i8 = (v        ) => (v << 24) >> 24;

function scaleMinK4(j        , q            , o        )                   {
  if (j < 4) return [q[o + j] & 63, q[o + j + 4] & 63];
  return [
    (q[o + j + 4] & 0xf) | ((q[o + j - 4] >> 6) << 4),
    (q[o + j + 4] >> 4) | ((q[o + j] >> 6) << 4),
  ];
}

/** Dequantize `n` elements of `type` from `b`. */
export function dequantize(type        , b            , n        )               {
  switch (type) {
    case GGML.F32: return decodeF32(b, n);
    case GGML.F16: return decodeF16(b, n);
    case GGML.BF16: return decodeBF16(b, n);
  }
  const [bs, bb] = BLOCK[type] ?? [0, 0];
  if (!bs) throw new Error(`unsupported ggml type ${TYPE_NAME[type] ?? type}`);
  if (n % bs) throw new Error(`length ${n} not a multiple of ${bs}`);
  const y = new Float32Array(n);
  const nb = n / bs;
  for (let i = 0; i < nb; i++) {
    const o = i * bb;
    const yo = i * bs;
    switch (type) {
      case GGML.Q8_0: {
        const d = h16(b, o);
        for (let j = 0; j < 32; j++) y[yo + j] = fr(d * i8(b[o + 2 + j]));
        break;
      }
      case GGML.Q4_0: {
        const d = h16(b, o);
        for (let j = 0; j < 16; j++) {
          const q = b[o + 2 + j];
          y[yo + j] = fr(((q & 0xf) - 8) * d);
          y[yo + j + 16] = fr(((q >> 4) - 8) * d);
        }
        break;
      }
      case GGML.Q4_1: {
        const d = h16(b, o), m = h16(b, o + 2);
        for (let j = 0; j < 16; j++) {
          const q = b[o + 4 + j];
          y[yo + j] = fr(fr((q & 0xf) * d) + m);
          y[yo + j + 16] = fr(fr((q >> 4) * d) + m);
        }
        break;
      }
      case GGML.Q5_0: {
        const d = h16(b, o);
        const qh = (b[o + 2] | (b[o + 3] << 8) | (b[o + 4] << 16) | (b[o + 5] << 24)) >>> 0;
        for (let j = 0; j < 16; j++) {
          const q = b[o + 6 + j];
          const xh0 = ((qh >>> j) << 4) & 0x10;
          const xh1 = (qh >>> (j + 12)) & 0x10;
          y[yo + j] = fr((((q & 0xf) | xh0) - 16) * d);
          y[yo + j + 16] = fr((((q >> 4) | xh1) - 16) * d);
        }
        break;
      }
      case GGML.Q5_1: {
        const d = h16(b, o), m = h16(b, o + 2);
        const qh = (b[o + 4] | (b[o + 5] << 8) | (b[o + 6] << 16) | (b[o + 7] << 24)) >>> 0;
        for (let j = 0; j < 16; j++) {
          const q = b[o + 8 + j];
          const xh0 = ((qh >>> j) << 4) & 0x10;
          const xh1 = (qh >>> (j + 12)) & 0x10;
          y[yo + j] = fr(fr(((q & 0xf) | xh0) * d) + m);
          y[yo + j + 16] = fr(fr(((q >> 4) | xh1) * d) + m);
        }
        break;
      }
      case GGML.IQ4_NL: {
        const d = h16(b, o);
        for (let j = 0; j < 16; j++) {
          const q = b[o + 2 + j];
          y[yo + j] = fr(d * KVALUES_IQ4NL[q & 0xf]);
          y[yo + j + 16] = fr(d * KVALUES_IQ4NL[q >> 4]);
        }
        break;
      }
      case GGML.IQ4_XS: {
        const d = h16(b, o);
        const sh = b[o + 2] | (b[o + 3] << 8);
        for (let ib = 0; ib < 8; ib++) {
          const ls = ((b[o + 4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
          const dl = fr(d * (ls - 32));
          const qo = o + 8 + 16 * ib;
          for (let j = 0; j < 16; j++) {
            y[yo + 32 * ib + j] = fr(dl * KVALUES_IQ4NL[b[qo + j] & 0xf]);
            y[yo + 32 * ib + j + 16] = fr(dl * KVALUES_IQ4NL[b[qo + j] >> 4]);
          }
        }
        break;
      }
      case GGML.Q2_K: {
        // scales[16] qs[64] d dmin
        const d = h16(b, o + 80), dmin = h16(b, o + 82);
        let is = 0, yi = yo, q = o + 16;
        for (let n128 = 0; n128 < 256; n128 += 128) {
          let shift = 0;
          for (let j = 0; j < 4; j++) {
            let sc = b[o + is++];
            let dl = fr(d * (sc & 0xf)), ml = fr(dmin * (sc >> 4));
            for (let l = 0; l < 16; l++) y[yi++] = fr(fr(dl * ((b[q + l] >> shift) & 3)) - ml);
            sc = b[o + is++];
            dl = fr(d * (sc & 0xf)); ml = fr(dmin * (sc >> 4));
            for (let l = 0; l < 16; l++) y[yi++] = fr(fr(dl * ((b[q + l + 16] >> shift) & 3)) - ml);
            shift += 2;
          }
          q += 32;
        }
        break;
      }
      case GGML.Q3_K: {
        // hmask[32] qs[64] scales[12] d
        const d = h16(b, o + 108);
        const s = o + 96;
        const u32 = (k        ) => (b[s + k] | (b[s + k + 1] << 8) | (b[s + k + 2] << 16) | (b[s + k + 3] << 24)) >>> 0;
        const km1 = 0x03030303, km2 = 0x0f0f0f0f;
        const a0 = u32(0), a1 = u32(4), tmp = u32(8);
        const aux = [
          ((a0 & km2) | (((tmp >>> 0) & km1) << 4)) >>> 0,
          ((a1 & km2) | (((tmp >>> 2) & km1) << 4)) >>> 0,
          (((a0 >>> 4) & km2) | (((tmp >>> 4) & km1) << 4)) >>> 0,
          (((a1 >>> 4) & km2) | (((tmp >>> 6) & km1) << 4)) >>> 0,
        ];
        const scales = new Int8Array(16);
        for (let k = 0; k < 16; k++) scales[k] = i8((aux[k >> 2] >>> (8 * (k & 3))) & 0xff);
        let is = 0, yi = yo, q = o + 32, m = 1;
        const hm = o;
        for (let n128 = 0; n128 < 256; n128 += 128) {
          let shift = 0;
          for (let j = 0; j < 4; j++) {
            let dl = fr(d * (scales[is++] - 32));
            for (let l = 0; l < 16; l++) y[yi++] = fr(dl * (((b[q + l] >> shift) & 3) - (b[hm + l] & m ? 0 : 4)));
            dl = fr(d * (scales[is++] - 32));
            for (let l = 0; l < 16; l++) y[yi++] = fr(dl * (((b[q + l + 16] >> shift) & 3) - (b[hm + l + 16] & m ? 0 : 4)));
            shift += 2;
            m <<= 1;
          }
          q += 32;
        }
        break;
      }
      case GGML.Q4_K: {
        // d dmin scales[12] qs[128]
        const d = h16(b, o), dmin = h16(b, o + 2);
        let q = o + 16, is = 0, yi = yo;
        for (let j = 0; j < 256; j += 64) {
          const [s1, m1_] = scaleMinK4(is, b, o + 4);
          const [s2, m2_] = scaleMinK4(is + 1, b, o + 4);
          const d1 = fr(d * s1), m1 = fr(dmin * m1_), d2 = fr(d * s2), m2 = fr(dmin * m2_);
          for (let l = 0; l < 32; l++) y[yi++] = fr(fr(d1 * (b[q + l] & 0xf)) - m1);
          for (let l = 0; l < 32; l++) y[yi++] = fr(fr(d2 * (b[q + l] >> 4)) - m2);
          q += 32;
          is += 2;
        }
        break;
      }
      case GGML.Q5_K: {
        // d dmin scales[12] qh[32] qs[128]
        const d = h16(b, o), dmin = h16(b, o + 2);
        const qh = o + 16;
        let ql = o + 48, is = 0, yi = yo, u1 = 1, u2 = 2;
        for (let j = 0; j < 256; j += 64) {
          const [s1, m1_] = scaleMinK4(is, b, o + 4);
          const [s2, m2_] = scaleMinK4(is + 1, b, o + 4);
          const d1 = fr(d * s1), m1 = fr(dmin * m1_), d2 = fr(d * s2), m2 = fr(dmin * m2_);
          for (let l = 0; l < 32; l++) y[yi++] = fr(fr(d1 * ((b[ql + l] & 0xf) + (b[qh + l] & u1 ? 16 : 0))) - m1);
          for (let l = 0; l < 32; l++) y[yi++] = fr(fr(d2 * ((b[ql + l] >> 4) + (b[qh + l] & u2 ? 16 : 0))) - m2);
          ql += 32;
          is += 2;
          u1 <<= 2;
          u2 <<= 2;
        }
        break;
      }
      case GGML.Q6_K: {
        // ql[128] qh[64] scales[16] d
        const d = h16(b, o + 208);
        let ql = o, qh = o + 128, sc = o + 192, yi = yo;
        for (let n128 = 0; n128 < 256; n128 += 128) {
          for (let l = 0; l < 32; l++) {
            const is = l >> 4;
            const q1 = ((b[ql + l] & 0xf) | (((b[qh + l] >> 0) & 3) << 4)) - 32;
            const q2 = ((b[ql + l + 32] & 0xf) | (((b[qh + l] >> 2) & 3) << 4)) - 32;
            const q3 = ((b[ql + l] >> 4) | (((b[qh + l] >> 4) & 3) << 4)) - 32;
            const q4 = ((b[ql + l + 32] >> 4) | (((b[qh + l] >> 6) & 3) << 4)) - 32;
            y[yi + l] = fr(fr(d * i8(b[sc + is])) * q1);
            y[yi + l + 32] = fr(fr(d * i8(b[sc + is + 2])) * q2);
            y[yi + l + 64] = fr(fr(d * i8(b[sc + is + 4])) * q3);
            y[yi + l + 96] = fr(fr(d * i8(b[sc + is + 6])) * q4);
          }
          yi += 128;
          ql += 64;
          qh += 32;
          sc += 8;
        }
        break;
      }
      case GGML.IQ2_XXS: case GGML.IQ2_XS: case GGML.IQ2_S: case GGML.IQ3_XXS: case GGML.IQ3_S: case GGML.IQ1_S: case GGML.IQ1_M:
        dequantIQ(type, b, o, y, yo);
        break;
      default:
        throw new Error(`unsupported ggml type ${TYPE_NAME[type] ?? type}`);
    }
  }
  return y;
}
