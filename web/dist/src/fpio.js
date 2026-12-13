// Fingerprint (de)serialization: sketches stored as base64 float16 (rounding error ~5e-4 relative,
// far below quantization noise), everything else as plain JSON.

import { f16ToF32 } from './f16.js';
                                                    

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);
export function f32ToF16(v        )         {
  f32[0] = v;
  const x = u32[0];
  const sign = (x >>> 16) & 0x8000;
  let e = ((x >>> 23) & 0xff) - 127 + 15;
  let m = x & 0x7fffff;
  if (e >= 31) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    m = (m | 0x800000) >>> (1 - e);
    return sign | ((m + 0xfff + ((m >>> 13) & 1)) >>> 13);
  }
  const h = sign | (e << 10) | (m >>> 13);
  const rest = m & 0x1fff;
  return rest > 0x1000 || (rest === 0x1000 && (h & 1)) ? h + 1 : h; // round half to even
}

function b64(bytes            )         {
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}
function unb64(s        )             {
  const bin = atob(s);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export function encodeSketch(v              )         {
  const b = new Uint8Array(v.length * 2);
  for (let i = 0; i < v.length; i++) { const h = f32ToF16(v[i]); b[2 * i] = h & 0xff; b[2 * i + 1] = h >> 8; }
  return b64(b);
}

export function decodeSketch(s        )               {
  const b = unb64(s);
  const v = new Float32Array(b.length / 2);
  let n = 0;
  for (let i = 0; i < v.length; i++) { v[i] = f16ToF32(b[2 * i] | (b[2 * i + 1] << 8)); n += v[i] * v[i]; }
  n = Math.sqrt(n) || 1;
  for (let i = 0; i < v.length; i++) v[i] /= n;
  return v;
}

export function toJSON(fp             )         {
  return { ...fp, slices: fp.slices.map((s) => ({ ...s, sketch: encodeSketch(s.sketch) })) };
}

export function fromJSON(j     )              {
  return { ...j, slices: j.slices.map((s     ) => ({ ...s, sketch: decodeSketch(s.sketch) })) };
}
