// Half-precision and bfloat16 decoding to float32 (exact: every f16/bf16 value is representable in f32).

const F16_TABLE = (() => {
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1;
    const e = (h >> 10) & 0x1f;
    const m = h & 0x3ff;
    if (e === 0) t[h] = s * m * 2 ** -24;
    else if (e === 31) t[h] = m ? NaN : s * Infinity;
    else t[h] = s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return t;
})();

export function f16ToF32(h        )         {
  return F16_TABLE[h & 0xffff];
}

const bfBuf = new DataView(new ArrayBuffer(4));
export function bf16ToF32(b        )         {
  bfBuf.setUint32(0, (b & 0xffff) << 16);
  return bfBuf.getFloat32(0);
}

/** Decode a little-endian f16 array. */
export function decodeF16(bytes            , n        )               {
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = F16_TABLE[bytes[2 * i] | (bytes[2 * i + 1] << 8)];
  return out;
}

/** Decode a little-endian bf16 array. */
export function decodeBF16(bytes            , n        )               {
  const u = new Uint32Array(n);
  for (let i = 0; i < n; i++) u[i] = ((bytes[2 * i] | (bytes[2 * i + 1] << 8)) << 16) >>> 0;
  return new Float32Array(u.buffer);
}

export function decodeF32(bytes            , n        )               {
  const out = new Float32Array(n);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < n; i++) out[i] = dv.getFloat32(4 * i, true);
  return out;
}
