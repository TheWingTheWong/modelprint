// safetensors: 8-byte little-endian header length, JSON header, then raw tensor data.

import type { ByteSource } from './source.ts';
import { decodeBF16, decodeF16, decodeF32, decodeF8E4M3 } from './f16.ts';

export interface StTensor {
  name: string;
  dtype: string;
  shape: number[];
  start: number; // absolute file offset
  end: number;
}

export interface StFile {
  src: ByteSource;
  tensors: Map<string, StTensor>;
  metadata: Record<string, string>;
}

const DTYPE_BYTES: Record<string, number> = { F32: 4, F16: 2, BF16: 2, F64: 8, I64: 8, I32: 4, I16: 2, I8: 1, U8: 1, BOOL: 1, F8_E4M3: 1, F8_E5M2: 1 };

export async function parseSafetensors(src: ByteSource): Promise<StFile> {
  const head = await src.read(0, 8);
  if (head.length < 8) throw new Error('not a safetensors file (too short)');
  const n = Number(new DataView(head.buffer, head.byteOffset, 8).getBigUint64(0, true));
  if (n <= 0 || n > 1 << 27) throw new Error(`not a safetensors file (header length ${n})`);
  const json = JSON.parse(new TextDecoder().decode(await src.read(8, n)));
  const base = 8 + n;
  const tensors = new Map<string, StTensor>();
  let metadata: Record<string, string> = {};
  for (const [name, t] of Object.entries(json) as [string, any][]) {
    if (name === '__metadata__') { metadata = t; continue; }
    tensors.set(name, { name, dtype: t.dtype, shape: t.shape, start: base + t.data_offsets[0], end: base + t.data_offsets[1] });
  }
  return { src, tensors, metadata };
}

/** Read rows [r0, r0+nrows) of a 2-D tensor (row-major) as float32. */
export async function readStRows(f: StFile, t: StTensor, r0: number, nrows: number): Promise<Float32Array> {
  const cols = t.shape.slice(1).reduce((a, b) => a * b, 1);
  const eb = DTYPE_BYTES[t.dtype];
  if (!eb) throw new Error(`unsupported dtype ${t.dtype}`);
  const off = t.start + r0 * cols * eb;
  const bytes = await f.src.read(off, nrows * cols * eb);
  const n = nrows * cols;
  switch (t.dtype) {
    case 'BF16': return decodeBF16(bytes, n);
    case 'F16': return decodeF16(bytes, n);
    case 'F32': return decodeF32(bytes, n);
    case 'F8_E4M3': return decodeF8E4M3(bytes, n);
    default: throw new Error(`unsupported dtype ${t.dtype} for weights`);
  }
}
