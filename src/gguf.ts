// GGUF v2/v3 header parser over a ByteSource, plus row reads with dequantization.

import { SeqReader, type ByteSource } from './source.ts';
import { dequantize, rowBytes, BLOCK } from './quant.ts';

export interface GgufTensor {
  name: string;
  ne: number[]; // ggml order: ne[0] is the contiguous (innermost) dimension
  type: number;
  start: number; // absolute file offset
}

export interface GgufFile {
  src: ByteSource;
  version: number;
  kv: Map<string, unknown>;
  tensors: Map<string, GgufTensor>;
  dataStart: number;
  headerBytes: number;
}

const T = { U8: 0, I8: 1, U16: 2, I16: 3, U32: 4, I32: 5, F32: 6, BOOL: 7, STR: 8, ARR: 9, U64: 10, I64: 11, F64: 12 } as const;
const SIZE: Record<number, number> = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };

async function scalar(r: SeqReader, t: number): Promise<unknown> {
  switch (t) {
    case T.U8: return r.u8();
    case T.I8: return r.i8();
    case T.U16: return r.u16();
    case T.I16: return r.i16();
    case T.U32: return r.u32();
    case T.I32: return r.i32();
    case T.F32: return r.f32();
    case T.BOOL: return (await r.u8()) !== 0;
    case T.STR: return r.str();
    case T.U64: return r.u64();
    case T.I64: return r.i64();
    case T.F64: return r.f64();
  }
  throw new Error(`bad gguf value type ${t}`);
}

/** Arrays longer than this are skipped (tokenizer vocab etc.) and recorded as {length}. */
const KEEP_ARRAY = 64;

async function value(r: SeqReader, t: number): Promise<unknown> {
  if (t !== T.ARR) return scalar(r, t);
  const et = await r.u32();
  const n = await r.u64();
  if (et in SIZE && n > KEEP_ARRAY) {
    await r.skip(n * SIZE[et]);
    return { length: n };
  }
  if (et === T.STR && n > KEEP_ARRAY) {
    for (let i = 0; i < n; i++) await r.skip(await r.u64());
    return { length: n };
  }
  const out: unknown[] = [];
  for (let i = 0; i < n; i++) out.push(await value(r, et));
  return out;
}

export async function parseGguf(src: ByteSource): Promise<GgufFile> {
  const r = new SeqReader(src, 0);
  const magic = new TextDecoder().decode(await r.bytes(4));
  if (magic !== 'GGUF') throw new Error('not a GGUF file');
  const version = await r.u32();
  if (version < 2) throw new Error(`GGUF v${version} not supported`);
  const nt = await r.u64();
  const nkv = await r.u64();
  const kv = new Map<string, unknown>();
  for (let i = 0; i < nkv; i++) {
    const k = await r.str();
    const t = await r.u32();
    kv.set(k, await value(r, t));
  }
  const raw: { name: string; ne: number[]; type: number; off: number }[] = [];
  for (let i = 0; i < nt; i++) {
    const name = await r.str();
    const nd = await r.u32();
    const ne: number[] = [];
    for (let d = 0; d < nd; d++) ne.push(await r.u64());
    const type = await r.u32();
    const off = await r.u64();
    raw.push({ name, ne, type, off });
  }
  const align = Number(kv.get('general.alignment') ?? 32);
  const dataStart = Math.ceil(r.pos / align) * align;
  const tensors = new Map<string, GgufTensor>();
  for (const t of raw) tensors.set(t.name, { name: t.name, ne: t.ne, type: t.type, start: dataStart + t.off });
  return { src, version, kv, tensors, dataStart, headerBytes: r.pos };
}

/** Read rows [r0, r0+nrows) of a tensor (a row is ne[0] contiguous elements). */
export async function readGgufRows(f: GgufFile, t: GgufTensor, r0: number, nrows: number): Promise<Float32Array> {
  if (!(t.type in BLOCK)) throw new Error(`unsupported quant type ${t.type}`);
  const rb = rowBytes(t.type, t.ne[0]);
  const bytes = await f.src.read(t.start + r0 * rb, nrows * rb);
  return dequantize(t.type, bytes, nrows * t.ne[0]);
}
