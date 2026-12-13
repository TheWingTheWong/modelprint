// Test helpers: synthetic GGUF / safetensors writers and in-memory models.
import type { Model, TensorView } from '../src/model.ts';
import type { ByteSource } from '../src/source.ts';

export function rng(seed: number) {
  let s = seed >>> 0 || 1;
  const u = () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
  const n = () => { const a = u() || 1e-12, b = u(); return Math.sqrt(-2 * Math.log(a)) * Math.cos(2 * Math.PI * b); };
  return { u, n };
}

export function gaussian(r: ReturnType<typeof rng>, len: number, scale = 1): Float32Array {
  const x = new Float32Array(len);
  for (let i = 0; i < len; i++) x[i] = r.n() * scale;
  return x;
}

class W {
  parts: number[] = [];
  u8(v: number) { this.parts.push(v & 255); }
  u32(v: number) { for (let i = 0; i < 4; i++) this.parts.push((v >>> (8 * i)) & 255); }
  u64(v: number) { this.u32(v % 2 ** 32); this.u32(Math.floor(v / 2 ** 32)); }
  f32(v: number) { const b = new Uint8Array(new Float32Array([v]).buffer); b.forEach((x) => this.parts.push(x)); }
  str(s: string) { const b = new TextEncoder().encode(s); this.u64(b.length); b.forEach((x) => this.parts.push(x)); }
  bytes(b: Uint8Array) { b.forEach((x) => this.parts.push(x)); }
  pad(a: number) { while (this.parts.length % a) this.parts.push(0); }
}

export interface GgufTensorSpec { name: string; ne: number[]; type: number; data: Uint8Array }

export function writeGguf(kv: [string, number, unknown][], tensors: GgufTensorSpec[], align = 32): Uint8Array {
  const w = new W();
  w.bytes(new TextEncoder().encode('GGUF')); w.u32(3); w.u64(tensors.length); w.u64(kv.length + 1);
  w.str('general.alignment'); w.u32(4); w.u32(align);
  for (const [k, t, v] of kv) {
    w.str(k); w.u32(t);
    if (t === 8) w.str(v as string);
    else if (t === 4) w.u32(v as number);
    else if (t === 6) w.f32(v as number);
    else if (t === 9) {
      const [et, arr] = v as [number, unknown[]];
      w.u32(et); w.u64(arr.length);
      for (const x of arr) et === 8 ? w.str(x as string) : et === 6 ? w.f32(x as number) : w.u32(x as number);
    }
  }
  let off = 0;
  const offs: number[] = [];
  for (const t of tensors) {
    w.str(t.name); w.u32(t.ne.length); t.ne.forEach((d) => w.u64(d)); w.u32(t.type);
    offs.push(off); w.u64(off);
    off += Math.ceil(t.data.length / align) * align;
  }
  w.pad(align);
  for (const t of tensors) { w.bytes(t.data); w.pad(align); }
  return new Uint8Array(w.parts);
}

export function writeSafetensors(tensors: { name: string; dtype: string; shape: number[]; data: Uint8Array }[]): Uint8Array {
  const header: Record<string, unknown> = { __metadata__: { format: 'pt' } };
  let off = 0;
  for (const t of tensors) { header[t.name] = { dtype: t.dtype, shape: t.shape, data_offsets: [off, off + t.data.length] }; off += t.data.length; }
  const h = new TextEncoder().encode(JSON.stringify(header));
  const out = new Uint8Array(8 + h.length + off);
  new DataView(out.buffer).setBigUint64(0, BigInt(h.length), true);
  out.set(h, 8);
  let p = 8 + h.length;
  for (const t of tensors) { out.set(t.data, p); p += t.data.length; }
  return out;
}

export function f32bytes(x: Float32Array): Uint8Array { return new Uint8Array(x.buffer.slice(0)); }

/** An in-memory model with given per-layer down/o matrices (row-major Float32Array). */
export function memModel(layers: { down: Float32Array; o: Float32Array }[], dims: { hidden: number; ff: number }): Model {
  const tensors = new Map<string, TensorView>();
  const src: ByteSource = { id: 'mem', bytesRead: 0, read: async () => new Uint8Array(0) };
  layers.forEach((l, i) => {
    tensors.set(`L${i}.down`, view(l.down, dims.hidden, dims.ff));
    tensors.set(`L${i}.o`, view(l.o, dims.hidden, dims.hidden));
  });
  return { format: 'safetensors', arch: 'test', nLayers: layers.length, tensors, sources: [src] };
}

function view(x: Float32Array, rows: number, cols: number): TensorView {
  return { rows, cols, storage: 'F32', read: async (r0, n) => x.slice(r0 * cols, (r0 + n) * cols) };
}
