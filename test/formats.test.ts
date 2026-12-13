import { test } from 'node:test';
import assert from 'node:assert/strict';
import { BufferSource, SeqReader } from '../src/source.ts';
import { parseGguf, readGgufRows } from '../src/gguf.ts';
import { parseSafetensors, readStRows } from '../src/safetensors.ts';
import { openFile } from '../src/model.ts';
import { dequantize, GGML } from '../src/quant.ts';
import { f32ToF16, encodeSketch, decodeSketch } from '../src/fpio.ts';
import { f16ToF32 } from '../src/f16.ts';
import { rng, gaussian, writeGguf, writeSafetensors, f32bytes } from './helpers.ts';

function f16bytes(x: Float32Array): Uint8Array {
  const b = new Uint8Array(x.length * 2);
  x.forEach((v, i) => { const h = f32ToF16(v); b[2 * i] = h & 255; b[2 * i + 1] = h >> 8; });
  return b;
}

test('GGUF: header with skipped long arrays, tensors at aligned offsets, row reads', async () => {
  const r = rng(7);
  const down = gaussian(r, 8 * 256); // ne = [256, 8]
  const q8raw = new Uint8Array(8 * 8 * 34); // 8 rows x 256 cols in Q8_0 (8 blocks per row)
  for (let i = 0; i < q8raw.length; i++) q8raw[i] = Math.floor(r.u() * 256);
  for (let b = 0; b < 64; b++) { const h = f32ToF16(0.01 + r.u() * 0.01); q8raw[b * 34] = h & 255; q8raw[b * 34 + 1] = h >> 8; }
  const vocab = Array.from({ length: 300 }, (_, i) => `tok${i}`);
  const buf = writeGguf(
    [['general.architecture', 8, 'llama'], ['general.file_type', 4, 7], ['tokenizer.ggml.tokens', 9, [8, vocab]], ['tokenizer.ggml.scores', 9, [6, vocab.map((_, i) => i / 10)]]],
    [
      { name: 'blk.0.ffn_down.weight', ne: [256, 8], type: GGML.F16, data: f16bytes(down) },
      { name: 'blk.0.attn_output.weight', ne: [256, 8], type: GGML.Q8_0, data: q8raw },
      { name: 'token_embd.weight', ne: [256, 3], type: GGML.F32, data: f32bytes(gaussian(r, 768)) },
    ],
  );
  const src = new BufferSource(buf);
  const g = await parseGguf(src);
  assert.equal(g.kv.get('general.architecture'), 'llama');
  assert.deepEqual(g.kv.get('tokenizer.ggml.tokens'), { length: 300 });
  assert.equal(g.dataStart % 32, 0);
  const t = g.tensors.get('blk.0.ffn_down.weight')!;
  const rows = await readGgufRows(g, t, 2, 3);
  for (let i = 0; i < rows.length; i++) assert.equal(rows[i], f16ToF32(f32ToF16(down[2 * 256 + i])));
  const q = await readGgufRows(g, g.tensors.get('blk.0.attn_output.weight')!, 5, 2);
  assert.deepEqual([...q], [...dequantize(GGML.Q8_0, q8raw.subarray(5 * 8 * 34, 7 * 8 * 34), 512)]);
  const m = await openFile(new BufferSource(buf));
  assert.equal(m.format, 'gguf');
  assert.equal(m.fileType, 'Q8_0');
  assert.equal(m.nLayers, 1);
  assert.deepEqual([...m.tensors.keys()].sort(), ['L0.down', 'L0.o']);
  assert.equal(m.tensors.get('L0.down')!.rows, 8);
});

test('safetensors: BF16/F16/F32 row reads, name mapping, vision towers ignored', async () => {
  const r = rng(11);
  const a = gaussian(r, 6 * 10);
  const bf = new Uint8Array(a.length * 2);
  const u = new Uint32Array(a.buffer);
  for (let i = 0; i < a.length; i++) { const h = u[i] >>> 16; bf[2 * i] = h & 255; bf[2 * i + 1] = h >> 8; }
  const o = gaussian(r, 10 * 10);
  const buf = writeSafetensors([
    { name: 'model.layers.0.mlp.down_proj.weight', dtype: 'BF16', shape: [6, 10], data: bf },
    { name: 'model.layers.0.self_attn.o_proj.weight', dtype: 'F32', shape: [10, 10], data: f32bytes(o) },
    { name: 'model.vision_tower.layers.0.mlp.down_proj.weight', dtype: 'F32', shape: [10, 10], data: f32bytes(o) },
    { name: 'model.layers.1.mlp.down_proj.weight', dtype: 'F16', shape: [6, 10], data: f16bytes(a) },
  ]);
  const st = await parseSafetensors(new BufferSource(buf));
  const rows = await readStRows(st, st.tensors.get('model.layers.0.mlp.down_proj.weight')!, 1, 2);
  for (let i = 0; i < 20; i++) assert.equal(rows[i], new Float32Array(new Uint32Array([(u[10 + i] >>> 16) << 16]).buffer)[0]);
  const m = await openFile(new BufferSource(buf));
  assert.deepEqual([...m.tensors.keys()].sort(), ['L0.down', 'L0.o', 'L1.down']);
  assert.equal(m.nLayers, 2);
});

test('SeqReader crosses chunk boundaries and skips without fetching', async () => {
  const buf = new Uint8Array(5000).map((_, i) => i & 255);
  const src = new BufferSource(buf);
  const r = new SeqReader(src, 0, 16);
  assert.equal(await r.u8(), 0);
  await r.skip(3000);
  assert.equal(await r.u8(), (3001) & 255);
  const b = await r.bytes(100);
  assert.equal(b[99], (3002 + 99) & 255);
  assert.ok(src.bytesRead < 1500, `read ${src.bytesRead} bytes`);
});

test('sketch f16 round trip keeps cosines to 1e-3', () => {
  const r = rng(3);
  const v = gaussian(r, 2048);
  let n = 0; v.forEach((x) => (n += x * x)); v.forEach((x, i) => (v[i] = x / Math.sqrt(n)));
  const w = decodeSketch(encodeSketch(v));
  let d = 0; for (let i = 0; i < v.length; i++) d += v[i] * w[i];
  assert.ok(1 - d < 1e-6, `1-cos ${1 - d}`);
});

test('f32ToF16 rounds to nearest even and saturates', () => {
  for (const x of [0, 1, -2.5, 65504, 1e-5, 3.14159, -0.00006103515625]) assert.ok(Math.abs(f16ToF32(f32ToF16(x)) - x) <= Math.abs(x) * 2 ** -11 + 1e-7, String(x));
  assert.equal(f16ToF32(f32ToF16(1e6)), Infinity);
});
