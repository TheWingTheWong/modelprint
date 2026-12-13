import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dequantize, TYPE_NAME } from '../src/quant.ts';
import { decodeBF16, decodeF16, f16ToF32 } from '../src/f16.ts';

const buf = readFileSync(new URL('./fixtures/quant.bin', import.meta.url));
const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);

function ulps(a: number, b: number): number {
  const f = new Float32Array([a, b]);
  const i = new Int32Array(f.buffer);
  const ia = i[0] < 0 ? 0x80000000 - i[0] : i[0];
  const ib = i[1] < 0 ? 0x80000000 - i[1] : i[1];
  return Math.abs(ia - ib);
}

const cases: { type: number; n: number; raw: Uint8Array; exp: Float32Array }[] = [];
for (let o = 0; o < buf.length; ) {
  const type = dv.getUint32(o, true), n = dv.getUint32(o + 4, true), nb = dv.getUint32(o + 8, true);
  o += 12;
  const raw = new Uint8Array(buf.buffer, buf.byteOffset + o, nb);
  o += nb;
  const exp = new Float32Array(buf.buffer.slice(buf.byteOffset + o, buf.byteOffset + o + 4 * n));
  o += 4 * n;
  cases.push({ type, n, raw, exp });
}

test('fixture file covers every supported quantized type', () => {
  assert.equal(cases.length, 19);
});

for (const c of cases) {
  test(`dequantize ${TYPE_NAME[c.type]} matches gguf-py bit for bit`, () => {
    const got = dequantize(c.type, c.raw, c.n);
    let worst = 0, bad = 0;
    for (let i = 0; i < c.n; i++) {
      const u = ulps(got[i], c.exp[i]);
      if (u > 0) bad++;
      worst = Math.max(worst, u);
    }
    assert.equal(bad, 0, `${bad}/${c.n} elements differ, worst ${worst} ulp`);
  });
}

test('f16 decoding: specials and subnormals', () => {
  assert.equal(f16ToF32(0x3c00), 1);
  assert.equal(f16ToF32(0xc000), -2);
  assert.equal(f16ToF32(0x0001), 2 ** -24);
  assert.equal(f16ToF32(0x7c00), Infinity);
  assert.ok(Number.isNaN(f16ToF32(0x7e00)));
  const b = new Uint8Array([0x00, 0x3c, 0x00, 0xbc]);
  assert.deepEqual([...decodeF16(b, 2)], [1, -1]);
  const bf = new Uint8Array([0x80, 0x3f, 0x40, 0xc0]); // 1.0, -3.0 in bf16
  assert.deepEqual([...decodeBF16(bf, 2)], [1, -3]);
});
