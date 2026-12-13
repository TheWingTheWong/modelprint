import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { BufferSource } from '../src/source.ts';
import { parseTorchZip, readTorchRows, unpickle, tensorsFromState } from '../src/torchzip.ts';
import { fromTorch } from '../src/model.ts';

const bin = new Uint8Array(readFileSync(new URL('./fixtures/tiny.bin', import.meta.url)));
const expected = JSON.parse(readFileSync(new URL('./fixtures/tiny.json', import.meta.url), 'utf8'));

test('torch.save zip: tensors read by range match torch (bf16, f16, f32, storage offset)', async () => {
  const f = await parseTorchZip(new BufferSource(bin), bin.length);
  assert.equal(f.tensors.size, 4);
  for (const [name, vals] of Object.entries(expected) as [string, number[]][]) {
    const t = f.tensors.get(name)!;
    const got = await readTorchRows(f, name, 0, t.shape[0]);
    assert.deepEqual([...got], vals.map((v) => Math.fround(v)), name);
  }
  const m = await fromTorch([f]);
  assert.deepEqual([...m.tensors.keys()].sort(), ['L0.down', 'L0.o', 'L1.down', 'L1.o']);
});

test('pickle VM never executes: a REDUCE of os.system stays symbolic and yields no tensors', () => {
  // protocol 2: GLOBAL 'os system', ('echo pwned',) REDUCE, STOP
  const enc = new TextEncoder();
  const p = [0x80, 2, 0x63, ...enc.encode('os\nsystem\n'), 0x8c, 10, ...enc.encode('echo pwned'), 0x85, 0x52, 0x2e];
  const v = unpickle(new Uint8Array(p)) as any;
  assert.equal(v.call.global, 'os.system');
  assert.throws(() => tensorsFromState(v), /state dict not found/);
});
