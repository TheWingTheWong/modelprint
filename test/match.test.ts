import { test } from 'node:test';
import assert from 'node:assert/strict';
import { fingerprint, compare, canonicalize, countSketch, dot } from '../src/fingerprint.ts';
import { identify, projection } from '../src/match.ts';
import { rng, gaussian, memModel } from './helpers.ts';

const H = 64, FF = 512, NL = 4;
type Layers = { down: Float32Array; o: Float32Array }[];
const r = rng(42);
const randomModel = (): Layers => Array.from({ length: NL }, () => ({ down: gaussian(r, H * FF, 0.02), o: gaussian(r, H * H, 0.02) }));
const add = (a: Layers, b: Layers, s = 1): Layers => a.map((l, i) => ({ down: l.down.map((v, j) => v + s * b[i].down[j]), o: l.o.map((v, j) => v + s * b[i].o[j]) }));
const lerp = (a: Layers, b: Layers, t: number): Layers => a.map((l, i) => ({ down: l.down.map((v, j) => (1 - t) * v + t * b[i].down[j]), o: l.o.map((v, j) => (1 - t) * v + t * b[i].o[j]) }));
const scaleNoise = (a: Layers, rel: number): Layers => add(a, a.map((l) => ({ down: gaussian(r, l.down.length, 0.02 * rel), o: gaussian(r, l.o.length, 0.02 * rel) })));
const fp = (l: Layers) => fingerprint(memModel(l, { hidden: H, ff: FF }));
const ref = async (id: string, l: Layers) => ({ id, sha: '0'.repeat(40), fp: await fp(l) });

test('canonicalization makes fingerprints invariant to row and column rescaling', () => {
  const R = 64, C = 256;
  const x = gaussian(r, R * C);
  const y = x.slice();
  const rs = Array.from({ length: R }, () => Math.exp(r.n()));
  const cs = Array.from({ length: C }, () => Math.exp(r.n()));
  for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) y[i * C + j] *= rs[i] * cs[j];
  canonicalize(x, R, C, 8); canonicalize(y, R, C, 8);
  const c = dot(countSketch(x, 's'), countSketch(y, 's'));
  assert.ok(c > 0.999, `cos ${c}`);
});

test('CountSketch: unrelated vectors ~0, identical 1, inner products preserved on average', () => {
  const a = gaussian(r, 40000), b = gaussian(r, 40000);
  const near = a.map((v, i) => v + 0.3 * b[i]);
  const true_ = dot(a, near) / Math.sqrt(dot(a, a) * dot(near, near));
  let sum = 0;
  for (let s = 0; s < 20; s++) sum += dot(countSketch(a, `k${s}`), countSketch(near, `k${s}`));
  assert.ok(Math.abs(sum / 20 - true_) < 0.01, `${sum / 20} vs ${true_}`);
  assert.ok(Math.abs(dot(countSketch(a, 'x'), countSketch(b, 'x'))) < 0.1);
});

test('identify: quantized copy -> exact; sibling ruled out; fine-tune -> derived; stranger -> unrelated; blend -> merge', async () => {
  const base = randomModel();
  const instruct = add(base, randomModel(), 0.08); // ~0.3% (1-cos) away, like a chat fine-tune
  const coder = add(base, randomModel(), 0.6); // continued pretraining
  const stranger = randomModel();
  const refs = [await ref('base', base), await ref('instruct', instruct), await ref('coder', coder)];

  // F32 storage noise bound is 2e-6; emulate quantization by labelling the slices Q4_K-like below
  const quantized = await fp(scaleNoise(instruct, 0.05));
  quantized.slices.forEach((s) => (s.storage = 'Q4_K'));
  const v1 = identify(quantized, refs);
  assert.equal(v1.status, 'exact');
  assert.equal(v1.best!.ref.id, 'instruct');
  assert.ok(v1.z > 4);

  const tuned = identify(await fp(add(instruct, randomModel(), 0.05)), refs);
  assert.equal(tuned.status, 'derived');
  assert.equal(tuned.best!.ref.id, 'instruct');

  assert.equal(identify(await fp(stranger), refs).status, 'unrelated');

  const blend = identify(await fp(lerp(instruct, coder, 0.4)), refs);
  assert.equal(blend.status, 'merge', JSON.stringify({ s: blend.status, b: blend.best?.ref.id }));
  assert.ok(Math.abs(Math.min(blend.merge!.alpha, 1 - blend.merge!.alpha) - 0.4) < 0.08, `alpha ${blend.merge!.alpha}`);
});

test('projection test: t ~ 0 at A, ~ 1 at B, with a usable standard error', async () => {
  const a = randomModel();
  const b = add(a, randomModel(), 0.05);
  const fa = await fp(a), fb = await fp(b);
  const qb = await fp(scaleNoise(b, 0.05));
  const p = projection(qb, fa, fb);
  assert.ok(Math.abs(p.t - 1) < 6 * p.se + 0.05, JSON.stringify(p));
  const qa = await fp(scaleNoise(a, 0.05));
  const p2 = projection(qa, fa, fb);
  assert.ok(Math.abs(p2.t) < 6 * p2.se + 0.05, JSON.stringify(p2));
});

test('different shapes are not comparable', async () => {
  const a = await fp(randomModel());
  const b = await fingerprint(memModel(Array.from({ length: 3 }, () => ({ down: gaussian(r, H * FF), o: gaussian(r, H * H) })), { hidden: H, ff: FF }));
  assert.equal(compare(a, b).comparable, false);
  assert.equal(identify(b, [{ id: 'a', sha: 'x', fp: a }]).status, 'no-comparable-reference');
});

test('probe selection: nearest layer with the tensor, variant recorded in the key', async () => {
  const { probeKeys } = await import('../src/fingerprint.ts');
  const view = { rows: 4, cols: 8, storage: 'F32', read: async () => new Float32Array(32) };
  const tensors = new Map<string, typeof view>();
  for (let l = 0; l < 8; l++) {
    tensors.set(`L${l}.down_sh`, view); // MoE: no dense down anywhere
    if (l % 4 === 3) tensors.set(`L${l}.o`, view); // hybrid: full attention only every 4th layer
    else tensors.set(`L${l}.o_lin`, view);
  }
  const m = { format: 'gguf', arch: 't', nLayers: 8, tensors, sources: [] } as any;
  const keys = probeKeys(m, 'A');
  assert.deepEqual(keys.map((k) => k.canon), ['L2.down_sh', 'L3.o', 'L4.down_sh', 'L3.o', 'L6.down_sh', 'L7.o']);
  assert.equal(keys[1].key, '25%.o@L3');
  assert.equal(keys[0].key, '25%.down_sh');
});
