// Quantization noise per storage type: per-slice (1 - cos) between a quantized file and its F16 source.
import { fileSource } from '../src/source.ts';
import { openFile } from '../src/model.ts';
import { fingerprint, dot } from '../src/fingerprint.ts';

const [ref, ...files] = process.argv.slice(2);
const R = await fingerprint(await openFile(await fileSource(ref)));
const rm = new Map(R.slices.map((s) => [s.key, s]));
const byType = new Map<string, number[]>();
for (const f of files) {
  const Q = await fingerprint(await openFile(await fileSource(f)));
  for (const s of Q.slices) {
    const d = 1 - dot(s.sketch, rm.get(s.key)!.sketch);
    const a = byType.get(s.storage) ?? [];
    a.push(d);
    byType.set(s.storage, a);
  }
}
for (const [t, a] of [...byType].sort((x, y) => Math.max(...x[1]) - Math.max(...y[1])))
  console.log(t.padEnd(8), `n=${a.length}`, `min ${Math.min(...a).toExponential(2)} max ${Math.max(...a).toExponential(2)}`);
