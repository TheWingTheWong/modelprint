// Is OLMo-2-0425-1B@main a permutation of the Instruct model's lineage? Row and column permutation tests on
// layer 8 o_proj: (1) best |cos| of each Instruct row against every row of main (row permutation),
// (2) cosine between off-diagonal Gram entries of the first 64 rows (column permutation leaves X X^T unchanged).
import { openRepo } from '../src/hf.ts';
const [main, inst] = await Promise.all([openRepo('allenai/OLMo-2-0425-1B'), openRepo('allenai/OLMo-2-0425-1B-Instruct')]);
const tm = main.model!.tensors.get('L8.o')!, ti = inst.model!.tensors.get('L8.o')!;
const C = tm.cols;
const A = await tm.read(0, tm.rows), B = await ti.read(0, 64);
const norm = (x: Float32Array, r: number) => { let s = 0; for (let j = 0; j < C; j++) s += x[r * C + j] ** 2; return Math.sqrt(s); };
const best: number[] = [];
for (let i = 0; i < 64; i++) {
  const nb = norm(B, i); let m = 0;
  for (let k = 0; k < tm.rows; k++) { let d = 0; for (let j = 0; j < C; j++) d += B[i * C + j] * A[k * C + j]; m = Math.max(m, Math.abs(d) / (nb * norm(A, k))); }
  best.push(m);
}
best.sort((a, b) => a - b);
const gram = (X: Float32Array) => { const g: number[] = []; for (let i = 0; i < 64; i++) for (let k = i + 1; k < 64; k++) { let d = 0; for (let j = 0; j < C; j++) d += X[i * C + j] * X[k * C + j]; g.push(d); } return g; };
const ga = gram(A), gb = gram(B);
let xy = 0, xx = 0, yy = 0; for (let i = 0; i < ga.length; i++) { xy += ga[i] * gb[i]; xx += ga[i] ** 2; yy += gb[i] ** 2; }
console.log(`main@${main.info.sha.slice(0, 7)} vs Instruct@${inst.info.sha.slice(0, 7)}, layer 8 o_proj (${tm.rows}x${C})`);
console.log(`row-permutation test: best |cos| per Instruct row: median ${best[32].toFixed(3)}, max ${best[63].toFixed(3)} (a permuted copy would give 1.000)`);
console.log(`column-permutation test: Gram off-diagonal cosine ${(xy / Math.sqrt(xx * yy)).toFixed(3)} (a column-permuted copy would give 1.000)`);
