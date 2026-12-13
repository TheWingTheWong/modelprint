// Identification: which reference does a fingerprint descend from, and is it the same checkpoint?

import { compare, SKETCH_K,                              } from './fingerprint.js';
import { RELATED_COS, QUANT_NOISE, EXACT_FACTOR, EXACT_FACTOR_BY_TYPE, Z_MIN, MERGE_GAIN, MERGE_ALPHA_MIN } from './thresholds.js';

                                                                                

                                                                  

                          
                                                                                                
                   
                                                              
                       
                                                                  
                    
                                                                                       
            
                                                                      
                                                                               
                      
                     
 

function slicesByKey(fp             )                     {
  return new Map(fp.slices.map((s) => [`${s.key}|${s.rows}x${s.cols}`, s]));
}

/** Largest distance still called "same checkpoint" for this fingerprint: noise x per-type factor (median slice). */
export function exactBound(fp             )         {
  const v = fp.slices.map((s) => (QUANT_NOISE[s.storage] ?? 6e-2) * (EXACT_FACTOR_BY_TYPE[s.storage] ?? EXACT_FACTOR)).sort((a, b) => a - b);
  return v[v.length >> 1];
}

/** Expected 1-cos from quantization for this fingerprint (median over slices of the per-type bound). */
export function expectedNoise(fp             )         {
  const v = fp.slices.map((s) => QUANT_NOISE[s.storage] ?? 6e-2).sort((a, b) => a - b);
  return v[v.length >> 1];
}

/**
 * Sibling projection test: with Q = A + noise, t = <Q-A, B-A>/|B-A|^2 is ~0, with Q = B + noise it is ~1.
 * Returns t and its standard error estimated from the residual |Q-A| (CountSketch inner-product variance).
 */
export function projection(q             , a             , b             )                            {
  const A = slicesByKey(a), B = slicesByKey(b);
  let num = 0, den = 0, v = 0;
  for (const s of q.slices) {
    const k = `${s.key}|${s.rows}x${s.cols}`;
    const sa = A.get(k), sb = B.get(k);
    if (!sa || !sb) continue;
    let qa2 = 0, ba2 = 0, dot = 0;
    for (let i = 0; i < s.sketch.length; i++) {
      const qa = s.sketch[i] - sa.sketch[i], ba = sb.sketch[i] - sa.sketch[i];
      qa2 += qa * qa; ba2 += ba * ba; dot += qa * ba;
    }
    num += dot; den += ba2; v += (qa2 * ba2) / s.sketch.length;
  }
  if (den <= 0) return { t: 0, se: Infinity };
  return { t: num / den, se: Math.sqrt(v) / den };
}

/** Least-squares mixing weight of Q between parents A and B, and the share of distance it explains. */
export function mergeFit(q             , a             , b             )                                  {
  const { t } = projection(q, a, b);
  const A = slicesByKey(a), B = slicesByKey(b);
  let dA = 0, dFit = 0;
  for (const s of q.slices) {
    const k = `${s.key}|${s.rows}x${s.cols}`;
    const sa = A.get(k), sb = B.get(k);
    if (!sa || !sb) continue;
    for (let i = 0; i < s.sketch.length; i++) {
      const qa = s.sketch[i] - sa.sketch[i], ba = sb.sketch[i] - sa.sketch[i];
      dA += qa * qa;
      const r = qa - t * ba;
      dFit += r * r;
    }
  }
  return { alpha: t, gain: dA > 0 ? 1 - dFit / dA : 0 };
}

export function identify(q             , refs       )          {
  const noise = expectedNoise(q);
  const cands              = [];
  let comparable = 0;
  for (const r of refs) {
    const c = compare(q, r.fp);
    if (!c.comparable) continue;
    comparable++;
    cands.push({ ref: r, cos: c.median, dist: 1 - c.median });
  }
  const base = { noise, tied: []               , z: 0, comparable };
  if (!comparable) return { ...base, status: 'no-comparable-reference', related: [] };
  const related = cands.filter((c) => c.cos >= RELATED_COS).sort((x, y) => y.cos - x.cos);
  if (!related.length) return { ...base, status: 'unrelated', related, best: cands.sort((x, y) => y.cos - x.cos)[0] };
  const best = related[0];
  // Projection test against every other related reference that is not the same checkpoint as best.
  const tied              = [];
  let z = Infinity;
  for (const c of related.slice(1)) {
    if (sameCheckpoint(best.ref.fp, c.ref.fp)) continue; // duplicates/mirrors of the same weights
    const { t, se } = projection(q, best.ref.fp, c.ref.fp);
    const zz = (0.5 - t) / se;
    z = Math.min(z, zz);
    if (zz < Z_MIN) tied.push(c);
  }
  // both sides contribute quantization noise (an FP8 or GGUF reference is itself quantized)
  const refNoise = expectedNoise(best.ref.fp);
  const exact = best.dist <= Math.max(exactBound(q), exactBound(best.ref.fp));
  // Two lossy files (e.g. FP8 vs NVFP4, or two GGUF quants) can hide a real fine-tune inside their combined
  // quantization noise; only call them the same checkpoint if one side is (near) lossless or they agree exactly.
  const bothLossy = Math.min(noise, refNoise) > 1e-5 && best.dist > 1e-6;
  if (exact && bothLossy) return { ...base, status: 'ambiguous', best, related, tied, z, lossyPair: true }           ;
  if (exact && !tied.length) return { ...base, status: 'exact', best, related, z };
  if (exact) return { ...base, status: 'ambiguous', best, related, tied, z };
  // Not a pure quantization of any reference: further-trained descendant, or a merge of two references.
  let merge                  ;
  for (const c of related.slice(1, 6)) {
    if (sameCheckpoint(best.ref.fp, c.ref.fp)) continue;
    const m = mergeFit(q, best.ref.fp, c.ref.fp);
    if (m.gain >= MERGE_GAIN && m.alpha > MERGE_ALPHA_MIN && m.alpha < 1 - MERGE_ALPHA_MIN && (!merge || m.gain > merge.gain))
      merge = { a: best, b: c, alpha: m.alpha, gain: m.gain };
  }
  if (merge) return { ...base, status: 'merge', best, related, merge, z };
  return { ...base, status: 'derived', best, related, tied, z };
}

/** Two references hold the same weights (up to F16/BF16 storage) — mirrors, re-uploads. */
export function sameCheckpoint(a             , b             )          {
  const c = compare(a, b);
  return c.comparable && 1 - c.median <= Math.max(exactBound(a), exactBound(b));
}

export const _test = { SKETCH_K };
