// Human-readable verdicts.
import type { Verdict, Candidate } from './match.ts';

const name = (c: Candidate) => `${c.ref.id}@${c.ref.sha.slice(0, 7)}`;
export const fmtDist = (d: number) => (d < 1e-6 ? '<1e-6' : d.toExponential(1));

export function describe(v: Verdict): string[] {
  const L: string[] = [];
  switch (v.status) {
    case 'no-comparable-reference':
      L.push('No reference with the same architecture shape; cannot say anything about lineage.');
      break;
    case 'unrelated':
      L.push(`Shares no weights with any of ${v.comparable} same-shape references (best cos ${v.best!.cos.toFixed(3)}, related needs >= 0.1).`);
      break;
    case 'exact':
      L.push(`Same checkpoint as ${name(v.best!)} at all probed slices: distance ${fmtDist(v.best!.dist)} is within quantization noise (${fmtDist(v.noise)})${Number.isFinite(v.z) ? `, and every related sibling is ruled out by >= ${v.z.toFixed(1)} standard errors` : ''}.`);
      L.push(`Probe-level verdict: an edit confined to a few layers can sit between probes; \`modelprint deep\` checks every layer.`);
      break;
    case 'ambiguous':
      if (v.lossyPair) L.push(`Within the combined quantization noise of ${name(v.best!)} (distance ${fmtDist(v.best!.dist)}), but both files are quantized, so a small fine-tune could hide in that noise. Same family; checkpoint not determined.`);
      else L.push(`Within quantization noise of ${name(v.best!)}, but cannot be told apart from: ${v.tied.map(name).join(', ')} at this precision.`);
      break;
    case 'merge':
      L.push(`Looks like a blend: ${(1 - v.merge!.alpha).toFixed(2)} x ${name(v.merge!.a)} + ${v.merge!.alpha.toFixed(2)} x ${name(v.merge!.b)} explains ${(v.merge!.gain * 100).toFixed(0)}% of the distance to the nearest parent.`);
      break;
    case 'derived':
      L.push(`Shares weights with ${name(v.best!)}, its nearest reference (cos ${v.best!.cos.toFixed(4)}, distance ${fmtDist(v.best!.dist)} vs quantization noise ${fmtDist(v.noise)}), but differs beyond quantization noise: a fine-tune, edit or sibling, not a plain conversion. Which one came first is not something weights can tell.`);
      if (v.tied.length) L.push(`Nearest-checkpoint call is not separable from: ${v.tied.map(name).join(', ')}.`);
      break;
  }
  if (v.related.length > 1) L.push(`Related references: ${v.related.slice(0, 6).map((c) => `${c.ref.id} (${c.cos.toFixed(3)})`).join(', ')}`);
  return L;
}
