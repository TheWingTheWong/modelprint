// Ground-truth benchmark. Labels never come from model cards:
//  1 own      : my own llama-quantize outputs of pinned parents (bench/own-quants.sh) -> expect "exact <parent>"
//  2 gold     : third-party GGUF repos whose Q8_0 probe rows are bit-identical to my own Q8_0 of the parent
//  3 lineage  : vendor fine-tunes with documented parents (parent in refs, the model itself excluded)
//  4 null     : documented independent training runs with identical shapes -> expect "unrelated"
// Families are split: tune (Qwen, SmolLM) fixed the thresholds in src/thresholds.ts; test families were
// scored only after those were frozen. Writes bench/results/accuracy.json and accuracy.md.
import { readFile, readdir, writeFile } from 'node:fs/promises';
import { cachedFingerprint } from '../src/cache.ts';
import { fromJSON } from '../src/fpio.ts';
import { identify, sameCheckpoint, type Ref } from '../src/match.ts';
import { compare, type Fingerprint } from '../src/fingerprint.ts';
import { openRepo } from '../src/hf.ts';
import { fingerprint } from '../src/fingerprint.ts';
import { rawHash } from './rawhash.ts';

const RES = new URL('./results/', import.meta.url);
const TUNE = /^(Qwen|HuggingFaceTB|deepseek-ai\/DeepSeek-R1-Distill-Qwen)/;
const split = (id: string) => (TUNE.test(id) ? 'tune' : 'test');
const OLMO = 'allenai/OLMo-2-0425-1B';
const ST1 = `${OLMO}@stage1-step1907359-tokens4001B`, ING = (i: number) => `${OLMO}@stage2-ingredient${i}-step23852-tokens51B`;

// Reference checkpoints available to the matcher in sections 1-3 (vendor uploads, pinned on read).
const REFS = [
  'Qwen/Qwen2.5-0.5B', 'Qwen/Qwen2.5-0.5B-Instruct', 'Qwen/Qwen2.5-Coder-0.5B', 'Qwen/Qwen2.5-Coder-0.5B-Instruct', 'Qwen/Qwen2-0.5B', 'Qwen/Qwen2-0.5B-Instruct',
  'Qwen/Qwen2.5-1.5B', 'Qwen/Qwen2.5-1.5B-Instruct', 'Qwen/Qwen2.5-Math-1.5B', 'Qwen/Qwen2.5-Math-1.5B-Instruct', 'Qwen/Qwen2.5-Coder-1.5B', 'Qwen/Qwen2.5-Coder-1.5B-Instruct', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B', 'Qwen/Qwen2-1.5B', 'Qwen/Qwen2-1.5B-Instruct',
  'HuggingFaceTB/SmolLM2-135M', 'HuggingFaceTB/SmolLM2-135M-Instruct', 'HuggingFaceTB/SmolLM-135M', 'HuggingFaceTB/SmolLM-135M-Instruct', 'HuggingFaceTB/SmolLM2-360M', 'HuggingFaceTB/SmolLM2-360M-Instruct', 'HuggingFaceTB/SmolLM-360M', 'HuggingFaceTB/SmolLM-360M-Instruct', 'HuggingFaceTB/SmolLM2-1.7B', 'HuggingFaceTB/SmolLM2-1.7B-Instruct',
  'TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T', 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
  'unsloth/Llama-3.2-1B', 'unsloth/Llama-3.2-1B-Instruct', 'unsloth/Llama-3.2-3B', 'unsloth/Llama-3.2-3B-Instruct',
  OLMO, ST1, ING(1), ING(2), ING(3), `${OLMO}-Instruct`,
  'EleutherAI/pythia-410m', 'EleutherAI/pythia-410m-deduped',
];

// Section 3: documented parent of each fine-tune (cards/papers/tech reports, cited in bench/README.md).
const LINEAGE: [string, string][] = [
  ['Qwen/Qwen2.5-0.5B-Instruct', 'Qwen/Qwen2.5-0.5B'], ['Qwen/Qwen2.5-Coder-0.5B-Instruct', 'Qwen/Qwen2.5-Coder-0.5B'], ['Qwen/Qwen2-0.5B-Instruct', 'Qwen/Qwen2-0.5B'],
  ['Qwen/Qwen2.5-1.5B-Instruct', 'Qwen/Qwen2.5-1.5B'], ['Qwen/Qwen2.5-Math-1.5B-Instruct', 'Qwen/Qwen2.5-Math-1.5B'], ['Qwen/Qwen2.5-Coder-1.5B-Instruct', 'Qwen/Qwen2.5-Coder-1.5B'],
  ['deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B', 'Qwen/Qwen2.5-Math-1.5B'], ['Qwen/Qwen2-1.5B-Instruct', 'Qwen/Qwen2-1.5B'],
  ['Qwen/Qwen2.5-Coder-0.5B', 'Qwen/Qwen2.5-0.5B'], ['Qwen/Qwen2.5-Coder-1.5B', 'Qwen/Qwen2.5-1.5B'], ['Qwen/Qwen2.5-Math-1.5B', 'Qwen/Qwen2.5-1.5B'],
  ['HuggingFaceTB/SmolLM2-135M-Instruct', 'HuggingFaceTB/SmolLM2-135M'], ['HuggingFaceTB/SmolLM2-360M-Instruct', 'HuggingFaceTB/SmolLM2-360M'], ['HuggingFaceTB/SmolLM2-1.7B-Instruct', 'HuggingFaceTB/SmolLM2-1.7B'],
  ['HuggingFaceTB/SmolLM-135M-Instruct', 'HuggingFaceTB/SmolLM-135M'], ['HuggingFaceTB/SmolLM-360M-Instruct', 'HuggingFaceTB/SmolLM-360M'],
  ['TinyLlama/TinyLlama-1.1B-Chat-v1.0', 'TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T'],
  ['unsloth/Llama-3.2-1B-Instruct', 'unsloth/Llama-3.2-1B'], ['unsloth/Llama-3.2-3B-Instruct', 'unsloth/Llama-3.2-3B'],
  [`${OLMO}-Instruct`, ING(3)], [ING(1), ST1], [ING(2), ST1], [ING(3), ST1],
];

// Section 4: groups of independent runs with identical shapes (any cross-group pair is a null pair).
const NULL_GROUPS: { split: 'tune' | 'test'; why: string; groups: string[][] }[] = [
  { split: 'tune', why: 'Qwen2 vs Qwen2.5 (Qwen2.5 report: new 18T-token pretraining)', groups: [['Qwen/Qwen2-0.5B', 'Qwen/Qwen2-0.5B-Instruct'], ['Qwen/Qwen2.5-0.5B', 'Qwen/Qwen2.5-0.5B-Instruct', 'Qwen/Qwen2.5-Coder-0.5B']] },
  { split: 'tune', why: 'Qwen2 vs Qwen2.5 1.5B', groups: [['Qwen/Qwen2-1.5B', 'Qwen/Qwen2-1.5B-Instruct'], ['Qwen/Qwen2.5-1.5B', 'Qwen/Qwen2.5-1.5B-Instruct', 'Qwen/Qwen2.5-Math-1.5B']] },
  { split: 'tune', why: 'SmolLM vs SmolLM2 (SmolLM2 paper: trained from scratch)', groups: [['HuggingFaceTB/SmolLM-135M', 'HuggingFaceTB/SmolLM-135M-Instruct'], ['HuggingFaceTB/SmolLM2-135M', 'HuggingFaceTB/SmolLM2-135M-Instruct']] },
  { split: 'tune', why: 'SmolLM vs SmolLM2 360M', groups: [['HuggingFaceTB/SmolLM-360M', 'HuggingFaceTB/SmolLM-360M-Instruct'], ['HuggingFaceTB/SmolLM2-360M', 'HuggingFaceTB/SmolLM2-360M-Instruct']] },
  { split: 'test', why: 'PolyPythias: independent seeds (init + data order), 14m', groups: [1, 2, 3, 4, 5, 6, 7, 8, 9].map((s) => [`EleutherAI/pythia-14m-seed${s}`]) },
  { split: 'test', why: 'PolyPythias: independent seeds (init + data order), 31m', groups: [1, 2, 3, 4, 5, 6, 7, 8, 9].map((s) => [`EleutherAI/pythia-31m-seed${s}`]) },
  { split: 'test', why: 'PolyPythias: independent seeds (init + data order), 70m', groups: [1, 2, 3, 4, 5, 6, 7, 8, 9].map((s) => [`EleutherAI/pythia-70m-seed${s}`]) },
  { split: 'test', why: 'PolyPythias: independent seeds (init + data order), 160m', groups: [1, 2, 3, 4, 5, 6, 7, 8, 9].map((s) => [`EleutherAI/pythia-160m-seed${s}`]) },
  { split: 'test', why: 'PolyPythias: independent seeds (init + data order), 410m', groups: [1, 2, 3, 4, 5, 6, 7, 8, 9].map((s) => [`EleutherAI/pythia-410m-seed${s}`]) },
  { split: 'test', why: 'OLMo-2-0425-1B lineage vs Meta Llama-3.2-1B (identical shapes, different labs)', groups: [[ST1, ING(3), `${OLMO}-Instruct`], ['unsloth/Llama-3.2-1B', 'unsloth/Llama-3.2-1B-Instruct']] },
];
// Measured only (shared initialization, different data order): reported, never used as labels.
const MEASURED: [string, string][] = [
  ...[1, 2, 3].map((s) => [`EleutherAI/pythia-160m-data-seed${s}`, 'EleutherAI/pythia-160m'] as [string, string]),
  ...[1, 2, 3].map((s) => [`EleutherAI/pythia-160m-weight-seed${s}`, 'EleutherAI/pythia-160m'] as [string, string]),
];

const fps = new Map<string, Ref>();
async function fp(id: string): Promise<Ref | undefined> {
  if (fps.has(id)) return fps.get(id);
  const r = await cachedFingerprint(id);
  if (!r.fp) { console.warn(`no fingerprint for ${id}: ${r.error}`); return undefined; }
  const ref = { id, sha: r.sha, file: r.file, fp: r.fp };
  fps.set(id, ref);
  return ref;
}

type Case = { section: string; split: string; query: string; quant?: string; truth: string; status: string; best?: string; correct: boolean; safe: boolean; z?: number; dist?: number; cos?: number; noise?: number };
const cases: Case[] = [];
const refsAll = (await Promise.all(REFS.map(fp))).filter(Boolean) as Ref[];
const sameAs = (a: string, b: string) => { const x = fps.get(a), y = fps.get(b); return !!x && !!y && sameCheckpoint(x.fp, y.fp); };

// 1 own quants
const ownDirs = await readdir(new URL('own/', RES)).catch(() => [] as string[]);
const own: { parent: string; sha: string; q8RawHash: string }[] = [];
for (const d of ownDirs) {
  let j;
  try { j = JSON.parse(await readFile(new URL(`own/${d}/fps.json`, RES), 'utf8')); } catch { continue; } // still being built
  own.push(j);
  for (const [type, f] of Object.entries(j.files) as [string, any][]) {
    const q = fromJSON(f.A);
    const v = identify(q, refsAll);
    const best = v.best?.ref.id ?? '';
    const ok = (v.status === 'exact') && (best === j.parent || sameAs(best, j.parent));
    cases.push({ section: 'own', split: split(j.parent), query: `own ${type} of ${j.parent}`, quant: type, truth: j.parent, status: v.status, best, correct: ok, safe: ok || v.status === 'ambiguous', z: v.z, dist: v.best?.dist, noise: v.noise });
  }
}

// 2 third-party gold: GGUF repos declaring base_model:quantized:<parent>, Q8_0 bit-identical to mine
const goldLog: { repo: string; parent: string; verified: boolean | string }[] = [];
for (const o of own) {
  const res = await fetch(`https://huggingface.co/api/models?filter=base_model:quantized:${o.parent.replace(/^unsloth\//, 'meta-llama/')}&filter=gguf&sort=downloads&direction=-1&limit=8`);
  const repos = ((await res.json()) as any[]).map((m) => m.id);
  for (const repo of repos) {
    let info;
    try { info = await openRepo(repo, 'main', {}); } catch (e) { goldLog.push({ repo, parent: o.parent, verified: `error ${e}` }); continue; }
    const files = info.info.siblings.map((s) => s.rfilename).filter((f) => f.endsWith('.gguf') && !/mmproj|-of-\d{5}/i.test(f));
    const q8 = files.find((f) => /q8_0/i.test(f));
    if (!q8) { goldLog.push({ repo, parent: o.parent, verified: 'no Q8_0 file to verify' }); continue; }
    let h = '';
    try { h = (await rawHash(`${repo}@${info.info.sha}:${q8}`)).hash; } catch (e) { goldLog.push({ repo, parent: o.parent, verified: `error ${e}` }); continue; }
    const verified = h === o.q8RawHash;
    if (!verified) {
      // not gold: still report what modelprint says about the repo's Q8_0 file (hand-audit list)
      const r = await cachedFingerprint(`${repo}@${info.info.sha}:${q8}`);
      const v = r.fp ? identify(r.fp, refsAll) : undefined;
      goldLog.push({ repo, parent: o.parent, verified, verdict: v ? `${v.status} ${v.best?.ref.id ?? ''} cos ${v.best?.cos.toFixed(4)}` : r.error } as any);
      continue;
    }
    goldLog.push({ repo, parent: o.parent, verified });
    for (const f of files) {
      try {
        let r = await cachedFingerprint(`${repo}@${info.info.sha}:${f}`);
        for (let t = 0; t < 3 && r.error && /(HTTP|API) (429|5\d\d)/.test(r.error); t++) { await new Promise((ok) => setTimeout(ok, 60000)); r = await cachedFingerprint(`${repo}@${info.info.sha}:${f}`); }
        if (!r.fp) { cases.push({ section: 'gold', split: split(o.parent), query: `${repo}:${f}`, quant: f, truth: o.parent, status: `unsupported (${r.error?.slice(0, 60)})`, correct: false, safe: true }); continue; }
        const v = identify(r.fp, refsAll);
        const best = v.best?.ref.id ?? '';
        const ok = v.status === 'exact' && (best === o.parent || sameAs(best, o.parent));
        cases.push({ section: 'gold', split: split(o.parent), query: `${repo}:${f}`, quant: r.fp.fileType ?? f, truth: o.parent, status: v.status, best, correct: ok, safe: ok || v.status === 'ambiguous', z: v.z, dist: v.best?.dist, noise: v.noise });
      } catch (e) { console.warn(`${repo}:${f}: ${e}`); }
    }
  }
}

// 3 lineage (the query's documented descendants are removed from the references: otherwise the nearest
// checkpoint is often the query's own child, e.g. Coder -> Coder-Instruct)
const desc = (id: string): string[] => LINEAGE.filter(([, p]) => p === id).flatMap(([c]) => [c, ...desc(c)]);
for (const [child, parent] of LINEAGE) {
  const q = await fp(child), p = await fp(parent);
  if (!q || !p) continue;
  const drop = new Set([child, ...desc(child)]);
  const refs = refsAll.filter((r) => !drop.has(r.id) && !sameCheckpoint(r.fp, q.fp));
  const v = identify(q.fp, refs);
  const best = v.best?.ref.id ?? '';
  const ok = (v.status === 'derived' || v.status === 'exact' || v.status === 'merge') && best === parent;
  const fam = v.status !== 'unrelated' && v.status !== 'no-comparable-reference' && compare(q.fp, p.fp).median >= 0.1;
  const sibling = !ok && LINEAGE.some(([c, pp]) => c === best && pp === parent);
  cases.push({ section: 'lineage', split: split(child), query: child, truth: parent, status: v.status, best, correct: ok, safe: ok, familyRight: fam, cos: compare(q.fp, p.fp).median, ...(sibling ? { note: 'nearest is a sibling trained from the same parent' } : {}) } as Case);
}

// 4 nulls
const nullPairs: { split: string; a: string; b: string; cos: number; why: string }[] = [];
for (const g of NULL_GROUPS) {
  const groups = await Promise.all(g.groups.map(async (ids) => (await Promise.all(ids.map(fp))).filter(Boolean) as Ref[]));
  for (let i = 0; i < groups.length; i++) {
    const others = groups.filter((_, j) => j !== i).flat();
    for (const q of groups[i]) {
      const v = identify(q.fp, others);
      cases.push({ section: 'null', split: g.split, query: q.id, truth: 'unrelated', status: v.status, best: v.best?.ref.id, correct: v.status === 'unrelated', safe: v.status === 'unrelated', cos: v.best?.cos });
      for (const o of others) if (q.id < o.id) nullPairs.push({ split: g.split, a: q.id, b: o.id, cos: compare(q.fp, o.fp).median, why: g.why });
    }
  }
}
const measured = [];
for (const [a, b] of MEASURED) { const x = await fp(a), y = await fp(b); if (x && y) measured.push({ a, b, cos: compare(x.fp, y.fp).median }); }

// related pairs for the separation chart: every lineage pair + every own/gold case vs its parent
const relatedPairs = cases.filter((c) => c.section === 'lineage').map((c) => ({ split: c.split, a: c.query, b: c.truth, cos: c.cos! }));

const summary: any = {};
for (const sec of ['own', 'gold', 'lineage', 'null'])
  for (const sp of ['tune', 'test']) {
    const cs = cases.filter((c) => c.section === sec && c.split === sp && !c.status.startsWith('unsupported'));
    if (!cs.length) continue;
    summary[`${sec}/${sp}`] = { n: cs.length, correct: cs.filter((c) => c.correct).length, safe: cs.filter((c) => c.safe).length, wrong: cs.filter((c) => !c.safe).length, familyRight: cs.filter((c: any) => c.familyRight).length,
      unsupported: cases.filter((c) => c.section === sec && c.split === sp && c.status.startsWith('unsupported')).length,
      unsupportedTypes: [...new Set(cases.filter((c) => c.section === sec && c.split === sp && c.status.startsWith('unsupported')).map((c) => c.status.replace(/^unsupported \((.*)\)$/, '$1').slice(0, 40)))] };
  }
const byQuant: Record<string, { n: number; correct: number }> = {};
for (const c of cases.filter((c) => (c.section === 'own' || c.section === 'gold') && !c.status.startsWith('unsupported'))) {
  const q = (c.quant ?? '').toUpperCase().match(/(IQ\d_[A-Z]+|Q\d_K(_[SML])?|Q\d_\d|F16|BF16|F32|Q\d_K)/)?.[0] ?? c.quant!;
  byQuant[q] ??= { n: 0, correct: 0 };
  byQuant[q].n++;
  if (c.correct) byQuant[q].correct++;
}
const out = { created: new Date().toISOString(), summary, byQuant, nullPairs, relatedPairs, measured, goldLog, cases };
await writeFile(new URL('accuracy.json', RES), JSON.stringify(out, null, 1));
const nullMax = (sp: string) => Math.max(...nullPairs.filter((p) => p.split === sp).map((p) => Math.abs(p.cos)));
console.log(JSON.stringify(summary, null, 1));
console.log('null pairs:', nullPairs.length, 'tune max |cos|', nullMax('tune').toFixed(4), 'test max |cos|', nullMax('test').toFixed(4), 'held-out pairs', nullPairs.filter((p) => p.split === 'test').length);
console.log('min related cos:', Math.min(...relatedPairs.map((p) => p.cos)).toFixed(4));
console.log('measured (shared init):', measured.map((m) => `${m.a.split('/')[1]} ${m.cos.toFixed(3)}`).join(', '));
console.log('gold:', goldLog.filter((g) => g.verified === true).length, 'verified of', goldLog.length);
console.log('wrong:', cases.filter((c) => !c.safe).map((c) => `${c.section} ${c.query} -> ${c.status} ${c.best ?? ''}`).slice(0, 15).join('\n  '));
