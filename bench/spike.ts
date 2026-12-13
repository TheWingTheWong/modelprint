// Session-1 gate: fingerprint ~30 repos incl. hard cases and print similarity by shape group.
import { cachedFingerprint } from '../src/cache.ts';
import { compare } from '../src/fingerprint.ts';

const REPOS = process.argv.slice(2).length ? process.argv.slice(2) : [
  'Qwen/Qwen2.5-0.5B', 'Qwen/Qwen2.5-0.5B-Instruct', 'Qwen/Qwen2.5-Coder-0.5B', 'Qwen/Qwen2.5-Coder-0.5B-Instruct', 'Qwen/Qwen2-0.5B', 'Qwen/Qwen2-0.5B-Instruct',
  'Qwen/Qwen2.5-1.5B', 'Qwen/Qwen2.5-1.5B-Instruct', 'Qwen/Qwen2.5-Math-1.5B', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B', 'Qwen/Qwen2.5-Coder-1.5B',
  'HuggingFaceTB/SmolLM2-135M', 'HuggingFaceTB/SmolLM2-135M-Instruct', 'HuggingFaceTB/SmolLM-135M', 'HuggingFaceTB/SmolLM-135M-Instruct',
  'HuggingFaceTB/SmolLM2-360M', 'HuggingFaceTB/SmolLM2-360M-Instruct', 'HuggingFaceTB/SmolLM-360M',
  'allenai/OLMo-2-0425-1B', 'allenai/OLMo-2-0425-1B-SFT', 'allenai/OLMo-2-0425-1B-DPO', 'allenai/OLMo-2-0425-1B-Instruct',
  'TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T', 'TinyLlama/TinyLlama-1.1B-Chat-v1.0', 'TinyLlama/TinyLlama_v1.1',
  'unsloth/Llama-3.2-1B', 'unsloth/Llama-3.2-1B-Instruct',
  'bartowski/Qwen2.5-0.5B-Instruct-GGUF', 'unsloth/Qwen2.5-0.5B-Instruct-GGUF', 'bartowski/SmolLM2-135M-Instruct-GGUF', 'TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF',
  'bartowski/Llama-3.2-1B-Instruct-GGUF',
];

const t0 = Date.now();
const res = [];
for (let i = 0; i < REPOS.length; i += 4) res.push(...(await Promise.all(REPOS.slice(i, i + 4).map((r) => cachedFingerprint(r)))));
const ok = res.filter((r) => r.fp);
for (const r of res.filter((r) => !r.fp)) console.log(`SKIP ${r.ref}: ${r.error}`);
const groups = new Map<string, typeof ok>();
for (const r of ok) { const g = groups.get(r.fp!.sig) ?? []; g.push(r); groups.set(r.fp!.sig, g); }
const short = (r: (typeof ok)[0]) => r.id.split('/')[1].slice(0, 26) + (r.quant ? `[${r.quant}]` : '');
for (const [sig, g] of groups) {
  if (g.length < 2) { console.log(`\n${sig}: only ${short(g[0])}`); continue; }
  console.log(`\n== ${sig}`);
  console.log(' '.repeat(32) + g.map((_, j) => String(j).padStart(7)).join(''));
  g.forEach((a, i) => console.log(`${String(i).padStart(2)} ${short(a).padEnd(29)}` + g.map((b, j) => (j === i ? '      -' : compare(a.fp!, b.fp!).median.toFixed(4).padStart(7))).join('')));
}
console.log(`\n${ok.length}/${res.length} fingerprinted in ${((Date.now() - t0) / 1000).toFixed(0)} s; MB read: ${ok.map((r) => (r.fp!.bytesRead / 1e6).toFixed(1)).join(' ')}`);
