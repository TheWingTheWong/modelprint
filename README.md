# modelprint

![modelprint identifying Qwen's own fp16 GGUF in the browser](assets/hero.png)

modelprint tells you which weights an open-model upload actually contains. It reads a few MB of a
GGUF, safetensors or PyTorch file with HTTP range requests, fingerprints six weight slices in a way
that survives quantization and rescaling, and compares them with reference checkpoints pinned to
commit SHAs. It runs as a zero-dependency Node CLI and in the browser
(**[live demo](https://thewingthewong.github.io/modelprint/web/)**), straight from the Hugging Face CDN.

Model cards say what a model is; nothing on the Hub checks it. That matters more this week, with
open weights being mirrored to ModelScope, OpenFace and torrents ahead of the US TRACE Act debate:
a mirror, a quant or a "fine-tune" is only as trustworthy as the claim on its card.

What it measured, every number from a script in `bench/` with its output in `bench/results/`:

{{HEADLINE_BULLETS}}

## Quickstart

Node 23.6 or newer, no install step, no dependencies:

```
git clone https://github.com/TheWingTheWong/modelprint && cd modelprint
node cli.ts id bartowski/SmolLM2-135M-Instruct-GGUF:SmolLM2-135M-Instruct-Q4_K_M.gguf
node cli.ts id Qwen/Qwen2.5-0.5B-Instruct-GGUF:qwen2.5-0.5b-instruct-fp16.gguf
node cli.ts compare allenai/OLMo-2-0425-1B allenai/OLMo-2-0425-1B@stage2-ingredient3-step23852-tokens51B
node cli.ts id ./some-local-file.gguf
npm test
```

{{CLI_OUTPUT}}

A reference is any `org/name`, `org/name@revision`, `org/name:file.gguf`, a full Hub URL, or a local
path. `id` compares against `data/refs.json`; `compare` prints the per-slice cosines between any files.

## Findings

### Qwen's official GGUFs are not conversions of Qwen's safetensors

`Qwen/Qwen2.5-0.5B-Instruct-GGUF` is the official llama.cpp release of Qwen2.5-0.5B-Instruct. Its
`fp16` file should be a lossless copy of the official safetensors. It isn't. After canonicalization it
sits at cosine 0.9994 from them, 300 times further than quantization to F16 could explain, while
bartowski's third-party F16 GGUF and my own `convert_hf_to_gguf.py` conversion both match the
safetensors to 1.0000. Raw tensors differ by per-channel scales (up_proj rows roughly x2,
down_proj columns roughly x0.24 in layer 3) that do not cancel to a function-preserving
reparametrization, plus a residual perturbation.

It matters at inference. Scored against logits of the official safetensors on the same text
(llama.cpp `llama-perplexity --kl-divergence`, 40 x 512 tokens of *Pride and Prejudice*):

| file | mean KL divergence | same top token | perplexity ratio |
|---|---|---|---|
| my Q8_0 of the safetensors | 0.00072 | 98.1% | |
| **Qwen's official fp16 GGUF** | **0.0227** | **90.4%** | 1.028 ± 0.002 |
| my Q4_K_M of the safetensors | 0.0279 | 89.3% | 1.026 ± 0.003 |

The "fp16" download behaves like a 4-bit quantization of the model it is named after. The same
0.9994 gap appears for the official 1.5B, 3B and 7B Qwen2.5-Instruct GGUFs, while bartowski's
conversions of 0.5B and 1.5B match the safetensors exactly. I don't know how Qwen produced these files, and different weights
are not necessarily worse weights; the point is that they are not the published checkpoint.
Reproduce: `node cli.ts compare Qwen/Qwen2.5-0.5B-Instruct-GGUF:qwen2.5-0.5b-instruct-fp16.gguf Qwen/Qwen2.5-0.5B-Instruct bartowski/Qwen2.5-0.5B-Instruct-GGUF:Qwen2.5-0.5B-Instruct-f16.gguf`.

### OLMo-2-0425-1B: the default revision is not the end of its published training run

AllenAI publishes OLMo 2 with every intermediate checkpoint as a branch: 195 stage-1 checkpoints and
three stage-2 "ingredients" of 24 checkpoints each, plus `main`, which the card calls "the final
checkpoint". modelprint places the Instruct model on the stage-2 ingredient-3 lineage (cosine 0.995),
and all stage-1 and stage-2 checkpoints tested form one lineage (0.96 to 0.995). `main`, which is what
`from_pretrained("allenai/OLMo-2-0425-1B")` loads, shares no weights with any of them, nor with the
step-0 initialization: |cosine| < 0.004. A raw-tensor check rules out a row or column permutation
(best row match 0.11, Gram-matrix cosine 0.004). It is a working model (perplexity 14.95 vs 15.34 for
the ingredient-3 final on the same text), so this looks like a different training run published as
the final checkpoint: anyone who fine-tunes `main` and compares with AllenAI's Instruct, or studies the
intermediate checkpoints as the history of `main`, is comparing two different models.
Reproduce: `node cli.ts compare allenai/OLMo-2-0425-1B allenai/OLMo-2-0425-1B@stage2-ingredient3-step23852-tokens51B allenai/OLMo-2-0425-1B-Instruct`.

{{CENSUS_FINDINGS}}

## How it works

**Probe slices.** For a decoder with L layers, modelprint reads the first 64 rows of `down_proj` and
`o_proj` at depths L/4, L/2 and 3L/4 (a second, disjoint set of `up_proj`/`v_proj` slices at other
depths is used to re-check anything flagged). These tensors are chosen because conversions leave them
alone: llama.cpp permutes Q and K for RoPE, fine-tunes resize embeddings, but nobody reorders
`down_proj`. For a 7B model in Q8_0 that is about 3 MB of range reads; the census median was
{{MEDIAN_MB}} MB per repo.

**Formats.** GGUF headers are parsed incrementally over ranges, skipping the multi-megabyte tokenizer
arrays. All nineteen llama.cpp block formats in use for weights (Q8_0, Q4_0/1, Q5_0/1, Q2_K..Q6_K, and
the codebook formats IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS) are
dequantized by code written for this project and tested bit for bit against gguf-py on randomized
blocks. safetensors (BF16/F16/F32, sharded) is trivial. PyTorch `.bin` files are zip
archives with tensors stored uncompressed, so they are range-readable too; their `data.pkl` is read by
a 120-line pickle interpreter that builds plain values and records `GLOBAL`/`REDUCE` symbolically.
It never imports or calls anything (there is a test that feeds it `os.system`).

**Canonicalization.** Each slice is balanced by alternately normalizing rows and columns. At the
fixed point this removes any diagonal rescaling on either side: folded RMSNorm weights, per-tensor
scales, and the SwiGLU symmetry where `up_proj` rows are scaled by s and `down_proj` columns by 1/s.

**Sketch.** The balanced slice (up to 64 x 28,672 values) is compressed with a seeded CountSketch to
2,048 numbers, stored as float16. Inner products, and therefore cosines and distances, are preserved
in expectation, so a reference costs 24 KB and the whole reference pool fits in a static site.

**Verdicts.** Two files are *related* when the median slice cosine is at least 0.1. Independent
training runs with identical shapes land within ±{{NULL_MAX}} of zero; the most distant documented
parent/child pair in the benchmark is at {{REL_MIN}}. *Same checkpoint* needs two things. First, the
distance to the best reference must be within 3x of what quantization alone produces for the file's
storage types (measured on my own llama-quantize outputs: 2e-5 for Q8_0, 3.8e-3 for Q4_K, 1.7e-2 for
Q3_K). Second, every related sibling must be ruled out by a projection test: if the file is A plus
quantization noise, then t = <Q-A, B-A>/|B-A|^2 is near 0, if it is B plus noise t is near 1, and the
CountSketch variance gives t a standard error. Quantization noise is nearly orthogonal to a
fine-tuning delta, which is why a Q4_K_M file can be pinned to Qwen2.5-1.5B-Instruct rather than its
base even though the two are only 1e-4 apart, less than the quantization noise itself. If the
projection can't separate two siblings the verdict is *ambiguous*, never a guess. Files further than
quantization noise from every reference are *derived* (fine-tuned further), or a *merge* when a
two-parent fit explains most of the distance.

The thresholds live in `src/thresholds.ts` and were fixed on the tuning families (Qwen, SmolLM)
before the test families were scored.

## Benchmark

`node bench/accuracy.ts`. No label comes from a model card:

{{BENCH}}

![separation chart](assets/separation.svg)

## Census

`node bench/census.ts fetch && node bench/census.ts report`, on the frozen list in
`bench/census-input.json`: the 1,000 most-downloaded GGUF repos and the 1,000 most-downloaded
text-generation safetensors repos on the Hub at {{CENSUS_TIME}} (1,971 after de-duplication).

{{CENSUS}}

## What a mismatch does and does not prove

modelprint measures shared weights. A "same checkpoint" verdict means the file is a lossless or
quantized copy of the reference. "Derived" means it shares the reference's weights but was changed
beyond quantization noise, by fine-tuning or by anything else that edits weights. "Unrelated" means it
shares no weights with any reference *of the same shape* that modelprint knows; it does not prove the
model was trained from scratch, because its true parent may simply not be in the reference pool. A
model distilled from a teacher (trained on its outputs) shares no weights with it and is correctly
reported as unrelated. The tool detects honest derivation, not an adversary: permuting hidden units
consistently across all layers produces a functionally identical model with different fingerprints.

## Limitations

- Only decoder-only transformers with recognizable layer names. Mixture-of-experts models are
  fingerprinted from their attention output projections only.
- Structural derivations (width pruning such as Minitron, depth up-scaling such as SOLAR) change the
  shapes, so those files are reported as having no comparable reference.
- Rotation-based quantization (Hadamard or learned rotations applied before quantizing, as in QuaRot,
  SpinQuant or the ternary Bonsai requants) changes every weight by a dense orthogonal transform; the
  result shares no elementwise structure with its source, so modelprint cannot verify those files and
  the census reports them separately instead of as mismatches.
- Lineage is only as complete as the reference pool. The web demo ships {{N_REFS}} pinned references.
- Gated vendor repos (Llama, Gemma) are read from ungated mirrors whose LFS SHA-256 hashes were
  checked against the gated originals through the public API; mirrors that did not match were not used.

## Related work

Weight-based provenance has been studied before: HuRef (Zeng et al., 2023) builds invariant
fingerprints from full weights, Zhu et al. (2025) give statistical independence tests between model
pairs, "Who Built This Model?" (arXiv 2608.07786, 2026) uses spectral fingerprints of full weight
matrices, and Horwitz et al.'s Model Atlas (2025) charts the Hub mostly from metadata. ggufkit diffs two
GGUF files you already have. modelprint differs in reading a few MB by range instead of whole files,
working through GGUF quantization with a calibrated noise model, telling exact sibling checkpoints
apart, and running in a browser tab.

## Layout

```
src/            parsers (gguf, safetensors, torchzip), dequantizers, fingerprint, match, hf resolver
cli.ts          modelprint id / compare
web/            static page; web/dist is the type-stripped build (node web/build.ts)
bench/          accuracy.ts, census.ts, own-quants.sh, charts.ts; results/ holds every output
test/           node --test suites; fixtures generated by dev/*.py
```

## License

MIT, Ansor Juraev.
