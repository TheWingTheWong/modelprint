# modelprint

![modelprint in the browser: a model sold as proprietary is byte-identical to Qwen2.5-7B-Instruct](assets/hero.png)

modelprint tells you which weights an open-model upload actually contains. It reads a few MB of a
GGUF, safetensors or PyTorch file with HTTP range requests, fingerprints six weight slices in a way
that survives quantization and rescaling, and compares them with reference checkpoints pinned to
commit SHAs. It runs as a zero-dependency Node CLI and in the browser
(**[live demo](https://thewingthewong.github.io/modelprint/web/)**), straight from the Hugging Face CDN.

Model cards say what a model is; nothing on the Hub checks it. The base-model tree you see on a
Hugging Face page is whatever the uploader typed. With open weights now copied between the Hub,
ModelScope and community archives, a quant, a mirror or a "fine-tune" is only as trustworthy as that
claim, and checking it should not require downloading 15 GB.

What it measured, every number from a script in `bench/` with its output in `bench/results/`:

- **Exact checkpoint, through quantization.** On 591 third-party GGUF files whose parent I verified
  independently (their Q8_0 probe rows are bit-identical to my own conversion of the parent), it names
  the exact parent checkpoint for 579 and says "ambiguous" on 12 (1- to 3-bit quants of
  Qwen2.5-1.5B-Instruct, whose base and Instruct differ by only 1e-4). Zero wrong calls; 30 more files
  in unsupported layouts are reported separately. On the held-out families (Llama-3.2,
  TinyLlama, OLMo-2, Pythia) it is 335 of 335. My own 90 quantizations of 9 parents, F16 to Q2_K: 90 of 90.
- **No false lineage between independent runs.** 206 pairs of independently trained models with
  identical shapes (186 held out, mostly EleutherAI's PolyPythia seeds) all land within |cos| 0.034
  of zero; the most distant documented parent/child pair is at 0.29. Runs that share only their
  initialization or only their data order with another land at 0.10 to 0.15, just above the 0.1
  "related" threshold, so a weak related verdict means shared training history, not copied weights.
- **A census of the 1,971 most-downloaded Hub repos**, median 3.1 MB read per repo, compared with
  what each card declares. Among its findings: a model whose card calls it "a proprietary large
  language model developed exclusively by XCurOS" is byte-for-byte Qwen2.5-7B-Instruct; Qwen's own
  "fp16" GGUFs of Qwen2.5 are not conversions of Qwen's safetensors and behave like a 4-bit quant of
  them; the default revision of OLMo-2-0425-1B shares no weights with the published training checkpoints
  it is supposed to end (its initialization, stage 1, all three stage-2 finals, and the Instruct model).

## Quickstart

Node 24 or newer (CI runs 26), no install step, no dependencies:

```
git clone https://github.com/TheWingTheWong/modelprint && cd modelprint
node cli.ts id bartowski/SmolLM2-135M-Instruct-GGUF:SmolLM2-135M-Instruct-Q4_K_M.gguf
node cli.ts id Qwen/Qwen2.5-0.5B-Instruct-GGUF:qwen2.5-0.5b-instruct-fp16.gguf
node cli.ts compare allenai/OLMo-2-0425-1B allenai/OLMo-2-0425-1B@stage2-ingredient3-step23852-tokens51B
node cli.ts id ./some-local-file.gguf
npm test
```

Real output (`node cli.ts id XCurOS/XCurOS0.1-8B-Instruct allenai/OLMo-2-0425-1B`):

```
XCurOS/XCurOS0.1-8B-Instruct@fbf1185  [safetensors, 8.7 MB read]
  verdict: exact
  Same checkpoint as Qwen/Qwen2.5-7B-Instruct@a09a354 at all probed slices: distance <1e-6 is within quantization noise (2.0e-6), and every related sibling is ruled out by >= 4871.6 standard errors.
  Probe-level verdict: an edit confined to a few layers can sit between probes; `modelprint deep` checks every layer.
  Related references: Qwen/Qwen2.5-7B-Instruct (1.000), Qwen/Qwen2.5-7B (1.000), nvidia/audio-flamingo-3-hf (0.997), Qwen/Qwen2.5-Omni-7B (0.949), Qwen/Qwen-Image-Edit-2511 (0.865), Qwen/Qwen-Image-2512 (0.865)

allenai/OLMo-2-0425-1B@a1847df  [safetensors, 7.9 MB read]
  verdict: unrelated
  Shares no weights with any of 11 same-shape references (best cos 0.004, related needs >= 0.1).
```

A reference is any `org/name`, `org/name@revision`, `org/name:file.gguf`, a full Hub URL, or a local
path. `id` compares against `data/refs.json` plus the census reference shard for the file's shape (544
pinned checkpoints in `web/refs/`); `compare` prints per-slice cosines between any files; `deep` reads
every layer's attention q, v and output projections and the down projection, and backs every
"identical" claim below.

## Findings

### Qwen's official GGUFs are not conversions of Qwen's safetensors

`Qwen/Qwen2.5-0.5B-Instruct-GGUF` is the official llama.cpp release of Qwen2.5-0.5B-Instruct. Its
`fp16` file should be a lossless copy of the official safetensors. It isn't. After canonicalization it
sits at cosine 0.9994 from them, 300 times further than quantization to F16 could explain, while
bartowski's third-party F16 GGUF and my own `convert_hf_to_gguf.py` conversion both match the
safetensors to 1.0000. In raw form the tensors also differ by per-channel
scales; canonicalization removes those, and what is left is still 300 times the noise floor.

It matters at inference. Scored against logits of the official safetensors on the same text
(llama.cpp `llama-perplexity --kl-divergence`, 40 x 512 tokens of *Pride and Prejudice*):

| file | mean KL divergence | same top token | perplexity ratio |
|---|---|---|---|
| my Q8_0 of the safetensors | 0.00072 | 98.1% | 1.0004 ± 0.0004 |
| **Qwen's official fp16 GGUF** | **0.0227** | **90.4%** | 1.028 ± 0.002 |
| my Q4_K_M of the safetensors | 0.0279 | 89.3% | 1.026 ± 0.003 |

The "fp16" download behaves like a 4-bit quantization of the model it is named after. The same
0.9994 gap appears for the official 1.5B, 3B and 7B Qwen2.5-Instruct GGUFs, while bartowski's
conversions of 0.5B and 1.5B match the safetensors exactly. I don't know how Qwen produced these files, and different weights
are not necessarily worse weights; the point is that they are not the published checkpoint.
The table is `bench/qwen-kl.sh`, output in `bench/results/qwen-kl.txt`.
Reproduce the weight comparison: `node cli.ts compare Qwen/Qwen2.5-0.5B-Instruct-GGUF:qwen2.5-0.5b-instruct-fp16.gguf Qwen/Qwen2.5-0.5B-Instruct bartowski/Qwen2.5-0.5B-Instruct-GGUF:Qwen2.5-0.5B-Instruct-f16.gguf`.

### A "proprietary" model that is Qwen2.5-7B-Instruct, byte for byte

`XCurOS/XCurOS0.1-8B-Instruct` (34,811 downloads, license "other") is described on its card as "a
proprietary large language model developed exclusively by XCurOS". The card never mentions Qwen.
modelprint calls it the same checkpoint as `Qwen/Qwen2.5-7B-Instruct` from 8.7 MB of reads, and the
deep check finds distance exactly 0 in all 56 layer slices. The Hub's own metadata settles it: the
four weight files have the same SHA-256 as Qwen's four files
(`a1333e62…`, `f5d25a27…`, `8efdec4c…`, `1a72d403…`). The only change is in `config.json`, where the
architecture is renamed `XCurOSForCausalLM`. Nothing on the card points to Qwen; the census found it
from the weights alone, and the hashes only become useful once you know which repo to compare against. Qwen2.5-7B-Instruct is Apache-2.0, which allows
redistribution with attribution and the license notice; neither is on the card.
Reproduce: `node cli.ts deep XCurOS/XCurOS0.1-8B-Instruct Qwen/Qwen2.5-7B-Instruct`.

### OLMo-2-0425-1B: the default revision is not the end of its published training run

AllenAI publishes OLMo 2 with every intermediate checkpoint as a branch: 195 stage-1 checkpoints and
three stage-2 "ingredients" of 24 checkpoints each, plus `main`, which the card calls "the final
checkpoint". modelprint places the Instruct model on the stage-2 ingredient-3 lineage (cosine 0.995),
and all stage-1 and stage-2 checkpoints tested form one lineage (0.96 to 0.995). `main`, which is what
`from_pretrained("allenai/OLMo-2-0425-1B")` loads, shares no weights with any of them, nor with the
step-0 initialization: |cosine| < 0.004. A raw-tensor check rules out a row or column permutation
(`bench/olmo-perm.ts`: best row match 0.114, Gram-matrix cosine 0.004). It is a working model (`bench/olmo-ppl.sh`: perplexity 14.95 vs 15.34 for
the ingredient-3 final on the same text), so this looks like a different training run published as
the final checkpoint: anyone who fine-tunes `main` and compares with AllenAI's Instruct, or studies the
intermediate checkpoints as the history of `main`, is comparing two different models. OLMo 2's final
models are described as a "soup" (an average) of the stage-2 ingredients, but an average of the three
ingredients would sit near 0.99 with each of them, not at 0.004. The repo's commit history shows the
weights on `main` have not been replaced since April 2025 (later commits only edit the README). I have
not heard from AllenAI about it; there may be an explanation (a separate run published as the final checkpoint, say) that the
branch names don't record. The weights are what they are.
Reproduce: `node cli.ts compare allenai/OLMo-2-0425-1B allenai/OLMo-2-0425-1B@stage2-ingredient3-step23852-tokens51B allenai/OLMo-2-0425-1B-Instruct`.

## How it works

**Probe slices.** For a decoder with L layers, modelprint reads the first 64 rows of `down_proj` and
`o_proj` at depths L/4, L/2 and 3L/4 (a second, disjoint set of `up_proj`/`v_proj` slices at other
depths is used to re-check anything flagged). These tensors are chosen because conversions leave them
alone: llama.cpp permutes Q and K for RoPE, fine-tunes resize embeddings, but nobody reorders
`down_proj`. For a 7B model in Q8_0 that is about 3 MB of range reads; the census median was
3.1 MB per repo.

**Formats.** GGUF headers are parsed incrementally over ranges, skipping the multi-megabyte tokenizer
arrays. Nineteen llama.cpp block formats (Q8_0, Q4_0/1, Q5_0/1, Q2_K..Q6_K, and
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
training runs with identical shapes land within ±0.034 of zero; the most distant documented
parent/child pair in the benchmark is at 0.29. *Same checkpoint* needs two things. First, the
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

| section | files/pairs | correct | safe abstain | wrong | correct means |
|---|---|---|---|---|---|
| own quants, tuning families | 40 | 40 | 0 | 0 | exact parent checkpoint |
| own quants, held-out families | 50 | 50 | 0 | 0 | exact parent checkpoint |
| third-party gold, tuning | 256 | 244 | 12 | 0 | exact parent checkpoint |
| third-party gold, held-out | 335 | 335 | 0 | 0 | exact parent checkpoint |
| vendor lineage, tuning | 16 | 15 | 0 | 1 | nearest = documented parent |
| vendor lineage, held-out | 7 | 4 | 0 | 3 | nearest = documented parent |
| independent runs, tuning | 18 | 18 | 0 | 0 | "unrelated" |
| independent runs, held-out | 50 | 50 | 0 | 0 | "unrelated" |

The null rows count models queried against every independent run of the same shape; the
corresponding pairs number 20 (tuning) and 186 (held out), shown in the chart below.

"Safe abstain" means the verdict was *ambiguous*: modelprint said it could not separate two siblings at
that precision. The 12 are 1- to 3-bit files (IQ1, IQ2, IQ3_XXS, Q2_K_S) of Qwen2.5-1.5B-Instruct,
whose base and Instruct differ by only 1e-4. Another 30 gold files were not scored and are counted
separately: 27 use the ARM-interleaved Q4_0_4_4/4_8/8_8 layouts modelprint does not read, and 3 still
hit Hugging Face rate limits after retries.

The lineage rows count a wrong nearest checkpoint as wrong. All 23 land in the right family; 4 name the
wrong nearest checkpoint: Qwen2.5-Math-1.5B is nearest to Qwen2.5-1.5B-Instruct rather than the base
it was trained from, and each of OLMo-2's three stage-2 ingredients is nearer to a sibling ingredient
than to the stage-1 checkpoint all three started from. Nearest is not the same as parent when
siblings share most of their training.

Gold labels: of 71 third-party GGUF repos declaring one of my 9 parents, 43 had a Q8_0 file
bit-identical to my own conversion and became gold. The other 28 are listed in
`bench/results/accuracy.json` (`goldLog`) with modelprint's verdict on their Q8_0 file where they
have one. Of the 12 with a Q8_0 file that is not bit-identical: 9 are called derived from the parent
(the "heretic" and "abliterated" variants of SmolLM2-135M, Qwen2.5-0.5B, TinyLlama, OLMo-2 and
Llama-3.2-3B, SakanaAI's TinySwallow, Mungert's SmolVLM-500M, and Qwen's own 0.5B and 1.5B GGUFs, as in
Findings), 1 has no
same-shape reference, and 2 are called the same checkpoint as the parent at the probes. Both are
instructive. `saidutta69/SmolLM2-360M-Instruct-heretic`'s Q8_0 file is within Q8_0 noise of the
parent, but the same repo's F16 file is called derived (distance 3.6e-5 against a 2e-6 noise floor): the
edit is real and smaller than Q8_0 rounding. `QuantFactory/Llama3.2-3B-Enigma-GGUF` is a LoRA fine-tune
that only touched `q_proj` and `v_proj`; the fingerprint probes read `o_proj` and `down_proj`, which the
LoRA left bit-identical, so `id` says "same checkpoint at all probed slices". `modelprint deep`, which
also reads q and v in every layer, reports the upstream `ValiantLabs/Llama3.2-3B-Enigma` as different
from Llama-3.2-3B-Instruct in all 56 of its q/v slices and identical in all 56 o/down slices.
They show the limit of the benchmark too: gold files are, by construction, unmodified.

The per-type breakdown is in `bench/results/tables.md`. Not supported: the ARM-interleaved
Q4_0_4_4/Q4_0_4_8/Q4_0_8_8 repacks, MXFP4 and the ternary TQ1_0/TQ2_0 types; files in those formats
are counted as unsupported in every table, never silently dropped.

One caveat the data forced: PolyPythia runs that share *either* the initialization *or* the data order
with `pythia-160m` (its `data-seed` and `weight-seed` variants) land at cosine 0.10 to 0.15, right at
the threshold. A weak "related" verdict (cosine below about 0.2) therefore means shared training
history, not necessarily copied weights.

![own quantizations](assets/siblings.svg)

![separation chart](assets/separation.svg)

## Census

`node bench/census.ts fetch && node bench/census.ts report`, on the frozen list in
`bench/census-input.json`: the 1,000 most-downloaded GGUF repos and the 1,000 most-downloaded
text-generation safetensors repos on the Hub at 2026-12-13 10:03 UTC (1,971 after de-duplication).

![the 12 most-derived checkpoints, checked by weights](assets/families.svg)

Of the 1,971 repos, 1,256 were fingerprinted and compared (31 of them the curated references); the
other 715 are counted below, not dropped.

| what the card declares | checked | verdict |
|---|---|---|
| a quantization of X (GGUF and similar repacks) | 643 of 1,126 | **547** plain conversions of X; **90** related to X but changed beyond quantization noise (69 of them openly named uncensored/abliterated/merged variants that tagged themselves as quantizations); 6 rotated ternary requants that cannot be checked (see Limitations) |
| a fine-tune, merge or adapter of X | 158 of 259 | **103** share X's weights and differ from it; **41** within quantization noise of X at the six probes; 14 within noise of a different upload |
| no base model | 424 of 586 | 93 within noise of another upload, 195 derived from one, 57 match nothing in the pool, 79 have no same-shape reference |
| (the 31 curated references themselves) | 31 | excluded from verdicts |

Not checked: 569 unsupported (268 audio, image, ASR or unknown architectures; 150 GPTQ/AWQ/bitsandbytes
int packs; 55 gated or private; 43 MoE layouts without recognizable tensors; 53 other), 111 whose
declared base could not be read, 34 whose declared base has a different shape (distilled from a teacher,
or pruned), 1 adapter-only.

The 41 / 14 / 93 "within noise" counts above are probe-level: six probes are enough to say "related"
but not "identical", because an abliteration that touches only some layers can sit between them. So
the most-downloaded 40 of the 76 distinct candidate "identical" pairs (test fixtures and placeholders
excluded) were re-checked with `modelprint deep`, which reads every layer's attention q, v and output
projections and the down projection (`node bench/audit.ts`, `bench/results/audit.csv`, 734 MB read).
**17 are bit-identical in every layer, 2 are within quantization noise in every layer, and 21 differ in
some layers** (3 to 76 layer slices): mostly "uncensored", "abliterated" and LoRA uploads whose edits
the six probes missed. The 19 that hold up are almost all benign: mirrors (unsloth, NousResearch,
PrimeIntellect), official GGUFs of Qwen's embedding models, Z-Image-Turbo carrying Qwen3-4B as its text
encoder, an audio model carrying Qwen3-1.7B, and two instruct models that sit within noise of an earlier
checkpoint of their own training pipeline (OLMo-2-1124-7B-Instruct vs its DPO checkpoint, Olala-v1.0-mini
vs its SFT checkpoint). For mixture-of-experts models the deep check covers attention and the shared
expert, not routed experts, so two "bit-identical" MoE pairs are only identical in what it reads: a
REAP expert-pruned upload vs the model it pruned, and GLM-5.2 vs an NVFP4 requantization that only
touched routed experts. Neither is a claim about the whole file. One of the 17 is not benign: `XCurOS/XCurOS0.1-8B-Instruct`, in Findings above.

Per-repo verdicts with pinned SHAs: `bench/results/census.csv`. Reproduce any row with
`node cli.ts compare <repo>@<sha> <declared>@<sha>` and `node cli.ts deep <repo> <declared>`.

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
  fingerprinted from attention output projections and the shared expert (or expert 0); routed experts
  are not read, so a change confined to routed experts (expert pruning, NVFP4 requantization of
  experts) is invisible.
- The fingerprint probes read `o_proj` and `down_proj` (plus `up`/`v` for re-checks). A LoRA that only
  touched `q_proj`/`v_proj` leaves those bit-identical, so `id` calls the result the same checkpoint as
  its base; `modelprint deep` reads q and v in every layer and catches it (see the Enigma example under
  Benchmark). Treat a "same checkpoint" from `id` as "no change in o/down", and run `deep` before
  calling two uploads identical.
- "Same checkpoint" is a probe-level verdict and means *indistinguishable at this file's precision*.
  A fine-tune smaller than the quantization noise of the file cannot be seen in that file by modelprint
  or anyone else; when both files are quantized (FP8 vs NVFP4, GGUF vs GGUF) modelprint says ambiguous
  instead of same. `modelprint deep` checks every layer.
- Structural derivations (width pruning such as Minitron, depth up-scaling such as SOLAR) change the
  shapes, so those files are reported as having no comparable reference.
- Rotation-based quantization (Hadamard or learned rotations applied before quantizing, as in QuaRot,
  SpinQuant or the ternary Bonsai requants) changes every weight by a dense orthogonal transform; the
  result shares no elementwise structure with its source, so modelprint cannot verify those files and
  the census reports them separately instead of as mismatches.
- Lineage is only as complete as the reference pool. The web demo ships 544 pinned references.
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
cli.ts          modelprint id / compare / deep
web/            static page; web/dist is the type-stripped build (node web/build.ts)
bench/          accuracy.ts, census.ts, own-quants.sh, charts.ts; results/ holds every output
test/           node --test suites; fixtures generated by dev/*.py
```

## License

MIT, Ansor Juraev.
