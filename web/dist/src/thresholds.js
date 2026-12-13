// Frozen decision constants. Fit on the tuning families only (Qwen2.5-0.5B/1.5B, SmolLM2-135M/360M,
// own llama-quantize outputs of Qwen2.5-0.5B-Instruct); see bench/README section "Tuning".
// Do not edit after the held-out benchmark has been run without re-running and re-reporting it.

/** Median-slice cosine at or above which two fingerprints are called related (share weights). */
export const RELATED_COS = 0.1;

/** Upper bound of per-slice (1 - cos) between a file and its own source, by storage type,
 *  measured on own llama-quantize outputs (max over slices, rounded up). */
export const QUANT_NOISE                         = {
  F32: 2e-6, F16: 2e-6, BF16: 2e-6, F8_E4M3: 3.4e-4, // FP8 vs its BF16 source; measured 3.3-3.4e-4 on Qwen3 *-FP8 releases
  Q8_0: 2.5e-5, Q6_K: 2.5e-4, Q5_K: 1e-3, Q5_1: 1e-3, Q5_0: 1.4e-3,
  IQ4_NL: 3.6e-3, IQ4_XS: 4e-3, Q4_K: 3.8e-3, Q4_1: 5e-3, Q4_0: 6e-3,
  Q3_K: 1.7e-2, Q2_K: 6e-2,
};

/** A file is "the same checkpoint" as a reference if its median slice distance is within this
 *  factor of the expected quantization noise for its storage types. */
export const EXACT_FACTOR = 3;

/** Storage types whose quantization noise is narrow and well measured get a tighter factor. */
export const EXACT_FACTOR_BY_TYPE                         = { F8_E4M3: 1.5 };

/** Required separation (in standard errors) of the sibling projection test. */
export const Z_MIN = 4;

/** Merge band: a two-parent fit must explain at least this share of the distance to the nearest parent
 *  and put the mixing weight inside (MERGE_ALPHA_MIN, 1 - MERGE_ALPHA_MIN). */
export const MERGE_GAIN = 0.5;
export const MERGE_ALPHA_MIN = 0.1;
