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

| quant | files | exact parent |
|---|---|---|
| Q6_K | 59 | 59 |
| Q4_K_M | 58 | 58 |
| Q8_0 | 55 | 55 |
| Q5_K_M | 54 | 54 |
| Q2_K | 50 | 50 |
| Q3_K_M | 43 | 43 |
| Q3_K_L | 41 | 41 |
| F16 | 38 | 38 |
| IQ4_XS | 31 | 31 |
| Q4_0 | 30 | 30 |
| Q4_K_S | 30 | 30 |
| Q5_K_S | 30 | 30 |
| Q3_K_S | 27 | 27 |
| Q5_0 | 20 | 20 |
| IQ3_M | 14 | 14 |
| IQ3_XS | 13 | 13 |
| IQ1_M | 10 | 8 |
| IQ1_S | 10 | 8 |
| IQ2_M | 9 | 7 |
| IQ4_NL | 9 | 9 |
| IQ3_S | 7 | 7 |
| BF16 | 7 | 7 |
| IQ2_XS | 7 | 5 |
| IQ2_XXS | 7 | 6 |
| IQ3_XXS | 7 | 6 |
| Q4_1 | 5 | 5 |
| IQ2_S | 4 | 3 |
| Q2_K_S | 3 | 2 |
| Q5_1 | 2 | 2 |
| F32 | 1 | 1 |

null pairs: 206 (held-out 186); max |cos| tune 0.0152, held-out 0.0337; min related 0.2911
measured: pythia-160m-data-seed1 vs pythia-160m 0.102; pythia-160m-data-seed2 vs pythia-160m 0.110; pythia-160m-data-seed3 vs pythia-160m 0.114; pythia-160m-weight-seed1 vs pythia-160m 0.137; pythia-160m-weight-seed2 vs pythia-160m 0.143; pythia-160m-weight-seed3 vs pythia-160m 0.154
gold repos verified: 43 of 71 checked (saidutta69/SmolLM2-135M-Instruct-heretic, Lapqka88/Stad-AI-200M-V5, saidutta69/SmolLM2-360M-Instruct-heretic, Mungert/SmolVLM-500M-Instruct-GGUF, Qwen/Qwen2.5-0.5B-Instruct-GGUF, saidutta69/Qwen2.5-0.5B-Instruct-heretic, Qwen/Qwen2.5-1.5B-Instruct-GGUF, SakanaAI/TinySwallow-1.5B-Instruct-GGUF, ChiKoi7/TinyLlama-1.1B-Chat-v1.0-Heretic-GGUF, arzaan789/olmo2-1b-uncensored, QuantFactory/Llama3.2-3B-Enigma-GGUF, QuantFactory/Llama-3.2-3B-Instruct-abliterated-GGUF not bit-identical)

## census

| category | repos |
|---|---|
| confirmed | 650 |
| unsupported | 569 |
| related-to-another-upload | 195 |
| unverifiable | 111 |
| matches-another-upload | 93 |
| modified | 90 |
| no-comparable-reference | 79 |
| original-or-unreferenced | 57 |
| identical-to-declared | 41 |
| shape-differs | 34 |
| reference | 31 |
| identical-to-other-upload | 14 |
| family-mismatch | 6 |
| adapter-only | 1 |

{"repack":{"confirmed":547,"modified":90,"family-mismatch":6},"fine-tune":{"confirmed":103,"identical-to-declared":41,"identical-to-other-upload":14}}
{"no text-decoder layers (audio/image/ASR model or unknown architecture)":268,"unsupported GGML type":22,"no readable weight files":26,"int-packed weights (GPTQ/AWQ/bitsandbytes)":150,"gated or private":55,"other":6,"MoE without recognizable attention/shared-expert tensors":43}
{"p10":0.861696,"p50":3.145728,"p90":7.471104,"max":19.6608}
