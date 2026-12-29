# GLM-5.3-Flash on 3× RTX PRO 6000 Blackwell Max-Q: TP3 recipe, two engine fixes, benchmarks

How we serve **GLM-5.3-Flash** tensor-parallel on **three NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB, 300 W)** with a
1,048,576-token window, an fp8 KV cache and DFlash2 drafting, plus the two engine patches three GPUs needed.

> **Correction, 2026-12-29.** The first version of this repository published numbers from an engine that was giving
> wrong answers, and its speed probe could not tell. Those numbers are withdrawn. See
> [What was wrong](#what-was-wrong-with-the-first-version).

It builds on [MiaAI-Lab's 2-GPU recipe](https://github.com/MiaAI-Lab/GLM-5.3-Flash-2x-RTX-PRO-6000-TensorFold) (branch
[`tensorfold-1.3.5`](https://github.com/MiaAI-Lab/GLM-5.3-Flash-2x-RTX-PRO-6000-TensorFold/tree/tensorfold-1.3.5)) and on
the [TensorFold](https://github.com/ashhart/TensorFold) engine. The container, the launcher and seven of the nine engine
patches are theirs.

## Results (2026-12-29, corrected engine)

Answers first, with [`bench/glm53_quality.py`](bench/glm53_quality.py) at temperature 0:

| Check | Correct |
|---|---|
| Short questions, one at a time | 30 / 30 |
| Short questions, 12 at once | 48 / 48 |
| A number hidden in a text of 2,000 to 30,000 words, 8 texts at once | 12 / 12 |
| Reasoning questions, thinking on | 9 / 9 |

Speed, with [`bench/glm53_tp3_probe.py`](bench/glm53_tp3_probe.py): greedy, uncached prompts, 512-token replies, the
engine's own per-request counters, median and range.

| Measure | 3 GPUs |
|---|---|
| Prefill, 3.5K-token prompt | **5,239 tok/s** (5,236–5,256) |
| Prefill, 13.9K-token prompt | **5,212 tok/s** (5,203–5,228) |
| Prefill, 55.4K-token prompt | **4,967 tok/s** (4,501–5,135) |
| Decode, prose, four prompts | **160 tok/s** (100–224) |
| Decode, code, four prompts | **287 tok/s** (262–310) |
| 4 streams, total output | **288 tok/s** (257–289) |
| 8 streams, total output | **406 tok/s** (405–406) |

Decode depends heavily on the text, because it depends on how much of the draft is accepted: 49–70 % of the offered
tokens for these prose prompts, 75–85 % for the code ones. Raw data with every reply's text:
[`results/glm53-tp3-20261229-corrected.json`](results/glm53-tp3-20261229-corrected.json).

Limits, one run each, with a one-off script that is not in this repository:

| Load | Outcome |
|---|---|
| One 960,095-token prompt with five numbers hidden in it | all five returned, 233 s |
| Short questions sent beside that prompt | 26 / 26 correct, 0.7 s mean, 1.2 s worst |
| 8 prompts of ~120K tokens at once | 8 / 8 correct, 210 s for all |
| 16 prompts of ~12K tokens at once | 16 / 16 correct, 38 s for all |
| 20 requests at once | 16 answered, 4 refused with HTTP 429, as `--max-inflight 16` asks |
| Peak memory per GPU | 93,748 / 83,204 / 83,164 MiB of 97,887 |

GPU 0 holds about 10 GB more than the others. That is expected: the experts are cut in blocks of 128, and 16 blocks over
three GPUs come out as 6/5/5.

### Against two GPUs

On the same host and day, through our gateway and with the same client, the two-GPU setup of this engine read prompts at
about 4,500 tok/s and wrote at 125–143 tok/s; three GPUs read at 5,020–5,270 and write at 138–149. So the third GPU buys
about 16 % in prefill, a little in decode, and the memory for the 1M window (the two-GPU setup was run at 524,288).

MiaAI-Lab report 5,174–5,984 tok/s of prefill on two GPUs with an older, more heavily patched engine
([`docs/glm-v2.md`](https://github.com/MiaAI-Lab/GLM-5.3-Flash-2x-RTX-PRO-6000-TensorFold/blob/main/docs/glm-v2.md)).
We have not run that build, so this is not a like-for-like comparison, but three GPUs do not beat it here.

## The two fixes

Both patches are in [`patches/`](patches), numbered to follow the recipe's seven.

### 0008: wrong answers

Symptom: with three GPUs, short questions came back wrong or as nonsense (5 correct of 30 in our test), while two GPUs
answered well. Requests completed normally and the speed looked fine.

Cause: the recipe's patch `0001` adds a kernel, `tf_glm_lat_write_fp8_paged`, that writes the fp8 KV cache. It is started
as a dependent launch but does not wait for the kernel before it, so it can read rows that are not written yet. Nothing
about it is specific to three GPUs: it is a race, and we only saw it lose there. TensorFold's main branch has its own copy
of the kernel with the wait, and a test that requires it.

Fix: one line, `glm_pdl::enter();`. If you run the recipe's `tensorfold-1.3.5` branch with `--kv-cache fp8` and KV pages,
we suggest applying it on two GPUs too. `--kv-cache bf16` also avoided the fault, at the price of a larger cache.

### 0009: slow prefill

Symptom: prefill at 650–940 tok/s with three GPUs, against about 4,500 with two.

Cause: the engine's default exchange (`split`) sends each GPU's rows to every other GPU in one NCCL group. With two GPUs
there is one peer. With three, each GPU sends to two peers at once, and on this host that falls to about 1.5 GB/s. The
same data, one peer at a time, takes a thirteenth of the time. NCCL alone, no model, milliseconds for one third of a
2,048-token chunk ([`bench/nccl_exchange.py`](bench/nccl_exchange.py), NCCL 2.30.7,
[raw output](results/nccl-exchange-20261229.txt)):

| Pattern, 3 GPUs | Default channels | 8 channels |
|---|---|---|
| Send/receive, all peers in one group (the default) | 4.9–5.0 | 4.4 |
| All-gather of the whole partials (`TF_GLM_PREFILL_REDUCE=gather`) | 0.64 | 0.64 |
| Send/receive, one peer a group (patch 0009) | 0.37 | **0.21** |

Fix: one group per peer. With two GPUs the code does exactly what it did before.

Without rebuilding, `TF_GLM_PREFILL_REDUCE=gather` recovers most of it (4,450 tok/s); fix 0008 is still needed.

What each step gave, on 6,000- and 24,000-token prompts:

| Configuration | 6K prompt | 24K prompt |
|---|---|---|
| 0008 + `TF_GLM_PREFILL_REDUCE=gather` | 4,521 | 4,452 |
| 0008 + 0009 | 4,682 | 4,619 |
| + `NCCL_MIN_P2P_NCHANNELS=8`, `NCCL_MAX_P2P_NCHANNELS=8` | 5,422 | 5,306 |
| + `TF_GLM_OVERLAP_PIECES=2` | 5,472 | 5,375 |
| + `TF_GLM_KDA_PAD=1` (production) | 5,389 | 5,258 |

`TF_GLM_KDA_PAD=1` costs about 2 % of prefill and is worth it: a three-way cut leaves some matrices with sizes that do not
pack to 8 bits, and padding them took decode from 130 to 151 tok/s on the same prose prompt.

## Configuration in production

TensorFold 1.3.5, commit `02b324ae9767253d9911d753d5c835a5070eed1b`, the recipe's seven patches and the two above. One
container, one rank per GPU; rank 0 serves the OpenAI-compatible API.

| Setting | Value |
|---|---|
| GPUs | 3 ranks, `RANK_DEVICES=0,1,2` |
| Context and output | `--context 1048576`, `--max-tokens 65536` |
| Concurrency | `--parallel 8`, `--max-inflight 16` |
| KV cache | `--kv-cache fp8`, `TF_KV_PAGES=on`, KV sharding off (it is for two GPUs) |
| Weights | `TF_GLM_DENSE_BITS=8`, `TF_GLM_HEAD_BITS=16`, `TF_GLM_KDA_PAD=1` |
| Exchange between GPUs | default `split` with patch 0009, `TF_GLM_OVERLAP_PIECES=2`, `NCCL_MIN_P2P_NCHANNELS=8`, `NCCL_MAX_P2P_NCHANNELS=8`, `NCCL_P2P_LEVEL=SYS` |
| Drafter | DFlash2, `--drafter-bits 4` |
| Prompt cache | `--prompt-cache-gib 16`, `TF_GLM_HOST_CACHE=1` |
| Prefill beside decode | `TENSORFOLD_PREFILL_SHARE=0.68` (the recipe's default) |
| Memory reserve | `TENSORFOLD_MEMORY_RESERVE_GIB=3.5` per GPU |
| Vision | `--vision --vision-max-images 100` |

The first version also listed `TF_GLM_W8A8`, `TF_GLM_ABSORB_MMA` and `TF_GLM_CE_EXCHANGE`. The launcher still passes them,
but those names do not appear in the 1.3.5 binary, so they do nothing here.

**Checkpoint:** [`Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold`](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold)
in its *ablit* variant: `self_attn.o_proj` of layers 15–43 and MTP layer 45 come from
[drowzeys](https://huggingface.co/drowzeys/keys-GLM-5.3-Flash-NVFP4-ablit-l15-43-mtp-l45), derived from
[`dealignai/GLM-5.3-Flash-UNCENSORED-NVFP4`](https://huggingface.co/dealignai/GLM-5.3-Flash-UNCENSORED-NVFP4); every other
weight is the parent's.

## Applying the patches

```bash
git clone -b tensorfold-1.3.5 https://github.com/MiaAI-Lab/GLM-5.3-Flash-2x-RTX-PRO-6000-TensorFold.git
cp patches/*.patch GLM-5.3-Flash-2x-RTX-PRO-6000-TensorFold/patches/engine/
```

Then build the image as the recipe describes; its Dockerfile applies `patches/engine/*.patch` in filename order. `0008`
needs the recipe's `0001` before it; `0009` also applies to plain TensorFold 1.3.5. Check the result before measuring
anything:

```bash
python3 bench/glm53_quality.py http://127.0.0.1:8020
python3 bench/glm53_tp3_probe.py /path/to/rank0.log out.json http://127.0.0.1:8020
```

## What was wrong with the first version

- **The engine was answering wrong.** The numbers were taken before fix 0008. The probe measured speed and never looked at
  the replies.
- **The decode figures (304 and 324 tok/s) measured repetition.** The probe used `/v1/completions` without the chat
  template. Even on the corrected engine that makes the model repeat one line (`5551. 5551. 5551.`); the drafter guesses
  nearly all of it and the rate rises. The "5.7 tokens per verify round" had the same origin. The probe now uses the chat
  endpoint, real requests, and stores the text.
- **The slow prefill was real, and was listed as an open question.** It is fix 0009. The suspects named then (the ablit
  weights, the power limit) had nothing to do with it.
- **The two-GPU column was MiaAI-Lab's, not ours,** and it was not credited.

The withdrawn data is kept, labelled, in [`results/withdrawn/`](results/withdrawn).

## License

MIT, Hugo L. Espuny, for the text and the benchmark scripts. The files in `patches/` modify TensorFold and the MiaAI-Lab
recipe, both Apache-2.0, and are offered under Apache-2.0.
