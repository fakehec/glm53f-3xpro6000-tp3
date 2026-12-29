# GLM-5.3-Flash on 3× RTX PRO 6000 Blackwell — TP3 serving recipe & benchmarks

Production serving recipe and reproducible benchmarks for **GLM-5.3-Flash** tensor-parallel on
**3× NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB each)**, sized for a 1,048,576-token context window
with an fp8 KV cache and DFlash2 speculative decoding.

- **Engine:** `tensorfold-native 1.3.5`, one rank per GPU inside a single container; rank 0 serves the
  OpenAI-compatible HTTP API, the other ranks follow its steps over NCCL (loopback + `NCCL_P2P_LEVEL=SYS`,
 IB disabled — single node, no fabric).
- **Checkpoint:** [`Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold`](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold)
  (EXL3 4.0 bpw, 164 GB on disk) with an *ablit* transplant: `self_attn.o_proj` of layers 15–43 and MTP
  layer 45 replaced by the NVFP4-derived "keys" tensors authored by
  [drowzeys](https://huggingface.co/drowzeys/keys-GLM-5.3-Flash-NVFP4-ablit-l15-43-mtp-l45)
  (from [`dealignai/GLM-5.3-Flash-UNCENSORED-NVFP4`](https://huggingface.co/dealignai/GLM-5.3-Flash-UNCENSORED-NVFP4));
  layers 0–14/44, experts, vision, QKV, embeddings and the head stay the parent EXL3 weights.
- **Drafter:** DFlash2 speculative decoding model (4-bit, 2.2 GB) as a separate mount.

## Serving configuration (as deployed, 2026-12-28 image)

| Setting | Value |
|---|---|
| Topology | 3 ranks, TP=3, `RANK_DEVICES=0,1,2`, rank 0 = HTTP + NCCL rendezvous |
| Context / output | `--context 1048576`, `--max-tokens 65536` |
| Concurrency | `--parallel 8`, `--max-inflight 16` |
| KV cache | `--kv-cache fp8`, paged (`TF_KV_PAGES=on`), head bits 16 (`TF_GLM_HEAD_BITS=16`) |
| Weights/attention knobs | `TF_GLM_DENSE_BITS=8`, `TF_GLM_W8A8=0`, `TF_GLM_ABSORB_MMA=0`, `TF_GLM_CE_EXCHANGE=1` |
| Speculative decoding | `--drafter /dflash2 --drafter-bits 4` |
| Prompt cache | `--prompt-cache-gib 16`, host tier on (`TF_GLM_HOST_CACHE=1`) |
| Prefill co-scheduling | `TENSORFOLD_PREFILL_SHARE=0.68` (long prefills yield ~10 decode rounds per 2,048-row chunk) |
| Memory reserve | `TENSORFOLD_MEMORY_RESERVE_GIB=3.5` per GPU |
| Extras | vision on (`--vision --vision-max-images 100`), custom chat template, no update checks / live tail |

Every rank receives the same flags; the rank runner starts followers first, rank 0 last, and tears down
in reverse (drain, then SIGTERM cascade) so a container stop never leaves orphan ranks.

## Benchmarks — 2026-12-29, idle engine, single stream unless noted

Method: greedy (`temperature 0`), cache-cold prompts (randomised per run, `cached=0` verified), numbers
taken from the engine's own per-request log lines (`ttft=`, `decode=`, `tok/s=`, `accepted=`), 3–4
repetitions, median reported. Probe: [`bench/glm53_tp3_probe.py`](bench/glm53_tp3_probe.py); raw data:
[`results/glm53-tp3-20261229.json`](results/glm53-tp3-20261229.json).

| Metric (512 out tokens, DFlash2 on) | TP3, this repo (2026-12-29) | TP2 reference¹ (2026-10-31) |
|---|---|---|
| Cold prefill, 4K tok | **937 tok/s** | 5,174 tok/s |
| Cold prefill, 16K tok | **744 tok/s** (best run 932) | 5,883 tok/s |
| Cold prefill, 64K tok | **864 tok/s** | 5,984 tok/s |
| Decode, prose, greedy | **304 tok/s** (256–361) | 184.6 tok/s |
| Decode, code, greedy | **324 tok/s** (268–373) | 301.6 tok/s |
| 4 concurrent streams, aggregate output | **344–446 tok/s** | 394.6 tok/s |
| Drafter yield, prose | ~5.7 emitted tokens / verify round | 2.75 / round (64% of offered land) |

¹ Second-rank layout, 91-patch image, overnight slot — not like-for-like with today's 3-rank production
(see next section).

## TP2 → TP3 prefill delta (open question)

Cold-prompt prefill on the 3-rank layout measures **0.65–0.94k tok/s**, ~5–6× below the 5.2–6.0k tok/s
documented for the 2-rank layout in October. Decode and multi-stream aggregate are equal or better.
The third GPU was added to widen the KV pool for the 1M-context multi-stream guarantee; candidates for
the gap (not yet isolated on production): rank synchronization shape at TP3, the ablit checkpoint
swap, per-GPU power envelope. Engine log cross-check: independent production chat traffic shows the
same ~0.9k tok/s on cold prefixes, so the number is real and not an artifact of the probe.

## Lessons

- **One container, one rank per GPU** keeps the deployment to a single unit of work: identical flags
  everywhere, rank 0 is the only HTTP endpoint, and NCCL needs only loopback + `P2P SYS` on a single
  host. Tearing down followers-first/rank0-last with a drain window makes restarts clean.
- **`PREFILL_SHARE=0.68` is the difference between "concurrent" and "crawl"**: at the default share a
  decoding stream gets one round per 2,048-row prefill chunk (~2–5 tok/s with ~390 ms gaps); at 0.68
  each chunk services ~10 decode rounds first. Replies are byte-identical either way.
- **fp8 KV pages + a 16 GiB prompt cache with a host tier** is what makes a 1,048,576-token context and
  8-way parallelism fit in 3× 96 GB with headroom: repeated agent prefixes (system + tools) hit
  30–43k cached tokens of ~44k-token requests in production logs.
- **DFlash2 at 4-bit is the decode story**: ~5.7 tokens per verify round on prose lifts single-stream
  decode past 300 tok/s on a 96 GB-class part — while prefill stays memory/fabric-bound.
- **Benchmark on an idle engine and read the engine's own counters**: end-to-end wall clocks on a
  shared production server silently include other tenants' prefills; the per-request
  `ttft/decode/tok/s` log lines are the ground truth and make runs reproducible months later.

## License

MIT — Hugo L. Espuny.
