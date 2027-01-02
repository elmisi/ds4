# DGX performance branch

## December 27, 2026 · Rebase onto upstream 859d5381

[Integration and GB10 test report](docs/REBASE_GX10_20261227.md).
The 0731 long-context and log-probability tests passed. Driver memory
errors and incomplete model checks keep deployment on hold.

## November 4, 2026: rebase onto upstream b3f50180

The branch now includes upstream `b3f50180`, preserving all 40 local commits
and the local GB10 defaults. The tile-8 MoE down launches now use the upstream
decode stream; the F16 pair path keeps both the local unordered option and
the upstream derived-weight chunk path. The removed HC/RoPE fusion bundle
remains removed. Split-K remains opt-in. No performance benefit is inferred
from carrying these changes forward.

The native build and host checks are recorded in
[the November 4 rebase report](docs/REBASE_GX10_20261104.md). GPU/model gates
and performance measurements from older reports are historical and have
not been repeated for this candidate. Production binaries are unchanged.

## September 14, 2026: current upstream rebase

The local branch was rebased onto upstream `9139e2ae`. At 250000 populated
tokens the rebased candidate retained essentially all previous DGX decode
throughput and remained about 3.1% faster than upstream, while prefill matched
upstream and was about 2.4% slower than the previous DGX tip. Frontier logits
were byte-identical across all candidates, and the rebased build passed exact
16/16 recall at 254932 tokens plus the long-context, golden, CUDA and frontend
gates.

See the [September 14 benchmark report and CSVs](speed-bench/gx10_gb10_main_rebase_20260914/README.md).

## September 7, 2026: validated 256K upstream integration

The 37 DGX commits were rebased onto upstream `b6af0ad`, preserving the
validated GB10 optimizations. Candidate `73bbdff` passed the long-context,
logprob/golden, CUDA, snapshot and real-output gates before promotion.

At 250000–258192 actual tokens, three alternating A/B/C runs measured
approximately 2% higher decode throughput than the previous DGX tip `9dfa943`
and 3.6–3.8% higher than upstream. Prefill and overall benchmark wall time
were essentially unchanged. The 12 full-logit comparisons against the old
DGX branch were identical. These are Flash 0731 Q2 results, not GLM claims.

Keep target-only decoding, temperature 1, thinking, top-p 1, min-p 0.05,
and decode graphs disabled for general 256K use. DSpark is not a transparent
default speedup: opportunistic changes sampling, exact did not improve cold
task completion, and prose decode was slower. A smaller prefill chunk avoided
swap pressure but made cold prefill substantially slower.

See the [256K validation report and CSVs](speed-bench/gx10_gb10_256k_20260907/README.md)
for commits, commands, quality checks, temperature and memory caveats.

`dgx-performance` is the performance-oriented development branch for
NVIDIA DGX Spark / GB10 and related CUDA deployments. It deliberately keeps
[`main`](README.md) available as a clean upstream mirror. This document records
the functional differences introduced on this branch; it is not a claim that
every change should be merged upstream as a single patch.

## Scope

The branch has two complementary goals:

- improve one-token CUDA decode performance for DeepSeek V4 Flash on GB10
  without increasing KV-cache allocation;
- make large GLM 5.2 deployments practical through selected-expert SSD
  streaming, bounded GPU weight caching, and a distributed DGX launcher.

The benchmark artefacts are part of the branch and are linked below. Results
are hardware- and model-specific; use them as reproducible A/B references, not
as universal performance claims.

## CUDA decode path

The safe GB10 default retains the unordered one-token F16 matmul, Q8 decode
input cache, CUDA token-split synchronization avoidance, and the tile-8 MoE
down-projection tuning below. CUDA decode-graph capture is disabled by default
on GB10.

The former HC/RoPE fused-decode bundle is deliberately absent: it corrupted
autoregressive continuations on this hardware even with decode graphs disabled.
Commit `8393c5d` removed the bundle after the real high-thinking API smoke
failed; the current measurements and service use the corrected path.

### CUDA experiments and GB10 defaults

The tile-8 row-span MoE down-projection kernel is enabled by default on
GB10/sm_121. It improves prompt prefill and leaves generation throughput and
KV-cache sizing effectively unchanged. It can be disabled for an A/B with
`DS4_CUDA_NO_MOE_DOWN_TILE8_ROWSPAN=1`. The positive switch remains available
to test the same kernel on other CUDA devices.

The F16 experiments below remain intentionally opt-in rather than part of the
default decode path:

| Switch | Implementation | Branch decision |
| --- | --- | --- |
| `DS4_CUDA_MOE_DOWN_TILE8_ROWSPAN=1` | Tile-8 row-span MoE down-projection kernel on non-GB10 CUDA devices. | Default on GB10/sm_121; use `DS4_CUDA_NO_MOE_DOWN_TILE8_ROWSPAN=1` to opt out. |
| `DS4_CUDA_F16_SPLITK=1` | Deterministic two-pass split-K one-token F16 matmul, with a fixed 4 MiB CUDA scratch buffer. | Retained for A/B and diagnostics; the unordered F16 default measured faster. |
| `DS4_CUDA_ORDERED_F16_MATMUL=1` | Legacy ordered F16 path. | Retained only as an A/B reference. |

The split-K experiment does not change KV-cache sizing. Its real-model
logprob-vector run exposed the same pre-existing CUDA golden mismatch with and
without split-K, so it should not be considered a strict logprob-golden path
until that independent issue is resolved.

## GLM 5.2 SSD streaming and memory behaviour

The branch extends the CUDA GLM path so that selected routed experts can be
streamed from SSD while using a bounded GPU weight cache. It adds cache recycling
between layers, selected-expert cache management during batch prefill, and the
supporting GPU interface. The Metal implementation supplies a no-op recycler so
the shared graph flow stays portable.

The GLM prefill flow also:

- honors the full-layer prefill threshold in the indexed-prefill path;
- reuses/evicts selected-expert cache entries at the configured budget instead
  of failing on overflow views;
- loads IQ2 dequantization LUTs unconditionally in the batch MoE expert-tile
  kernels.

`run-glm52-server-dgx.sh` is an operational launcher for a two-host DGX setup.
It selects coordinator or worker role, assigns the layer range, enables
SSD streaming, provides bounded-cache and memory-guard defaults, and can run
inside a transient user systemd service. Every setting is overridable through
its documented `DS4_*` environment variables.

## Build and validation

`make cuda-spark` remains the DGX Spark build target. The current default is `CUDA_SPARK_ARCH=sm_121`, mapped to native
`sm_121a` cubins by the upstream Makefile. `CUDA_SPARK_ARCH=sm_N` remains
available for controlled A/B builds; older no-arch measurements are historical. `make cuda-generic` remains the generic local CUDA target.

The CUDA regression target now includes:

```sh
make cuda-regression
```

- `cuda_long_context_smoke`
- `cuda_fused_decode_smoke`
- `cuda_splitk_smoke`

The latter two validate the branch-specific fused decode and split-K paths
against their reference behaviour.

## Measured results

All figures below are recorded ASUS GX10 / NVIDIA GB10 runs from the versioned
artefacts in this branch. They use the same model and benchmark command within
each A/B; the linked benchmark README records the exact model path, build flags,
context allocation, prompt, and raw CSV files. Throughput is tokens per second.

### Upstream rebase validation (2026-08-31)

After fast-forwarding `main` to `ec7642c`, the branch was rebased without merge
commits and validated at `35ae260`. Against the exact pre-rebase `4caae72`
binary, the 32-frontier DeepSeek V4 Flash sweep improves mean prefill by 1.817%.
An alternating three-run 32K/256-token control improves mean prefill by 2.856%
and mean generation by 0.498%; long-context, logprob, local golden-vector, CUDA
smoke, and real-output gates pass. Reproduction data and logs are in
[`speed-bench/gx10_gb10_upstream_rebase_20260831/`](speed-bench/gx10_gb10_upstream_rebase_20260831/).

### Speed-compatible DGX Spark snapshot

This table deliberately mirrors the `Machine`, `Backend`, `Context`, `Prefill`,
and `Generation` columns in the upstream [`README.md` Speed section](README.md#speed).
It uses the same DeepSeek V4 Flash Q2 0731 GGUF, the standard *Promessi sposi*
prompt, 2,048-token incremental prefill steps, and 128 greedy generation tokens
at the same four context frontiers. This fresh branch run was built with
`CUDA_ARCH=sm_121` and used `DS4_CUDA_DECODE_GRAPHS=0`.

| Machine | Backend | Context | Prefill | Generation |
| --- | --- | ---: | ---: | ---: |
| DGX Spark GB10, 128 GB | CUDA | 2048 | 830.90 t/s | 21.62 t/s |
| DGX Spark GB10, 128 GB | CUDA | 16384 | 869.54 t/s | 17.53 t/s |
| DGX Spark GB10, 128 GB | CUDA | 32768 | 850.89 t/s | 16.66 t/s |
| DGX Spark GB10, 128 GB | CUDA | 65536 | 821.55 t/s | 15.86 t/s |

These values are the 2026-08-11 `dgx-performance` snapshot at `240e9d7`,
measured on the local NVIDIA GB10 after the correctness rollback. The complete
32-frontier CSV, command, build flags, and provenance are in
[`speed-bench/gx10_gb10_current_safe_20260811/`](speed-bench/gx10_gb10_current_safe_20260811/).

### Fused decode versus upstream main (historical, reverted)

On the refreshed ASUS GX10 / NVIDIA GB10 benchmark, over 49 common contexts
from 2k to 100k tokens, the fused decode path measured **+5.0% average
generation throughput** with **-0.09% average prefill throughput** and no
KV-cache-size delta. The benchmark uses a forced post-frontier snapshot to
avoid prompt replay between frontiers; the timed throughput measurement remains
an ordinary CUDA run.

This result is retained only as historical evidence: the fused path was removed
in `8393c5d` because it generated corrupted continuations. It is not a current
`dgx-performance` speed claim; use the safe snapshot above instead.

| Context | Main generation | DGX branch generation | Generation delta | Main prefill | DGX branch prefill | KV delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 15.30 | 16.11 | +5.29% | 365.45 | 366.64 | 0 |
| 32,768 | 14.55 | 15.28 | +5.02% | 330.19 | 329.05 | 0 |
| 65,536 | 13.95 | 14.63 | +4.87% | 283.82 | 283.43 | 0 |
| 100,000 | 13.40 | 14.03 | +4.70% | 246.45 | 245.63 | 0 |

The method, raw CSV files, and charts are in
[`speed-bench/gx10_gb10_fused_hc/`](speed-bench/gx10_gb10_fused_hc/).

### Tile-8 MoE down projection on GB10

With the current DeepSeek V4 Flash 0731 GGUF, a fresh-process A/B at a 2,048
token frontier and a 262,144-token allocated context measured **+5.6% average
prefill throughput** (369.18 to 389.98 t/s). Generation was neutral (18.30 to
18.34 t/s); tile8 is therefore a prompt/context-ingestion optimization rather
than a decode-speed claim. Both variants planned 85.31 GiB of model, KV, and
buffer memory. The inputs, raw samples, and reproduction command are in
[`speed-bench/gx10_gb10_tile8/`](speed-bench/gx10_gb10_tile8/).

### Upstream `main` MMQ comparison

On 2026-08-04, the same 0731 IQ2XXS/w2Q2K Flash GGUF and 262,144-token
allocation were compared with upstream `main` at `b7e9f00`. The upstream raw
MMQ path improved prefill from 386.33 to **441.93 t/s** (**+14.4%**) versus
the deployed tile8 branch, but reduced steady decode from 18.34 to 17.14 t/s
(**-6.5%**) and increased first-token latency from 70.37 to 75.76 ms.

Upstream's default aligned-artifact path built 78.71 GiB of derived CUDA
weights, then did not produce a benchmark result. No OOM or NVIDIA Xid was
logged, but that default is not a deployment candidate on this configuration.
The successful MMQ run deliberately disabled those artifacts; its quality
smoke prompt produced the same correct deterministic answer as the branch.
Keep `dgx-performance` as the service baseline until the artifact failure and
decode regression are resolved. The commands, exact environments, CSV, and
quality-smoke result are in
[`speed-bench/gx10_gb10_main_mmq/`](speed-bench/gx10_gb10_main_mmq/).

### F16 split-K experiment

Across nine refreshed measured frontiers, split-K was **-1.3%** in generation throughput
versus the final unordered default, while still outperforming the legacy
ordered F16 path. That is why split-K remains opt-in.

| Context | Final default generation | Split-K generation | Ordered F16 generation | Split-K vs default | Default vs ordered |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 18.92 | 18.63 | 18.19 | -1.53% | +4.01% |
| 10,240 | 16.03 | 15.81 | 15.48 | -1.37% | +3.55% |
| 18,432 | 15.98 | 15.77 | 15.44 | -1.31% | +3.50% |
| 26,624 | 15.81 | 15.60 | 15.28 | -1.33% | +3.47% |
| 34,816 | 15.19 | 15.00 | 14.70 | -1.25% | +3.33% |
| 43,008 | 15.03 | 14.85 | 14.56 | -1.20% | +3.23% |
| 51,200 | 14.88 | 14.70 | 14.43 | -1.21% | +3.12% |
| 59,392 | 14.72 | 14.54 | 14.26 | -1.22% | +3.23% |
| 65,536 | 14.61 | 14.42 | 14.15 | -1.30% | +3.25% |

| Variant | Average generation | Average prefill |
| --- | ---: | ---: |
| Final unordered default | 15.69 | 332.63 |
| Split-K opt-in | 15.48 | 331.77 |
| Legacy ordered F16 | 15.17 | 331.97 |

KV-cache sizing was identical in every refreshed split-K run. The opt-in path
reserves one fixed 4 MiB CUDA scratch allocation. This refresh measures
throughput only; it does not repeat the separate `/usr/bin/time -v` RSS A/B.

The full experiment, memory accounting, validation notes, CSV files, and charts
are in [`speed-bench/gx10_gb10_splitk_f16/`](speed-bench/gx10_gb10_splitk_f16/).

### CUDA architecture A/B

On the refreshed GB10 run, an explicit `sm_121` build was generation-neutral
(**+0.5% average**) but averaged **-3.3% prefill throughput**. The
no-explicit-architecture build is therefore the `cuda-spark` default.

| Context | `sm_121` generation | No-arch generation | Generation delta | `sm_121` prefill | No-arch prefill | Prefill delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 19.37 | 18.92 | +2.4% | 388.30 | 388.38 | -0.0% |
| 10,240 | 16.06 | 16.03 | +0.2% | 355.08 | 372.74 | -4.7% |
| 18,432 | 15.99 | 15.98 | +0.1% | 342.19 | 358.07 | -4.4% |
| 26,624 | 15.82 | 15.81 | +0.1% | 331.04 | 345.37 | -4.1% |
| 34,816 | 15.23 | 15.19 | +0.3% | 318.59 | 331.13 | -3.8% |
| 43,008 | 15.09 | 15.03 | +0.4% | 303.06 | 313.70 | -3.4% |
| 51,200 | 14.93 | 14.88 | +0.3% | 293.57 | 303.70 | -3.3% |
| 59,392 | 14.77 | 14.72 | +0.3% | 284.39 | 293.46 | -3.1% |
| 65,536 | 14.65 | 14.61 | +0.3% | 278.45 | 287.16 | -3.0% |

The method and artefacts are in
[`speed-bench/gx10_gb10_sm121/`](speed-bench/gx10_gb10_sm121/).

## Change map

| Area | Main files |
| --- | --- |
| CUDA kernels, decode fusions, Q8 cache, MoE tuning, SSD weight cache | `ds4_cuda.cu`, `ds4_gpu.h` |
| Decode-graph integration, GLM prefill/decode flow, memory guard | `ds4.c` |
| Shared cache-recycler compatibility | `ds4_metal.m` |
| DGX build target and CUDA smoke-test targets | `Makefile` |
| Distributed GLM server operation | `run-glm52-server-dgx.sh` |
| Focused CUDA validation | `tests/cuda_fused_decode_smoke.c`, `tests/cuda_splitk_smoke.c` |
| Benchmark data and methodology | `speed-bench/gx10_gb10_*/` |

For the exact code history, compare the branch against `main`:

```sh
git log --oneline main..dgx-performance
git diff --stat main...dgx-performance
```
