# Qwen4-35B-A3B MXFP6 on one RTX 5090

Measured against f4ccb0e with PyTorch 2.14.0+cu130 and SM120a on an RTX 5090
with 170 SMs and 96 MiB L2. The model has 40 layers, hidden size 2048, 256
routed experts, top-8 routing and a 512-wide intermediate on a single GPU.

## Full model

The local vLLM 0.34.0 build (6f8bf3ed96) loaded 26.84 GiB in language-only mode. The
comparison used BF16, BF16 Mamba state, NVFP4 KV, FP8 indexer KV, no prefix
cache, native autotuning off, a 1088-token limit, 512 batched tokens, a
four-sequence limit and full decode graphs at 1, 2 and 4 sequences. Each
process generated 96 greedy tokens per sequence from short English prompts
with EOS ignored and detokenization disabled. The table gives the median of
five wall-clock runs after two warmups, including prefill and scheduling,
divided by 96. Generated token ID hashes matched across all seven runs of
both builds at each batch size.

| Batch | Baseline ms/step | Updated ms/step | Time saved |
|---:|---:|---:|---:|
| 1 | 5.988 | 5.828 | 2.7% |
| 2 | 6.538 | 6.325 | 3.3% |
| 4 | 6.997 | 6.855 | 2.0% |

These are single-host results from two sequential processes. Longer contexts,
different sampling settings and HTTP serving can change the gains.

## Routed experts

TP1 uses full W1 and W2 matrices of logical shape [1024,2048] and [2048,512].
For 256 experts, K of at least 512 and fewer than 64 routed rows, the direct
kernel enumerates candidate row starts. Two warp ballots find the owning
expert in the sorted offsets. Only the first row runs that expert's tiles.
This removes most empty CTAs without a separate tile map or any change in
the dot products. At batch 1 the grid has 8 entries along Y instead of 256.
The TP2 specialized kernels are unchanged.

The benchmark includes input quantization, route permutation and scale
packing, W1, SiLU and MXFP8 conversion, W2 and weighted reduction. It takes
fixed top-8 IDs and scores as inputs and excludes router scoring and the
shared branch. Times are microseconds per layer.

| Batch | Warm activation, cold weights, baseline | Updated | Time saved | Rotating baseline | Rotating updated |
|---:|---:|---:|---:|---:|---:|
| 1 | 36.55 | 31.04 | 15.1% | 30.56 | 25.33 |
| 2 | 46.59 | 40.98 | 12.0% | 40.10 | 34.29 |
| 4 | 60.93 | 57.53 | 5.6% | 52.90 | 49.83 |
| 8 | 83.00 | 83.01 | ~0% | 73.95 | 74.01 |
| 16 | 116.72 | 116.76 | ~0% | 107.30 | 107.35 |
| 32 | 165.74 | 165.80 | ~0% | 155.46 | 155.48 |
| 64 | 222.72 | 222.80 | ~0% | 210.31 | 210.35 |

### Decode traffic

The local Qwen4 MXFP6 TP2 runner recorded actual BF16 inputs, top-8 IDs
and scores for 64 requests. Both ranks agreed on all expert IDs. Replay
uses the matching 40 layers of **unsharded** MXFP6 weights. Smaller batches
take the first M rows from each B64 capture. They approximate the load
distribution at that size. The full-model measurements above ran directly
at TP1.

We sampled four consecutive steps after the first full batch and three
further decode steps, skipped 64 steps and sampled four more. Each window
covers 160 layer calls. Active counts distinct IDs. Effective count is
`1 / sum(p_i ** 2)` with `p_i` the fraction of 512 assignments sent to expert
i, independent of the softmax weights. We average per-call statistics.
Each timing is a median over five graph replays. The table above weights
the eight windows equally.

| Input | Active early / later | Effective early / later | B64 baseline µs early / later, warm activation and cold weights |
|---|---:|---:|---:|
| Random token IDs | 98.1 / 108.9 | 26.6 / 27.7 | 175.3 / 190.3 |
| English ShareGPT | 150.3 / 174.4 | 66.6 / 103.3 | 246.4 / 280.0 |
| Chinese Wikipedia | 137.1 / 142.2 | 60.6 / 66.0 | 228.0 / 234.8 |
| Multimodal CSV | 119.1 / 135.2 | 37.9 / 47.2 | 202.1 / 224.9 |

The English sample uses first user turns filtered for ASCII and common
English words. Wiki and random prompts have 512 tokens. The CSV sample uses
single-image conversations, with the final assistant answer removed, at
most 850 rendered text tokens and images scaled to fit 640×640. Greedy
sampling ignores EOS. These samples differ from earlier corpus summaries.

## Cache controls

Before each isolated measurement a GPU kernel reads and writes a buffer
three times the L2 size. Separate kernels touch the chosen operands before
the start event. Dense controls touch equally sized dummy tensors for cold
operands. The MoE test warms the input and routing metadata once, then
preserves natural reuse within the layer, including the activation and
scales that W1 produces for W2. The rotating test runs a continuous graph
across distinct weights, using the actual layers for MoE and a ring of
copies covering at least twice L2 for dense projections. The repeated test
reuses one layer at a time. Repetition alone does not guarantee residency.

External CUDA events and per-call cache preparation change the spacing
between kernels. Compare builds within each measurement mode. Continuous
graph timings are more useful for estimating absolute serving costs.

For the merged linear-attention QKV+Z projection, N=12288 and K=2048,
the baseline times in µs were

| M | Warm A, cold W | Cold A, cold W | Cold A, warm W | Warm A, warm W | Rotating | Repeated |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16.56 | 16.81 | 10.27 | 9.82 | 12.88 | 7.60 |
| 64 | 18.35 | 20.22 | 14.50 | 10.49 | 15.32 | 9.51 |

The dense policy changes target the shared expert. For K=512 and fewer
than 16 output columns per SM, M=9–16, 33–64 and 65–128 use configs 4, 5
and 7 respectively. The narrow projection threshold at M=17–32 moves
from 6 to 6.5 columns per SM. With rotating weights the shared gate/up at
M=32 improved from 3.46 to 3.00 µs and shared down at M=64 from 3.07 to
2.66 µs. Tiny isolated kernels are sensitive to event overhead.

## Reproduction

Build the native library as described in [development](development.md).
Point `MXFP6_LIBRARY_PATH` at each build in turn. Each trace is an NPZ
with `s{step}_l{layer}_ids` and `_weights` arrays [M,8] and an `_x` array
[M,2048] containing BF16 bits stored as uint16. Use the same captures for
both runs. Raw prompts, images and activations are excluded from the repo.

```bash
export PYTHONPATH="$PWD/python"
export MODEL=/data1/models/Qwen4-35B-A3B-MXFP6
python3 benchmarks/benchmark_qwen4_tp1.py --model "$MODEL" --dense \
  --batch-sizes 1 16 32 64 96 128 512 2048 --iterations 2 --repeats 5
python3 benchmarks/benchmark_qwen4_tp1.py --model "$MODEL" --layers 40 \
  --traces "$TRACE_DIR"/B64_C*_r0.npz --steps 0 1 2 3 \
  --prefix-sizes 1 2 4 8 16 32 64 --iterations 1 --repeats 5 --no-repeated
```

Without traces the routed benchmark uses random hidden states and the
checkpoint gate. This mode is useful for a smoke test. Its expert popularity
can differ substantially from real decode.

### Checking the cache assumption with hardware counters

A separate TP1 eager decode run under Nsight Compute used application
replay with cache control disabled and just `dram__bytes_op_read.sum`.
At B1 the merged QKV+Z projection read 20,144,640 bytes, close to its
19,660,800 bytes of weights and scales. The output projection read
6,554,112 bytes for 6,553,600 bytes of weights and scales. This supports
a cold first read of dense weights. Aggregate DRAM bytes cannot resolve
the much smaller activation traffic by themselves.

Use one counter per process to avoid a second profiler replay warming
the operands. For example, with the same model and library as above, run

```bash
for metric in dram__bytes_op_read.sum lts__t_sectors_op_read_evict_normal_lookup_miss.sum
do
  ncu --profile-from-start off --cache-control none --clock-control none \
    --kernel-name-base demangled --kernel-name 'regex:mxfp6_w6a8_small_batch::gemm' \
    --metrics "$metric" --csv --log-file "$metric.csv" \
    python3 benchmarks/benchmark_qwen4_tp1.py --model "$MODEL" --probe-l2
done
```

The first 12 calls use M=1 and distinct linear-attention layers. Each
projection read 18.06–18.44 MiB from DRAM. Its packed matrix contains
18 MiB of FP6 data and 0.75 MiB of scales. Immediately repeating the last
projection twice still read 11.2–11.4 MiB per call in this run. Streaming
weight loads with EVICT_FIRST can miss even under immediate reuse.

The remaining nine calls follow two repeats and comprise three M=8
triplets. Each triplet uses a cold activation, an activation quantized
immediately before the GEMM, then another fresh activation with repeated
weights. The median numbers of L2 read misses for EVICT_NORMAL were
25,158, 24,578 and 2 sectors. Weight scales alone cover 24,576 sectors.
The difference between the first two conditions is consistent with the
fresh activation staying in cache. These counters do not identify individual
tensors. Treat warm activation and cold weights as a first-use model for
decode, with actual cache residency dependent on intervening work, tile
count and expert reuse.
