# Split FP16 MTP and EXL3 packing on GB10 · #7813

[ABBA receipt](exl3-receipt.json) · Main `82540a56` → merge `8a188778` of `5145da81`. Decode improved from **25.15 to 38.02 tok/s** (+51.16%, baseline spread 3.92%). Main selected copied proposals. The merge selected MTP plus copies. Both used `TF_QWEN4_CUDA_EXL3=1` and the same [5.05 bpw snapshot](snapshots.json).

| Cold input | Main first token | Merge first token |
|---|---:|---:|
| 2,048 tokens | 10.57 s | 10.16 s |
| 8,192 tokens | 42.98 s | 41.37 s |

One observation each, zero cached tokens, repeated IDs `[8029,13053,20956,9197,198]` and 16 output tokens. Both response hashes matched at both lengths.

### Byte comparisons

- All 232 output positions matched the full BF16 target logits from serial main. The same histories matched at 279 distinct committed-state points summed across requests, with 26 partial keeps. The comparison checks convolution, recurrence, lexical state and valid KV prefixes. It includes the terminal sampling rows and excludes discarded proposals. Repeated positions must retain the same state.
- On 32 real routed inputs, separate FP16 gate and up projections matched a single CUDA projection of the same FP16 matrices concatenated by row. This is a controlled comparison at the same precision. The production fused BF16 checkpoint layout is a different storage format.
- Every pitched copy matched its contiguous input row by row. Of 28,341 checks, 11,151 used six-bit EXL3 matrices, 6,549 used seven-bit matrices and 10,641 used other matrices. This includes ordinary target packing.
- Replayed the same 519-token prompt with and without the MTP trace sink during prompt absorption. The full graph and cache-only path produced identical state and logit digests across the five passes (128/128/128/128/6 rows). Six wrapped reads matched direct row reads.
- Both builds returned the same 15 clean-server responses, including seeded sampling, 48-token cache reuse and two-client recovery after disconnect. All 488 focused host tests passed.

### Memory

An [isolated repeat](memory) sampled process high-water RSS and system MemAvailable every 100 ms. No compilation ran during this panel. The original panel overlapped probe builds. All response hashes matched the repeat.

| Lanes | Peak RSS, both builds | Available drop, main → merge | Minimum available, main → merge |
|---|---:|---:|---:|
| 1 | 21.66 GiB | 48.56 → 52.97 GiB | 69.44 → 65.03 GiB |
| 2 | 21.66 GiB | 73.19 → 80.24 GiB | 44.75 → 37.91 GiB |

The drop is initial minus minimum available memory on the entire GB10. These numbers include the server, CUDA and other system activity. RSS alone excludes some GPU allocations.

### Recheck

Run `python3 compare.py` here for the saved comparisons. Use `python3 tools/perf_receipt.py verify PATH` from the tested tree for the standard public check. The speed gate requires a gain above both 0.5% and the baseline spread. Private golden references are maintained upstream.

[Git identities](test.json) identify the clean merge and main. Both built with `zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc -j5` using Zig 0.17.0 and CUDA 13.0.88. All ABBA runs used one lane, a 1,048,576-token limit, default projections, the default receipt pack, disabled prompt caching, `--draft --check-draft` and the same checkpoint on both sides. The context figure is capacity. Exact input lengths are in the recorded requests. Only diagnostic builds used the included probes. [Image digests](confirmation.txt) compare their projection and hyper-connection kernels against the timed builds.
