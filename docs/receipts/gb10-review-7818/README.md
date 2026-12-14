# Qwen4 GDN save on GB10 · #7818

`1445bcc8` merged into `82540a56` matched the reference throughout. The isolated ABBA runs averaged **+0.43%** across six rates per arm. Only one cleared the speed check. I would treat this as a measured reduction in kernel time with a small, uncertain effect on end-to-end decode.

### TFQ Balanced · one lane · 1,048,576-token capacity

| Run | Main tok/s | Merge tok/s | Gain | Main spread | Speed check |
|---|---:|---:|---:|---:|---|
| [Initial](pass1-receipt.json) | 23.392 | 23.776 | +1.644% | 2.174% | Below spread |
| [Isolated 1](pass2-receipt.json) | 23.759 | 23.780 | +0.090% | 0.160% | Below 0.5% |
| [Isolated 2](pass3-receipt.json) | 23.699 | 23.820 | +0.511% | 0.313% | Pass |
| [Isolated 3](pass4-receipt.json) | 23.602 | 23.763 | +0.682% | 0.714% | Below spread |

The initial run overlapped the end of CPU host tests during startup. The isolated average excludes it. All four receipts passed integrity and output checks. Both builds used the same default projections, automatic drafts, one stream and disabled prompt caching for ABBA. A separate cold 2,048-token prompt took 28.96 → 27.91 s to first token, one observation per build.

### Correctness

- All 9,270 convolution and recurrent frame pairs matched by layer, position and row. The candidate used the fused kernel 2,040 times. All 73 full-vocabulary BF16 logit rows and 68 target-state comparisons matched, including seven partial commits. The KV comparisons also covered 16 drafter-only commits.
- All 15 requests matched across the two clean builds, including seeded output, 48-token cache reuse, two concurrent clients and lane reuse after a streamed disconnect. The four focused host suites passed 486 tests.
- The [CUDA contract](gdn.contract.log) passed its gates, caught the planted failure and passed the launch limit. The [stride probe](frame-equality.log) compared 5,162,926,080 bytes over 1/2/4/8/16 rows with no differences and caught the width-minus-one control. For four rows the copy sequence took 24.59 µs per layer and the single launch took 4.10 µs.

### Recheck

Run `python3 compare.py` here. From the tested tree, use `python3 tools/perf_receipt.py verify PATH` for each receipt. The standard speed test requires a gain above both 0.5% and baseline spread. The public verifier cannot check the maintainer’s private reference.

The [source identities](test.json) identify the tested trees. Build each with `zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc -j5`. [Snapshot identifiers](snapshots.json) record the cached files. The default receipt pack used `--draft --check-draft`. The loopback wrapper selects port 8888. Only disposable copies used `instrument2.py` and `state_probe.py`. The [CUDA image digests](confirmation.txt) match their clean builds.
