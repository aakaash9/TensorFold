# Qwen4 CUDA hyper-connection projections · #7816

[Review request](https://github.com/ashhart/TensorFold/pull/7816#issuecomment-7690211643) · December 14, 2026 · GB10 · TFQ Ultra · 1,048,576-token capacity

Compared main `82540a56` with the local merge of [`a9fd8d5f`](https://github.com/ashhart/TensorFold/pull/7816/commits/a9fd8d5f429f703be10379fc0933b8f9acff3564). The tested merge tree is `1ba96220`. The receipts identify the local merge commit `30c1cf2a`. See [test.json](test.json) for full IDs.

| Projection setting | Main → PR tok/s | Gain | Baseline spread | Speed check | Cold 2K first token, seconds |
|---|---:|---:|---:|---|---:|
| [Default](default-receipt.json) | 22.977 → 23.228 | +1.090% | 1.195% | Within noise | 29.380 → 28.526 |
| [Fast](fast-receipt.json) | 36.378 → 38.446 | +5.685% | 1.172% | Pass | 13.736 → 11.689 |

Each row used the same setting on both sides. The fast row set `TF_QWEN4_FAST_PROJ=1`. The default row left it unset. The default result passed exactness but missed the speed threshold. Cold timings are single observations.

## What matched

- All 335 digests per setting matched between main and the candidate. The default and fast traces also matched each other. Each arm produced 57 full-vocabulary logit digests covering 69 rows and 66 committed target states. Each target state included convolution, recurrent and lexical data and the valid KV prefix. There were also 14 KV-only drafter commits.
- All 60 clean-server requests matched their references across the two revisions and settings. Each single-lane run included greedy and seeded generation, drafting on and off, and a repeated request with 48 cached tokens. Two-lane runs included an intentional streaming disconnect followed by a correct concurrent pair.
- [24 selected kernels](contract.log) passed, with full and partial tiles, BF16 and FP16, down-projection injection and up-projection mixing. All 23 planted faults were detected. The [standalone scalar probe](probe.log) matched all 256 cases with guards intact.

The initial diagnostic assumed a nonempty recurrent frame even on the KV-only drafter and stopped at the first drafted case. The final diagnostic allocates independent scratch space, hashes only present state fields and checks both modes from the beginning. All production binaries were unchanged. No private reference for Ultra was used. These comparisons establish equality against the pinned baseline for the measured cases.

Run `python3 compare.py` from this directory to recheck the recorded comparisons offline. The diagnostic scripts document the temporary probes used for this run. The results apply to the stated integration and checkpoint.
