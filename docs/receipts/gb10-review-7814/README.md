# Qwen4 CUDA expert ranking · #7814

[Review request](https://github.com/ashhart/TensorFold/pull/7814#issuecomment-7690211239) · December 14, 2026 · GB10 · TFQ Balanced · 1,048,576-token capacity

Compared main `82540a56` with the local merge of [`539306b9`](https://github.com/ashhart/TensorFold/pull/7814/commits/539306b982292fcfbaf05d32ea08788cd5087018). The tested merge tree is `4a0bdf2c`. The receipt identifies the local merge commit `b0e0f980`. See [test.json](test.json) for full IDs.

## Results

- The native server improved from 23.292 to 24.169 tok/s in the [four-run comparison](default-receipt.json). The gain of 3.765% exceeded baseline variation of 1.654%. Cold first token for 2,048 input tokens went from 29.056 to 27.969 seconds in one run per arm.
- The [production routing kernels](probe.log) selected the same 524,288 expert IDs and BF16 weight bytes across 65,536 rows. Inputs included 648,604 NaNs, repeated logits, infinities and signed zero. The kernel contract passed its numerical checks and caught all four planted faults.
- Separate instrumented runs compared 2,720 dispatches covering 12,360 routed rows. Every score, ID and weight digest matched. All 59 full-vocabulary logit digests, covering 73 rows, matched too.
- Each clean server passed seven single-lane requests including seeded sampling, drafted and plain decoding and a 48-token cache reuse. All eight two-lane requests matched, including both requests after a streaming disconnect.
- At three concurrent clients, both temperatures produced matching outputs on all 12 requests per build, checked against solo, serial and the other build. The two repetitions at each temperature had observed overlap. Three-lane servers used copies only. Single-lane servers used MTP and copies. The concurrency test covered correctness only.

The two clean builds used the same checkpoint and identical launch settings. The performance check passed locally without private golden data or a signing key. These results measure the listed GB10 and checkpoint. They do not establish speed on other hardware.

Run `python3 compare.py` from this directory to recheck the recorded comparisons offline. The diagnostic scripts document the temporary probes used for this run. The results apply to the stated integration and checkpoint.
