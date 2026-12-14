# Indexed CUDA state commits on GB10 · #7815

Main `82540a56` and merge `caa4bdf3` of `c65bf29d` matched across all seven frame, KV and snapshot comparisons. A diagnostic copy used a two-layer state layout on the CUDA backend, a four-row window and deterministic input bytes. Each snapshot was restored into a second stream primed with a different committed frame. The indexed build required a nonzero destination. Recaptured payloads and token histories had to match.

- A two-of-four keep established the initial state. An injected copy error during relocation poisoned the transaction. Reset and replay restored the original bytes. Zero acceptance retained the same prefix. Full acceptance advanced it, then the next commit wrapped to the beginning. Aborting the next forward preserved that state, and generation resumed.
- Ultra matched at all 69 full-vocabulary logit rows, 66 model-state commits, 13 synthetic state commits and 93 KV comparisons across 12 prompts, including three partial model commits and three controlled partial keeps. The seven snapshot payloads are also recorded separately.
- The 15 clean-server cases matched on both builds, including 48 tokens of cache reuse, seeded sampling, two concurrent clients, a streamed disconnect and the two replies after it. The disconnect check compares resumed service outputs. The controlled abort additionally compares bytes.
- The focused host suites passed 487 tests. A separate cold 2,048-token prompt took 29.17 → 28.53 seconds to first token on Ultra, one run per build.

### Decode

| Profile and run | Main tok/s | Merge tok/s | Gain | Main spread |
|---|---:|---:|---:|---:|
| [Balanced, isolated](balanced/balanced-receipt.json) | 23.429 | 24.008 | +2.473% | 1.600% |
| [Ultra, isolated](pass2-receipt.json) | 23.226 | 23.504 | +1.197% | 0.423% |
| [Ultra, CPU tests running](pass1-receipt.json) | 22.944 | 23.450 | +2.208% | 1.343% |

All three receipts passed the standard public check. The isolated Ultra result is the more useful estimate because the initial Ultra run overlapped host tests. Each pair used a single GB10. Balanced used the original checkpoint revision `71e11fe3`. Both Balanced builds also agreed on the 12-prompt diagnostic, including 73 full logit rows, 68 model commits and all seven snapshot checks.

### Recheck

Run `python3 compare.py` here for the saved comparisons. Use `python3 tools/perf_receipt.py verify PATH` from the tested tree for the standard public check. The speed gate requires a gain above both 0.5% and the baseline spread. Private golden references are maintained upstream.

[Git identities](test.json) identify the clean merge and main. Both built with `zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc -j5` using Zig 0.17.0 and CUDA 13.0.88. All ABBA runs used one lane, a 1,048,576-token limit, default projections, the default receipt pack, disabled prompt caching, `--draft --check-draft` and the same checkpoint on both sides. The context figure is capacity. Exact input lengths are in the recorded requests. Only diagnostic builds used the included probes. [Image digests](confirmation.txt) compare their projection and hyper-connection kernels against the timed builds.

### Live cancellation on Balanced

The [disconnect probe](cancel/cancel.py) closed a 512-token stream after the first content, then issued the original request and a fresh control. Both arms restored the same 65,673,216-byte snapshot during the interrupted request and reused 48 tokens after it. Every snapshot transfer compared the source and destination bytes for each frame and KV region. All 445 trace entries matched across the four requests, including 19 on the interrupted stream. The resumed text matched the cold control.

An initial capture sampled the log while background snapshot work was finishing. The repeat waited for a quiet log after each request. Run `python3 cancel/cancelcheck.py` to compare the repeated traces. [The hook](cancel/addsnapshot.py) ran only on copies of the two diagnostic builds.
