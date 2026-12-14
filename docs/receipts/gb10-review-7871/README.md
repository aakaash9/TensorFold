# DSpark-16 on GB10 · #7871

Main `82540a56` and the [clean merge](test.json) of `aac1d02b` were tested with 1,048,576-token capacity. The comparison changes the proposal method for one active session. The target still verifies proposals. Shared rounds use copies.

| Target | Main tok/s | DSpark tok/s | Gain | Main spread |
|---|---:|---:|---:|---:|
| [TFQ Balanced](balanced-receipt.json) | 23.404 | 26.974 | +15.253% | 1.104% |
| [TFQ Ultra](ultra-receipt.json) | 22.529 | 26.660 | +18.336% | 0.431% |
| [EXL3 5.05 bpw](exl3-receipt.json) | 25.163 | 41.435 | +64.663% | 3.910% |
| [TFQ Balanced, repeat](balanced-repeat-receipt.json) | 23.553 | 27.218 | +15.559% | 0.281% |

The standard receipt runner takes a common server argument list. [This wrapper](receipt_port.py) pins the loopback port and adds `--drafter` only when launching the candidate. The stock binary, candidate binary and target checkpoint are identified inside each receipt. No scoring or verifier code changed.

A launcher reset the selected profile for one intended EXL3 run. The embedded checkpoint ID and the actual server argument both identify Balanced. The [extra Balanced receipt](balanced-repeat-receipt.json) retains the original label for auditability. The corrected launcher selects each checkpoint explicitly. The offline checker verifies each ID.

### Target verification

All **624 full-vocabulary output positions** matched serial main, including the final sampling rows. Convolution, recurrence, lexical state and valid KV prefixes matched at **551 committed positions** summed across requests. The 114 partial keeps include 25 on Balanced, 49 on Ultra and 40 on EXL3. Repeated positions must preserve the committed bytes. The comparator discards logits from rejected proposals. It checks the final sampling rows before completion rolls back the transaction.

Each target passed seven single-lane cases on main, the unlinked build and the linked build with DSpark enabled. These included greedy and seeded sampling, serial and drafted output, and prompt reuse. Balanced also passed two-lane concurrency and recovery after a streamed disconnect. Those tests check output equality across shared and single-client rounds. The focused host suites passed 487 tests.

### Archive and workspace

The [exact linked archive](head-archive.sha) passed both ABI tests, all three adapter kernels, six planted controls, 30 launch checks, the launch-limit control and 150 restored-ring shapes. It matched all 480 proposal IDs against the reference scheduler in a separate executable. The source-level fixture also matched the intermediate outputs and caught its changed-token control. See [#7870](https://github.com/ashhart/TensorFold/pull/7870#issuecomment-7692572679) for the standalone backend builds.

The ABI build relinked the server. The original binary check detected a different digest. Comparing both files located 16 differing bytes, all within the two randomized build-directory names embedded in the source paths for `q4_weight_loader.cpp` and `q4_core_kernels.cuh`. Substituting a common label for those path components in memory gave byte-identical files. The code and CUDA payload sections matched as built. [Section digests](rebuild.txt) list the ABI build first. All clean candidate measurements and receipts used the unmodified ABI-tested binary `fa5f50e7`.

**Additional lane memory.** The earlier [README](https://github.com/aakaash9/TensorFold/blob/aac1d02ba173e1b5e8365d4a7ded675914f4b7d1/docs/receipts/qwen4-dspark16-gb10/README.md) used the first run’s free-memory drop, 57,470,976 bytes. The [JSON](https://github.com/aakaash9/TensorFold/blob/aac1d02ba173e1b5e8365d4a7ded675914f4b7d1/docs/receipts/qwen4-dspark16-gb10/device-results.json) used the repeat, 57,344,000 bytes. Both passed. The current workspace run measured 57,344,000 bytes. The test subtracts two device-wide `cudaMemGetInfo` readings around a fork. That quantity varied by 126,976 bytes across the earlier runs. The explicit per-lane allocations stayed fixed at 56,305,280 bytes (22,750,848 for Work plus 33,554,432 for the cuBLASLt workspace). Weights are shared. The figures exclude the separate target KV budget.

### Recheck

Run `python3 compare.py` here for the saved comparisons. Use `python3 tools/perf_receipt.py verify PATH` from the tested tree for the standard public check. The speed gate requires a gain above both 0.5% and the baseline spread. Private golden references are maintained upstream.

[Git identities](test.json) identify the clean merge and main. Both built with `zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc -j5` using Zig 0.17.0 and CUDA 13.0.88. All ABBA runs used one lane, a 1,048,576-token limit, default projections, the default receipt pack, disabled prompt caching, `--draft --check-draft` and the same checkpoint on both sides. The context figure is capacity. Exact input lengths are in the recorded requests. Only diagnostic builds used the included probes. [Image digests](confirmation.txt) compare their projection and hyper-connection kernels against the timed builds.

## Reproduction

Use the commits in [test.json](test.json) and an independent checkout of [ALDRISE at 42ec68eb](https://github.com/Aldrise/aldrise-qwen4-spark/tree/42ec68eb1f2b355607295fce34aa164dd73631bd). The ten backend inputs are pinned in [source.sha256](source.sha256). The scheduler fixture also checks the digest of `q4_engine.cu` in [external.sha](external.sha). [compiler.txt](compiler.txt) records the compiler and library hashes. [drafter.sha](drafter.sha) covers all five [v3 Q3 payload files](https://huggingface.co/ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121/tree/e4a1629fd7a50695edf74bf4dc8bcd7e9c7a8a06/dspark16_v3_q3).

From each source tree, with `ALDRISE` and `DRAFT` pointing at those source and payload directories, run

```sh
zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc -j5 -Ddspark16-src="$ALDRISE" --summary all install test-dspark16-abi test-dspark16-contract
zig build -j4 --summary all test-dspark16-host
python3 -B zig/tests/cuda/dspark16/compare.py "$ALDRISE" /usr/local/cuda/bin/nvcc "$DRAFT"
```

The host-only build skips the archive test by design. Both tests run in the ABI build. The contract extracts the actual adapter image from the archive and checks it against the reference. The FAIL lines in the saved contract excerpts are the planted controls.

The normal forward comparison builds the adapter from source. As a separate check, `link-test.py` links `archive-driver.cu` to the actual static archive and records each proposal from its public C ABI. A separate executable records the pinned scheduler’s token IDs before the negative control. To repeat, place both scripts next to each clean build tree and an `aldrise` directory pointing to the pinned checkout, export `DRAFT`, then run `python3 -B link-test.py TREE`. The `*-abi.ids` and `*-ref.ids` files contain position, block length and all proposed IDs.

These checks use the real Q3 weights and seeded synthetic target taps and embeddings. The scheduler and adapter share external kernels and library code. They establish agreement on these cases and do not independently certify every external primitive. Run `python3 archive-check.py` here to verify the saved comparisons offline.
