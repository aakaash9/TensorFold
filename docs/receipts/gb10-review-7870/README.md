# DSpark-16 CUDA archive qualification for #7870

The published parent and its merge into main passed independently on GB10. Neither build includes the target-serving changes from #7871. The parent build used the source at [c4488ca4](https://github.com/ashhart/TensorFold/commit/c4488ca4f145b58a7f3e2e1d0c9f836376e396f2). The second used merge `94c285ef` with main `82540a56`. [Full Git identities](test.json) and [verified Git manifests](archive-sources.json) identify both trees.

| Build | Archive SHA-256 prefix | ABI and contract | Additional lane, free-memory drop | Proposal IDs |
|---|---|---|---:|---:|
| [Published parent](parent-archive.sha) | `8ec9ca14f97e` | [Passed](parent-contract.log) | 57,409,536 B | [480/480](parent-link.log) |
| [Integration](backend-archive.sha) | `c79f91cb9cff` | [Passed](backend-contract.log) | 57,344,000 B | [480/480](backend-link.log) |

Each build passed both ABI tests, all three adapter kernels, six negative controls, 30 launch records and the limit control. All 150 restored-ring shapes matched. The workspace test checked independent positions and disjoint scratch with shared weights. Per-lane allocations are 22,750,848 B of state and scratch plus 33,554,432 B of cuBLASLt workspace. The free-memory column records the observed change around one fork. The linked-driver logs also record four consecutive fork/close cycles with interleaved proposals and invalid bounds.

The [parent](parent-oracle.log) and [integration](backend-oracle.log) comparisons checked K/V, normalized outputs, vocabulary scores, Markov vectors, top-16 IDs and proposals. Both caught the single-token negative control. The separate linked runs matched 72 blocks per build across lengths 2, 3, 5, 8, 12 and 16, through position 2,523.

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
