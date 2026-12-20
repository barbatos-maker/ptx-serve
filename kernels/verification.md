# CT211 CUDA runtime verification

## Pair 3Y · Linear dispatch, split cache and streaming

The C and Rust ABIs expose `bs_linear_dispatch` for all 14 weight types. `bs_gemm` and `bs_gemv` call the same dispatcher. The [header](include/ptx_kernels.h) defines INT4 word order, group metadata and zero-point conventions. The [linear tests](../crates/ptx-ffi/tests/numerical/integer.rs) construct packed input independently and accumulate the dense reference in FP64. W8A8 is compared with both the original input and a CPU simulation of dynamic activation quantization.

Use the following commands on the exclusive TP pair. The numerical test prints the minimum cosines. The split integration test prints the two rollouts, comparisons and memory measurements.

```bash
source /etc/profile.d/barbatos-rust-cuda.sh
export CARGO_TARGET_DIR=/data/barbatos-serve/target
export TMPDIR="$CARGO_TARGET_DIR/tmp" CUDA_CACHE_PATH="$CARGO_TARGET_DIR/cuda-cache"
export PATH="$CARGO_TARGET_DIR/tools/bin:/data/barbatos-serve/bench-build/toolkit/usr/local/cuda-13.3/bin:$PATH"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace -- --test-threads=1 --nocapture
cargo build --workspace --release
cargo run -p ptx-ffi --release --example inkling2_verify -- --live > "$CARGO_TARGET_DIR/inkling2_live.json"
archive=$(cargo build -p ptx-ffi --release --example inkling2_verify --message-format=json |
  python3 -c 'import json, sys
for event in map(json.loads, sys.stdin):
    if event["reason"] == "build-script-executed" and "ptx-ffi" in event["package_id"]:
        print(event["out_dir"] + "/libptx_kernels.a")')
python3 kernels/tests/audit_sass.py "$archive"
nvidia-smi
```

### Measurements on two RTX 5060 Ti GPUs

The [split tests](../crates/ptx-ffi/tests/numerical/split_kv.rs) permute the page table and compare every byte against `KvLayout::quantize_block`. For all 36 pairs on each GPU, pages were identical. The minimum cosine was 0.9999984806 against FP64 attention over the CPU-decoded pages. This isolates errors in attention from quantization loss. The minimum W8A8 cosine against the original activation was 0.9999926696. The SASS audit passed all 149 device functions with zero STL and LDL instructions.

The default interleaved E4M3 path matched 256/256 golden IDs. Including prefill, B=1 OFF reached 98.62 tok/s and B=8 DFlash2 reached 690.66 tok/s. At 500,000 global slots, level-1 sleep reduced usage from 15,101 to 193 MiB per GPU. Wake restored the original memory usage, logits, greedy tokens and speculative acceptance counts.

The [asymmetric test](../crates/ptx-cli/tests/inkling_split.rs) holds capacity fixed at 2,048 global pages and eight sequences. With `--k-cache-dtype fp8_e4m3 --v-cache-dtype int4` and group sizes 64/64, the target KV allocation fell from 596 to 460.96875 MiB per GPU (22.65625%). Sleep used 153 MiB per GPU. The first logits and all 64 generated IDs matched the pre-sleep run after wake.

| Prompt | Full first-logit cosine vs default | Independent greedy matches | Teacher-forced matches |
|---|---:|---:|---:|
| p0_hello | 0.998806685035 | 22/64 | 59/64 |
| p1_code | 0.999590248722 | 64/64 | 64/64 |

Greedy matches compare IDs at equal positions after independent generation. Teacher forcing supplies the same golden history to both models. The difference on p0 shows how an early change can alter later wording.

Two additional live configurations used the same capacity, prompts and golden IDs. These comparisons help distinguish first-token agreement from agreement over the full continuation.

| K / V | Groups K / V | Prompt | Full first-logit cosine | Independent greedy matches | Teacher-forced matches |
|---|---|---|---:|---:|---:|
| INT8 / INT4 | 64 / 32 | p0_hello | 0.998980502268 | 4/64 | 59/64 |
| INT8 / INT4 | 64 / 32 | p1_code | 0.999579734757 | 61/64 | 63/64 |
| BF16 / E4M3 | 64 / 64 | p0_hello | 0.998858579485 | 28/64 | 60/64 |
| BF16 / E4M3 | 64 / 64 | p1_code | 0.999644235690 | 58/64 | 63/64 |

### Streaming

`Engine::session` borrows the engine exclusively. Its first `step` returns the prompt prediction. Each later step runs at most one decode or verification call. Dropping the session cancels it. `generate_stream` invokes a callback for each verified token and stops on `Ok(false)`. For grammar constraints and custom distributions, `stream_logits` receives the full logit row and accepts a token or `None` to stop. Check `prefill_count()` before and after the request and `decode_steps()` during a session. Long prompts still use 64-row tiles in one traversal. When L2 is enabled, the engine can snapshot a completed tile in that traversal.

The [live session test](../crates/ptx-ffi/tests/inkling2.rs) verified a single prefill, incremental decode, cancellation and reuse. A separate release server run on loopback used E4M3 / INT4 with independent group sizes 32 / 64. The client disconnected after five SSE frames on p0_hello. The same server completed p1_code, served a 20-token request with logprobs, entered level-1 sleep and returned to Ready after wake.

The workspace run passed 143 tests with zero failures. Four existing `ptx-text` tests for external models and reference tools were marked ignored. Formatting, Clippy with warnings denied and the release workspace build all passed.

## Pair 2D · Round 3 · Real checkpoints

Run from the workspace on CT211 with both GPUs idle. The example loads the two local checkpoints, uses the supplied token IDs, and never starts a Python or vLLM server. The vLLM rates are comparison values from the fixture and task. The supervisor checks the release archive with `cuobjdump`, runs the scoped Cargo checks, and waits for both GPU workers to exit before the final device query.

```bash
source /etc/profile.d/barbatos-rust-cuda.sh
export CARGO_TARGET_DIR=/data/barbatos-serve/target-wave2d
export TMPDIR="$CARGO_TARGET_DIR/tmp" CUDA_CACHE_PATH="$CARGO_TARGET_DIR/cuda-cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"
export PATH=/data/barbatos-serve/target/tools/bin:/data/barbatos-serve/bench-build/toolkit/usr/local/cuda-13.3/bin:$PATH
cargo run -p ptx-ffi --release --example inkling2_verify
```

The command writes `inkling2_e2e_report.json`, `inkling2_e2e_report.md`, `inkling2.sass` and the three Cargo logs in `CARGO_TARGET_DIR`. A failed gate produces a nonzero exit after the report is written. For a shorter B=1 diagnostic, append `-- --parity`. That mode skips sleep, the cold restart, the batch comparisons and the independent teacher-forced pass.

### What is measured

- The target has 48 logical visits, including the three core passes. Each visit has a distinct FP8 cache and distinct convolution histories. An embedding reduction and two reductions per visit use the two peer inboxes. The model holds 9,902,044,320 payload bytes per rank before alignment and VMM granularity.
- Decode and verification use separate graphs for batch sizes 1, 4 and 8. The 500,000 slots are shared across requests. Only the eight global visits require full-length storage. Local attention and draft context keep bounded windows, with room for a tentative chunk. Rolling back changes the next published position. Rejected entries beyond that boundary are invisible.
- A prefix hit restores the global entries, visible windows and the three previous convolution inputs of each logical visit. Reuse requires the same prefill reduction shape. Level-1 sleep evicts the host prefix arena, releases the live KV and scratch allocations, and backs up the weights. Wake checks both virtual addresses before replay. New prompts repopulate KV.
- Logprob error and cosine use the same 20 golden vocabulary IDs per prompt. Greedy matches count equal IDs at equal positions after independent rollouts. The separate teacher-forced test holds the preceding IDs fixed to isolate single-step disagreements. Its full-logit copies are excluded from throughput.
- The example measures file residency before both process starts. The second process runs after the model releases its checkpoint pages. The cold result includes metadata parsing, sequential reads, two-rank DMA, quantization, tile packing and graph capture. The third process measures the same 903 tensor ranges in file order using a single 32 MiB reader. It releases the checkpoint pages both before and after the measurement. No system-wide cache flush or host suspend is used.

### Round 3 · Bit-exact single-row decode

The review requires 256/256 greedy IDs, internal OFF/ON agreement at all three batch sizes, B=1 throughput of at least 95 OFF and 215 ON, and B=8 throughput of at least 551.4 ON. Throughput includes prefill. The original cold requirement remains visible in `gate2.cold_under_15s` and `pass_with_strict_cold_boot`. Round 3 also accepts `gate2.disk_limited_alternative_pass` for CT211. This requires zero resident file bytes before both cold trials, an independent sequential read longer than 15 s, graph-ready throughput of at least 90% of sequential and a warm graph-ready time below 2.5 s. The first process reports its actual starting residency. A run begun with cold files may lack the warm measurement. The supervisor never primes those files.

- In `src/uva_p2p.cu`, 576 lanes each own four channels. The NVFP4 path sums local expert slots in ascending order, rounds once to BF16, and sends the result to the peer. The same CTA computes the first three history taps during the exchange. After the system-scope handshake, the final tap uses the BF16 peer sum. This removes 96 separate update launches and 44 local slot reductions. The embedding and both exchanges per visit still run.
- In `src/mix.cuh`, the four bank queries, stack mix and controller input normalization share a grid. The bank's MLP message remains available across attention. In `src/projection.cu`, one eight-CTA cluster per stream writes the 144 blended tiles to rank zero's 9 KiB shared row. That CTA keeps the 512-lane RMS tree with two additional warps contributing zeros. The 32-way shard selection applies softcap before resolving ties by lowest valid ID. K and V coefficient projections share a launch.
- In `src/linear.cuh`, the router removes each selected expert from the lanes' registers and evaluates the eight log-sigmoids in parallel. In `src/linear_quant.cu`, 576 lanes keep SiTU and the input pairs in registers, compare the same two NVFP4 encodings, and use streaming loads for the cold expert tiles. The ordered dense K chains remain intact. Idle SMs prefetch the router and MLP controller down weights and the beginning of each packed QKV and output tile. These prefetch blocks never publish peer signals.
- New cases in `crates/ptx-ffi/tests/inkling2.rs` compare all capped logits from a six-row forward against replay through the one-row graph. They also compare a 17-row forward against a 16-token L2 hit followed by one row under the padded 24-row plan.

#### Reproduction and counterchecks

```bash
bin="$CARGO_TARGET_DIR/release/examples/inkling2_verify"
mkdir -p "$CARGO_TARGET_DIR/r3"
"$bin" --off
BS_PROFILE=1 "$bin" --parity
BS_ALL=1 "$bin" --parity
"$bin" --logits > "$CARGO_TARGET_DIR/r3/test.f32"
cmp "$CARGO_TARGET_DIR/r3/r2.f32" "$CARGO_TARGET_DIR/r3/test.f32"
python3 -B kernels/tests/audit_sass.py "$CARGO_TARGET_DIR"/release/build/ptx-ffi/*/out/libptx_kernels.a
```

Run the diagnostics before the full supervisor if comparing warm timings. The Round 2 dump was captured with the original CUDA kernels and the same diagnostic wrapper. Both files contain 4 × 64 × 200,058 little-endian FP32 values in fixture order. `cmp` returned 0 for 204,859,392 bytes. Both SHA-256 digests were `812ac3eba13ec518fb6304fde543305c5c3c6853d374e210243aa958916be15c`. This establishes bit equality between the engine revisions on the 256 fixed histories. The vLLM fixtures supply selected log probabilities, so the vLLM comparison covers those IDs and the greedy sequence.

The archived development runs under `$CARGO_TARGET_DIR/r3` also test the proposed single-CTA controller design. With the intermediate `mix` executable, `./mix --off` recorded 94.41 tok/s in `mix_full.json`. The same executable with `BS_BLEND=1 ./mix --off` recorded 91.89 in `mix_blend.json`. Putting all 144 tiles on a single SM per stream slowed the workload. The final implementation distributes those tiles across the cluster. Including the controller down projection in the cluster also regressed to 91.46 tok/s in `j0.json`. The final build has no experimental switches.

The release diagnostic `--off` measured 98.78 tok/s including prefill and 102.04 decode tok/s. The separate event-instrumented `BS_PROFILE=1 --parity` run recorded profile 34 in milliseconds as follows. Event overhead is included in these section times. All throughput gates use runs without those events.

| Section | NVFP4 | QKV | Mix + mix2 | Head | Out | Peer exchange + update | Attention | MXFP8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B=1 OFF | 2.711 | 2.445 | 1.512 | 1.109 | 1.031 | 0.894 | 0.816 | 0.421 |

#### Round 3 live result on CT211, 2026-12-19 UTC

**All four gates passed under the Round 3 review criteria.** The supervisor returned 0. Both `cold_under_15s` and `pass_with_strict_cold_boot` are false. The accepted disk-limited alternative is true.

All four top tokens, all 256 free-running OFF IDs and all 256 teacher-forced IDs matched the golden data. The mean absolute natural-log error over 80 IDs was 0.000001478197. Minimum cosine was 0.9999999999999996. Per-prompt scores and first disagreements with the external 128-token speculative fixture are unchanged from Round 2. In particular, p2 and p3 diverged from that external run at zero-based steps 98 and 125. All four prompts matched the engine's own ON run over 64/64 positions, including every sequence at B=4 and 8. Both larger batches also reproduced all 128 B=1 ON IDs per request.

| B | OFF tok/s | ON tok/s | OFF decode tok/s | ON decode tok/s | Accepted / steps | Alpha |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 98.60 | 224.09 | 101.81 | 234.80 | 411 / 108 | 3.80556 |
| 4 | 227.18 | 414.29 | 244.65 | 446.32 | 407 / 109 | 3.73394 |
| 8 | 419.83 | 690.96 | 480.62 | 775.44 | 820 / 218 | 3.76147 |

The B=1 OFF gain over the review's 91.14 tok/s was 8.18%. Decode time fell from 10.67 to 9.82 ms per token. B=8 ON exceeded the supplied 551.4 tok/s reference by 25.31%.

Each GPU held 9,443.33 MiB of weight payload. With 500,000 global slots allocated, both GPUs went from 15,101 to 193 and back to 15,101 MiB. Sleep took 5.897 s. Sleeping RSS was 19.371 GiB and cgroup usage was 23.750 GiB. Wake took 1.871 s. The 5,144,576-byte L2 entry replayed exactly before eviction. The first p0 logit row, all 64 greedy IDs, all 128 ON IDs and the acceptance counts survived the round trip. Capacity was measured by allocation. The long-prompt integration case exercises ring wrap from a 2,109-token prompt.

Warm graph readiness took 2.045 s with 19,879,493,632 resident checkpoint bytes before opening. After sleep and release, a new process loaded the model in 52.551 s and was graph-ready at 52.812 s. The independent sequential reader consumed 19,879,325,344 bytes from the same 903 tensors in 50.264 s at 395.50 MB/s. Cold startup achieved 376.41 MB/s, or 95.18% of sequential. The 15 s target would require 1,325.29 MB/s. File residency was zero before each cold trial and at exit. These measurements do not control the host's storage caches.

The supervisor ran `cargo fmt -p ptx-ffi -- --check`, `cargo clippy -p ptx-ffi --all-targets -- -D warnings` and `cargo test -p ptx-ffi -- --test-threads=1`. All returned 0 and 25 tests passed. The release archive disassembled with `cuobjdump --dump-sass` contained 112 functions, zero STL and zero LDL. The separate SASS audit also passed all 112. At exit `nvidia-smi` reported no compute processes and 2 MiB used on each GPU. The reports and the full log are in `inkling2_e2e_report.json`, `inkling2_e2e_report.md` and `r3/all.log` under the target directory.

The following sections describe earlier builds.

### Round 2 numerical diagnosis

The independent vLLM run reproduced all 256 golden IDs. Instrumentation recorded layer boundaries on both ranks before the offline comparison. The engine never consumes reference activations. The four observed prompt/capture row counts were 19/24, 32/32, 52/52 and 30/32.

- At zero-based visit 0 of p0, QKV matched. The first change was rank 1, attention row 2, channel 796. The reference value was 0.013793945 and the prior output was 0.01385498. The output projection then differed in 34 elements. At visit 1 router slot 1 on row 6 selected expert 10 in place of 83. Short attention combines the LSE conversion and sink subtraction with an FMA. Longer prefill rounds the product first. See `src/visit.cu` in `gate_output`.
- After the attention and controller fixes, the first remaining p2 residual discrepancy was visit 44, row 23, channel 404. The TP sum was -0.125 versus -0.12451172. The reference PTX consumes the low FP8 pair in each four-byte word before the high pair. The K grouping affects the ordered HMMA accumulator. `src/repack.cuh` and `src/linear_quant.cu` now use the same order on both operands. The four prefill traces then had zero mismatches at the sampled boundaries over 48 visits. Controller pair preparation uses a contracted first square, with the second square explicitly rounded.
- Splitting the 1536-wide output projection into four independent 384-channel slices reduced p0 to 37/64 and p3 to 58/64. The same diagnostic build with a single ordered K chain matched 64/64 on both. The small router, tap and controller products retain their ordered splits. In the grouped NVFP4 experiment, eight warps splitting K measured 7.864 ms for the B=1 verification NV section versus 7.476 ms without the split. The one-row engine therefore uses a dedicated route and quantization grid and consumes only local slots. The measured split variants and diagnostic logs are under `target-wave2d` (`BS_BFSPLIT.log`, `BS_SPLIT.log`, `BS_NORMAL.log`).
- The row-major model stores canonical dense weights. A 720 MiB per-rank workspace holds discardable low-M tiles and is rebuilt on wake. Wider BF16 products use cuBLASLt with explicit reduction plans. FP8 PTPC uses a cuBLASLt FP32 result and per-row and per-channel scales from 32 rows. The controller applies both gates and the blend together, then performs the RMS reduction in a separate CTA per row. The four bank queries share one grid.
- L2 reuse and mixed prefill check the logical reduction plan. A 16-token prefix of a 19-token prompt uses the short sink. Extending that prefix to a 22-token prompt requires a different sink even though both prompts pad to 24 rows. The integration test exercises both cases and packs a 30+32 pair into one prefill. Keeping the plan check prevents silent changes to previously cached activations.

The independent diagnostics are in `vref.log`, `t0.log`, `mxref.log`, `tmx.log` and `mxorder.log` under the target directory. The last file records only differences. The comparison utilities were removed from the serving build after the diagnosis.

### Round 2 live result on CT211, 2026-12-19 UTC

**Gates 1, 3 and 4 passed. Gate 2 failed.** The CLI returned 1 after writing both reports. B=1 OFF missed the 95 tok/s floor by 3.94 tok/s. Although the disk-limited alternative passed, the uncached process also exceeded the original 15 s requirement. No threshold was relaxed.

| Prompt | First top-20 MAE | OFF / golden 64 | Teacher-forced / 64 | Internal OFF / ON 64 | ON / vLLM ON 128 | First external ON mismatch |
|---|---:|---:|---:|---:|---:|---:|
| p0_hello | 0.000001816 | 64 | 64 | 64 | 128 | — |
| p1_code | 0.000000519 | 64 | 64 | 64 | 128 | — |
| p2_ko | 0.000001964 | 64 | 64 | 64 | 100 | 98 |
| p3_reason | 0.000001614 | 64 | 64 | 64 | 125 | 125 |

All four top tokens matched. The mean absolute error was 0.000001478197 over 80 golden IDs and the minimum cosine was 0.9999999999999996. The external ON comparison covers twice as many positions as the internal parity check. The golden files expose selected log probabilities. This does not establish full-vocabulary bit equality with vLLM.

| B | OFF tok/s | ON tok/s | OFF decode tok/s | ON decode tok/s | Accepted / steps | Alpha |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 91.06 | 223.13 | 93.70 | 233.77 | 411 / 108 | 3.80556 |
| 4 | 225.94 | 413.15 | 243.28 | 445.04 | 407 / 109 | 3.73394 |
| 8 | 417.66 | 689.72 | 477.85 | 774.12 | 820 / 218 | 3.76147 |

The benchmark's graph-ready warm start was 2.002 s. After releasing checkpoint pages, the new process loaded in 54.335 s and was graph-ready at 54.597 s. An independent sequential read of 19,879,325,344 bytes took 52.462 s, or 378.93 MB/s. Both uncached measurements started with zero file pages resident according to `fincore`. The full startup rate of 364.11 MB/s reached 96.09% of sequential. The minimum read rate for 15 s is 1,325.29 MB/s. The host's underlying storage caches were outside the scope of the file-page check.

Both ranks went from 15,103 to 195 and back to 15,103 MiB. Sleep took 5.758 s with RSS 19.377 GiB and cgroup use 23.721 GiB. Wake took 1.819 s. The 5,144,576-byte L2 entry replayed exactly before eviction. The first p0 logits were bit-identical across wake, as were 64 OFF IDs, 128 ON IDs and the acceptance counts. The workload allocated 500,000 global slots and exercised the 2,109-token rollover test.

The scoped formatting and Clippy checks and all 25 tests passed. Both the built-in audit and `python3 -B kernels/tests/audit_sass.py "$CARGO_TARGET_DIR"/release/build/ptx-ffi/*/out/libptx_kernels.a` found 102 functions and no STL or LDL. The final device check found no compute PIDs and 2 MiB on each GPU. Both checkpoint files showed zero resident bytes after the sequential test.

The results below are historical.

### Round 1 observations on CT211, 2026-12-19 UTC

**Overall fail.** Gates 3 and 4 passed. Gate 1 missed the logprob and rollout thresholds. Gate 2 passed internal parity and missed the throughput and startup targets.

| Prompt | Top-20 MAE | Cosine | Greedy match | First difference, zero-based | Same golden history | OFF vs ON |
|---|---:|---:|---:|---:|---:|---:|
| p0_hello | 1.216743 | 0.99962041 | 23/64 | 22 | 59/64 | 64/64 |
| p1_code | 0.012537 | 0.99999973 | 64/64 | — | 64/64 | 64/64 |
| p2_ko | 0.143767 | 0.99999321 | 64/64 | — | 64/64 | 64/64 |
| p3_reason | 0.000002 | 1.00000000 | 56/64 | 48 | 62/64 | 64/64 |

The first token matched 4/4, with mean absolute logprob error 0.343262 over 80 golden IDs. With independent histories, 207/256 output IDs matched. Feeding the exact golden histories isolated seven disagreeing argmax decisions across 256 predictions. The fixtures contain selected logprobs, so these checks cannot establish full-vocabulary equality against vLLM.

The numerical investigation checked split-K rounding in the QKV projections and FP32 reduction order in the loop controllers. In an isolated comparison, contracting the first multiply in each pair during decode moved the first `p3_reason` mismatch to step 4. Keeping separate rounded products in decode and verification, with contracting arithmetic in prefill, restored ID 171960 at step 4. All four now match through step 10. The remaining numerical causes are unresolved.

- On `p0_hello`, the first choice that changed was ID 195646 instead of 14 at step 22. The golden margin was 0.06005 logprob units. The model's top-20 error was already high at prefill. With golden history, decisions differed at 22, 38, 41, 44 and 58.
- On `p3_reason`, the prefill row agreed to about two millionths mean absolute error. At step 48 the model chose 151993 instead of 151646. With golden history, only 48 and 58 differed.

| Batch | OFF tok/s | ON tok/s | OFF decode tok/s | ON decode tok/s | Accepted proposals / sequence steps |
|---:|---:|---:|---:|---:|---:|
| 1 | 79.15 | 193.49 | 81.56 | 203.09 | 400 / 116 |
| 4 | 202.31 | 292.19 | 224.65 | 316.01 | 400 / 116 |
| 8 | 356.63 | 454.67 | 438.91 | 517.71 | 800 / 232 |

The acceptance mean was 3.4483 proposals per sequence step before length clipping, or 4.4483 including the replacement or bonus. All 128 DFlash2 IDs per request at B=4 and B=8 matched their B=1 runs. B=1 DFlash2 achieved 2.44 times the OFF rate on the requested 128- and 64-token runs. The supplied vLLM comparison ranges were 95–98 OFF and 215–286 ON at B=1, and 551.4 ON at B=8.

Graph readiness took 2.287 s with 19,879,493,632 checkpoint bytes resident. With zero bytes resident it took 68.168 s, including 68.103 s in the loader and 0.065 s in graph capture. The uncached case falls inside the supplied 60–90 s vLLM range and misses the 15 s target.

Level-1 sleep evicted a 5,144,576-byte prefix and reduced both devices from 14,361 to 171 MiB in 5.736 s. Sleeping RSS was 18.985 GiB and cgroup use was 23.283 GiB. Wake took 1.791 s. Both devices returned to 14,361 MiB. The complete first logit row was bit-exact, as were the 64 greedy IDs and 128 speculative IDs with their acceptance counts.

All 25 scoped tests, formatting and Clippy passed. The integration test also crossed the 2,112-row draft ring during verification from a 2,109-token prompt. The capacity check allocated 500,000 global slots. A 500,000-token generation was outside the measured workloads. The release archive contained 93 functions with zero STL and LDL instructions. A second build from the workspace produced identical SASS. The final device query showed 2 MiB per GPU and zero compute processes.

## Wave 2B · Earlier kernel-only verification

Run on 2026-12-19 UTC with two RTX 5060 Ti GPUs, CUDA 13.3.73, driver 610.43.02 and Rust 1.100.1. All 22 tests passed serially. Formatting and Clippy with warnings denied passed. The numerical executable contains `.nv_fatbin` and depends on `libcuda.so.1`, `libcudart.so.13` and `libcublasLt.so.13`. The archive defines all 48 C symbols declared by Rust.

## Reproduction

Run on CT211 with both GPUs idle. The PATH additions use the locally staged formatting, Clippy and disassembly tools. The build uses `-O3 -gencode=arch=compute_120a,code=sm_120a`. CUDA 13.3 also tries to assemble generic `compute_120` PTX with the `-arch=sm_120a` shorthand, which rejects the block-scaled FP4 instructions.

```bash
source /etc/profile.d/barbatos-rust-cuda.sh
export CARGO_TARGET_DIR=/data/barbatos-serve/target-wave2b
mkdir -p "$CARGO_TARGET_DIR"
export TMPDIR="$CARGO_TARGET_DIR" CUDA_CACHE_PATH="$CARGO_TARGET_DIR/cuda-cache"
export PATH=/data/barbatos-serve/target/tools/bin:/data/barbatos-serve/bench-build/toolkit/usr/local/cuda-13.3/bin:$PATH
cargo fmt -p ptx-ffi -- --check
cargo clippy -p ptx-ffi --all-targets -- -D warnings
cargo test -p ptx-ffi -- --test-threads=1 --nocapture
for lib in "$CARGO_TARGET_DIR"/debug/build/ptx-ffi/*/out/libptx_kernels.a
do
    python3 kernels/tests/audit_sass.py "$lib"
done
nvidia-smi --query-compute-apps=pid --format=csv,noheader
nvidia-smi --query-gpu=index,memory.used --format=csv
```

## Results

The [Rust tests](../crates/ptx-ffi/tests/) use synthetic inputs and independent CPU formulas, including the two published weight samples from §2.4. These checks cover the kernels and their composition at individual layer boundaries. Checkpoint-level logits and model throughput remain unmeasured.

- In-place BF16 sum was byte-exact at 2,304, 9,216 and 18,432 elements and at two odd lengths. Each paired graph contains two reductions. It ran twice with persistent epoch counters.
- At 18,432 elements, both graphs survived a 256 MiB physical unmap per device. Each GPU went from 399 to 143 MiB. Both original addresses and every restored byte matched. After exit, both GPUs reported 2 MiB and no compute processes.
- All packed activation codes, block scales and used outer scales matched. The MX formats also passed dedicated UE8M0 0 and 255 tests. The activation encoder for MXFP4 uses a power of two rounded up from block maximum divided by 6. Weight buffers use adjacent low-first nibbles after repacking.
- Across M of 1, 3, 4, 8, 9, 16 and 64, the minimum measured cosine for FP32 linear outputs was 0.999999999999999. The maximum absolute error divided by the maximum absolute reference value was 4.65e-8 for NVFP4, 8.58e-8 for MXFP8, 1.40e-7 for FP8 PTPC and zero for MXFP4.
- Target SWA and global attention matched all FP8 cache bytes. Minimum output cosine was 0.999999999958. Maximum absolute error divided by reference peak was 1.51e-4. Tests include positions 1023, 1024, 8191, 8192 and 12345, 8-row verification, and 17-row prefill. Draft context used noncontiguous pages and a future temporary value visible to all eight queries.
- Tests cover sharded embedding, FP32 residual preservation, target and draft RMSNorm, AddNorm, NeoX through position 499999, SwiGLU, softcap masking, depth mixing, three controller passes, both short convolutions, history commits of 0/1/2/3/8/16 inputs, and both draft convolution sides.
- Top-8 ties and selection-only bias, interleaved SiTU and grouped expert execution passed for both weight formats. The full-logit and peer top-16 selectors agreed, including the recorded conditional rows. Sparse host rejection tests cover deterministic and sampled verification, rejected placeholders, bonus tokens and replacement outside the proposed set.

## Projection timings

Wall-clock mean in microseconds per CUDA Graph replay on GPU 0. Each case reused the same synthetic matrix for 10 warmups and 100 measured submissions followed by synchronization. Quantized paths include dynamic activation packing. The warm weight cache makes these timings unsuitable for estimating cold model bandwidth.

| Weight format | N × K | M = 1 | M = 8 | M = 64 |
|---|---|---:|---:|---:|
| BF16 | 2304 × 2304 | 10.271 | 12.316 | 16.918 |
| NVFP4 | 2304 × 2304 | 9.398 | 10.516 | 29.092 |
| MXFP8 | 2304 × 2304 | 22.687 | 28.689 | 182.417 |
| FP8 PTPC | 6912 × 2304 | 17.841 | 20.737 | 134.877 |
| MXFP4 | 768 × 4096 | 10.517 | 12.431 | 41.173 |

## Static SASS counts

[The audit](tests/audit_sass.py) runs `cuobjdump --dump-sass` on the production archive. It checks for native E2M1 block-scaled MMA with UE4M3 and E8, E4M3 MMA, BF16 MMA and system-scope peer instructions. Counts are per device function in the archive. Library-internal cuBLASLt prefill kernels are dynamically loaded and outside this count.

- Linear format numbers 1 through 5 denote BF16, NVFP4, MXFP4, FP8 PTPC and MXFP8 respectively. The second and third tiled-linear parameters enable split K and grouped execution.
- Paged attention modes 0 through 3 denote target, draft, plain FP8 and plain BF16. The second parameter enables split decode.
- AllReduce uses false for one-shot and true for two-shot. ShortConv uses false for static and true for dynamic.

| Kernel | STL | LDL |
|---|---:|---:|
| `all_reduce<false>` | 0 | 0 |
| `all_reduce<true>` | 0 | 0 |
| `attn_res` | 0 | 0 |
| `bf16_gemv` | 0 | 0 |
| `combine` | 0 | 0 |
| `commit` | 0 | 0 |
| `controller_blend` | 0 | 0 |
| `controller_input` | 0 | 0 |
| `correct` | 0 | 0 |
| `draft_conv` | 0 | 0 |
| `draft_store` | 0 | 0 |
| `embedding` | 0 | 0 |
| `gather` | 0 | 0 |
| `group_experts` | 0 | 0 |
| `merge_attention` | 0 | 0 |
| `norm<__nv_bfloat16>` | 0 | 0 |
| `norm<float>` | 0 | 0 |
| `paged_attention<0, false>` | 0 | 0 |
| `paged_attention<0, true>` | 0 | 0 |
| `paged_attention<1, false>` | 0 | 0 |
| `paged_attention<2, false>` | 0 | 0 |
| `paged_attention<3, false>` | 0 | 0 |
| `quantize<2>` | 0 | 0 |
| `quantize<3>` | 0 | 0 |
| `quantize<4>` | 0 | 0 |
| `quantize<5>` | 0 | 0 |
| `residual_finish` | 0 | 0 |
| `residual_start` | 0 | 0 |
| `rope` | 0 | 0 |
| `route` | 0 | 0 |
| `short_conv<false>` | 0 | 0 |
| `short_conv<true>` | 0 | 0 |
| `situ` | 0 | 0 |
| `softcap` | 0 | 0 |
| `swiglu` | 0 | 0 |
| `target_store` | 0 | 0 |
| `tiled_linear<1, true, false>` | 0 | 0 |
| `tiled_linear<2, false, false>` | 0 | 0 |
| `tiled_linear<2, true, false>` | 0 | 0 |
| `tiled_linear<2, true, true>` | 0 | 0 |
| `tiled_linear<3, false, false>` | 0 | 0 |
| `tiled_linear<3, true, false>` | 0 | 0 |
| `tiled_linear<4, false, false>` | 0 | 0 |
| `tiled_linear<4, true, false>` | 0 | 0 |
| `tiled_linear<5, false, false>` | 0 | 0 |
| `tiled_linear<5, true, false>` | 0 | 0 |
| `tiled_linear<5, true, true>` | 0 | 0 |
| `top16<false>` | 0 | 0 |
| `top16<true>` | 0 | 0 |
| `walk` | 0 | 0 |
| `warp_linear<2>` | 0 | 0 |
| `warp_linear<3>` | 0 | 0 |
| `warp_linear<4>` | 0 | 0 |
| `warp_linear<5>` | 0 | 0 |

All 54 functions passed.
