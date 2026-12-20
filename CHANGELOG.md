# Changelog

Notable user-facing changes are recorded here. There are no earlier verified
release entries.

## Unreleased

- Update SentencePiece to v0.2.3 and package its shared runtime library so the
  module-built Abseil/Protobuf targets remain encapsulated behind the installed
  Pocket TTS target; apply a small embedded-build patch to avoid SentencePiece's
  invalid standalone install export.
- Added public native and matched-reference benchmark scripts under
  `benchmarks/`; model, voice, tokenizer, executable, corpus, and reference-root
  paths are explicit arguments or environment overrides, and benchmark outputs
  use unique local run directories that refuse to overwrite existing files.
- Pin the official Pocket TTS Python benchmark reference to a verified Git
  commit and require a clean checkout before running matched comparisons.
- Add UTC run identifiers, JSON schema metadata, latency percentiles and
  dispersion, explicit thread counts, and source/artifact provenance to native
  benchmark reports.
- Decouple real-model native inference tests from developer-local model
  directories by exposing explicit optional CMake file paths. Add an opt-in,
  non-installed Qt manual workbench that drives the generator CLI and exposes
  model selection, generation settings, playback, and JSON diagnostics.
- **Repository layout and public documentation (2026-12-19):**
  - Moved automated C++ tests into `tests/unit/` and the installed-package
    consumer into `tests/package-consumer/`, with `tests/CMakeLists.txt`
    including the test group.
  - Corrected the README repository and CI badges, removed a link to a local
    benchmark artifact, and clarified that Python and model downloads are not
    required or included in the native build workflow.
  - Verified the reorganized tests on Windows x64 and Linux x86_64 (CTest
    **8/8** on each with local model assets); a clean public-source tree with
    no local dot directories built and passed CTest **7/7**.

- **Public C ABI, shared-library builds, and packaging (2026-12-18):**
  - Added a C99/C11 FFI surface (`include/pocket_tts/pocket_tts_c.h`,
    `src/pocket_tts/pocket_tts_c.cpp`) exposing opaque engine, voice, and
    session handles, file/memory loading, generation, voice cloning, streaming,
    and thread-local `pocket_tts_last_error()` across a `noexcept` boundary.
  - Added shared-library support (`-DPOCKET_TTS_BUILD_SHARED=ON`,
    `build.ps1 -Profile CPU-SHARED`, `package-release.ps1 -Profile CPU-SHARED`),
    MSVC `WINDOWS_EXPORT_ALL_SYMBOLS`, and relocatable Unix/macOS
    `INSTALL_RPATH` (`$ORIGIN` / `@loader_path` for libraries,
    `$ORIGIN/../lib` / `@executable_path/../lib` for CLIs).
- **Zero-temp-file memory loading, concurrent multi-session execution, and CPU
  pipelining:**
  - Added `Engine::load_from_memory()` and `Engine::load_voice_from_memory()`
    (plus C API equivalents) with bounds-checked GGUF and Safetensors parsing.
  - Enabled concurrent execution of multiple `GenerationSession` instances on
    one loaded `Engine` via isolated per-session CPU backends/threadpools and
    `std::shared_mutex` lifecycle synchronization.
  - Added opt-in CPU Flow LM + Mimi pipelining
    (`GenerationOptions::enable_pipeline`, `--pipeline`) producing bit-exact
    PCM output, and fixed `total_generation_seconds` reporting in `--stream`
    mode.
- **Hardware backends, precision, and hardening:**
  - Wired optional GGML Metal (`POCKET_TTS_GGML_METAL`) and Vulkan
    (`POCKET_TTS_GGML_VULKAN`, `build.ps1 -Profile VULKAN`,
    `--backend metal|vulkan`) backends and Windows/Linux ARM64 build support
    (`build.ps1 -Architecture ARM64`, x86-guarded portable flags); Metal and
    Vulkan remain hardware-unverified.
  - Added `avoid_cuda_mmf` GEMM padding on CUDA (routing 2..16-column
    non-quantized GEMMs to cuBLAS exact F32 instead of Ampere+ `mmf.cu`
    TF32/FP16 Tensor Core kernels) and a live GGML `CPU_REPACK` trait probe for
    quantized 2D tensors (safely activating ARM64 NEON+DotProd/I8MM and x86
    repack kernels without hardcoded ISA assumptions).
  - Hardened `build.ps1` and `package-release.ps1` for Windows ARM64
    (`-Architecture ARM64`, optional `-Toolset ClangCL`, automatic
    `windows-arm64` / `windows-x64` package naming and manifest platform
    detection, PE-machine validation for every packaged executable/DLL, and
    an early MSVC ARM64 `PORTABLE` guard).
  - Added native Windows ARM64 `CPU` and `CPU-SHARED` Release CI on
    `windows-11-arm`, including build, CTest, install, and release-package
    generation.
  - Added `pocket-tts-c-api-test`, `pocket-tts-hardening-test` (malformed
    GGUF/tokenizer/voice/PCM fuzz cases, memory-load parity, pipelining parity,
    3-thread concurrent sessions, pure-GGML op parity), and GitHub Actions
    ASan+UBSan and ThreadSanitizer (TSan) CI jobs.
  - Fixed multilingual text normalization for UTF-8 Latin-1 first-letter
    capitalization (`ä/ö/ü/é/... -> Ä/Ö/Ü/É/...`) and added missing `*_24l` /
    `*_refl` preset aliases (`french_24l`, `spanish_24l`, `italian_24l`,
    `portuguese_24l`, `dutch_24l`, `english_*_refl_2026-10`) in
    `src/pocket_tts/engine_text.cpp`.
  - Extended `benchmarks/benchmark_pocket_tts_matched.py` with phase-tolerant STFT
    audio metrics (`log_spectral_distance_db`, `spectral_convergence`,
    `native_rms_dbfs`, `reference_rms_dbfs`, `duration_ratio`) and unit tests
    in `tests-py/test_pocket_tts_benchmark.py` (backward-compatible JSON/MD
    output, pure NumPy).
- **Cross-platform verification (2026-12-19):**
  - **Windows (Ryzen 7 9800X3D, RTX 3060, MSVC 19.50, CUDA 13.3, commit
    `88bf742` + follow-up benchmarks):**
    - `CPU` static and `CPU-SHARED` Release builds each passed CTest **8/8**
      and installed cleanly with zero project warnings; `CUDA` Release passed
      **9/9** and installed cleanly.
    - **CUDA `avoid_cuda_mmf` 120-frame re-measurement (5 runs):** max PCM
      delta dropped from `~8,035` (`RMSE ~468`) to **`160` (`RMSE 6.39`)** at
      `0.626 s` (`15.33x RTF`, `1.88x` vs. PyTorch CUDA, batch 1) and
      `0.503 s` (`19.09x RTF`, `2.31x`, batch 4); CUDA remains experimental
      pending perceptual validation.
    - **CPU 120-frame `GGML_CPU_REPACK` + `--pipeline` (5 runs, 8 threads):**
      BF16 `0.653 s` (`14.70x RTF`) without pipeline vs. **`0.488 s`
      (`19.67x RTF`, `+34%` throughput, SHA-256 bit-identical)** with batch
      `--pipeline` (`first_audio` `29.3 ms -> 40.2 ms`); `q8_0` reached
      **`0.500 s` (`19.21x RTF`, `254.8 MiB` working set)** with no obvious
      audible regression in a six-pair informal listening check (kept
      experimental).
  - **Linux (GCC 12.2, GGML 1.3.0):** Shared-library Release passed CTest
    **7/7** including relocatable external package consumption; ASan+LSan+UBSan
    (`detect_leaks=1:halt_on_error=1`) passed **6/6** with zero leaks and zero
    undefined behavior.
  - **Windows ARM64 (Snapdragon 7c Gen 2, Windows 11 build 26100, MSVC 19.44,
    GGML 1.3.0, 2026-12-19):** Native `CPU` and `CPU-SHARED` Release builds
    and installs each passed CTest **7/7**. Both release ZIPs passed PE-machine
    validation, the installed CLI tools ran natively, and the Python benchmark
    unit tests passed **15/15**. Real-checkpoint generation/performance was not
    measured.

- **Windows real-checkpoint verification (Ryzen 7 9800X3D, RTX 3060, MSVC
  19.50, GGML 1.3.0, 2026-12-17):** CPU and CUDA Release builds/installations
  succeeded; CTest passed `6/6` on CPU and `7/7` on CUDA, and Python passed
  `24` tests with `2` skipped. On CPU, native generation was `2.45x` faster
  than Python for a fixed 120-frame request, while the long natural-EOS result
  differed by up to `374` int16 PCM steps. CUDA was `1.96x–2.34x` faster in
  the measured 120-frame cases but differed by up to about `8,000` PCM steps.
  These speed measurements do not establish audio quality; CUDA and
  quantization remain experimental.

- **German checkpoint pilot (Windows CPU, 2026-12-17):** The official
  `german` and `german_24l` checkpoints converted and generated audio against
  the official Python implementation. In a matched 92-frame, temperature-`0`
  comparison using the `juergen` preset, native generation was `2.25x` and
  `2.61x` faster respectively; maximum PCM deltas were `4` and `20` int16
  steps. At temperature `0.3` with natural EOS, durations differed
  substantially (`16.80` vs `11.84` seconds for `german`; `19.52` vs `7.28`
  for `german_24l`) and common-prefix PCM drift was high. This is a limited
  one-voice diagnostic, not a perceptual quality or release-readiness claim.

- **Voice-cloning conditioning refinements**:
  - Added pause-boundary window snapping to `condition_voice_prompt()`
    (`VoiceCloneOptions::enhanced()`): when `max_duration_seconds` trims a long
    voice prompt, the window end now snaps backward (up to 4 s) to the latest
    interior quiet pause (`>= 60 ms`) and snaps the start forward past cut-off
    leading syllables instead of slicing mid-word (covered by regression
    coverage).
  - Adjusted `VoiceCloneOptions::enhanced().target_rms_dbfs` from `-20.0F` to
    `-18.0F` (standard speech active level) so normal close-mic prompts are not
    attenuated while quiet prompts gain `+4.3..+5.0 dB` with soft-knee limiting.
- **Real-checkpoint Linux verification (4-core AMD Zen 3, GCC 12.2, GGML 1.3.0,
  `tts_b6369a24.safetensors`, 2026-12-17)**:
  - **CTest `6/6` passed** (including real-checkpoint inference and
    pause-snapping regression coverage); Python verification passed activation
    parity, all 15 local v3 voice states, and matched-benchmark checks (with
    both rollover/long-chunk gates passing against PyTorch `1T`: `2 <= 5` and
    `10 <= 12`; PyTorch 2.6.0-CPU `4T` diverges from its own `1T` output by
    `16` on this host while native C++ remains bit-exact across `1..8` threads;
    no tolerances loosened).
  - **Long-output PCM drift root cause proven**: layer parity is
    `1.04e-7..4.77e-6`, fused CPU custom ops add `0.00` drift, and perturbing
    PyTorch itself by `3e-7` at `flow_lm.input_linear` reproduces `max = 110` at
    frame 40 — confirming autoregressive Flow LM Jacobian sensitivity rather
    than a native runtime bug.
  - **Real-checkpoint voice-cloning audit**: all 6 locally available clone
    prompts reach clean natural EOS (`50–68` frames, `-18.1..-22.3 dBFS` RMS,
    zero clipping) at listening temperatures (`0.3` / `0.7`); the earlier
    low-level noise collapse was isolated to `temperature = 0.0` in both
    PyTorch and Native.
  - **Selective quantization & matched CPU benchmarks**: `q8_0` was the
    best-performing tested quantized profile on that Linux setup (`157.3 MiB`
    `-30%`, `262.8 MiB` RSS `-20%`,
    exact EOS match `139/139f` & `34/34f`, `LSD = 1.52 dB` / `SpecCorr = 0.9916`,
    `4.63x` (`b1`) / `5.27x` (`b4`) RTF on 4 Zen 3 cores — `3.12x` faster than
    matched PyTorch 2.6.0-CPU with `5.4x–9.0x` lower peak RSS); `q6_k` is
    optional pending listening review; `q4_k` shows `+26%` EOS drift and is not
    recommended. These quantization recommendations are specific to the Linux
    measurements; Windows quantized outputs have separate EOS and PCM
    divergence and have not received subjective listening assessment.
- **GGML v1.3.0 native runtime & memory architecture overhaul**:
  - **Streaming GGUF loader (`no_alloc = true`)**: reads tensors directly from
    disk into the backend weight buffer via a single reusable scratch buffer
    instead of duplicating the full model file in host RAM, preserving identical
    model fingerprints while cutting load-time peak RSS by **65%** (`745 MiB` ->
    `260 MiB` after load, `331 MiB` during generation on the 100M-dim BF16 Linux
    benchmark).
  - **Hardware-accelerated lossless CPU `F16` staging**: on CPUs with hardware
    FP16->FP32 conversion (`AVX-512`, `AVX+F16C`, or ARM `FP16`), stages
    `BF16`/`F16` 2D projection and SEANet convolution weights into `GGML_TYPE_F16`
    (verifying finite range `|v| <= 65504`; bit-exact for `|v| >= 6.1035e-5` or
    `0`, `<= 2.98e-8` subnormal rounding below) so GGML executes fast native
    F16xF32 SIMD kernels with `F32` accumulation (`GGML_PREC_F32`) instead of
    slow BF16 fallback paths.
  - **Persistent `ggml_threadpool_t` with adaptive spin-poll**: eliminates
    per-graph threadpool spawn/teardown overhead and reduces spin-wait
    oversubscription tail spikes when thread count reaches the logical core
    count, while keeping thread counts `1..N` bit-exact.
  - **Reusable `generate_runtime` + O(1) voice-prefix KV caching**: reuses the
    runtime KV/Mimi backend buffers across `Engine::generate()` calls and skips
    re-uploading/clearing the voice KV prefix when the loaded voice fingerprint
    is unchanged.
  - **Zero-allocation fused CPU GGML custom ops**: fused `ggml_exact_gelu_tanh`,
    `ggml_exact_rope`, `ggml_streaming_conv1d`, and
    `ggml_streaming_convtranspose1d` on CPU (pure-GGML path retained for CUDA
    and parity testing), maintaining `< 1e-5` parity vs pure GGML and bit-exact
    determinism across thread counts.
  - **Opt-in batched Mimi decode (`GenerationOptions::decoder_batch_frames`,
    `--decoder-batch-frames 1..8`)**: batches 1..8 Mimi latent frames per graph
    dispatch in `Engine::generate()` (default `1` preserves bit-exact parity
    with `GenerationSession`).
  - **Opt-in voice-cloning prompt conditioning & diagnostics**: added
    `VoicePromptAnalysis`, `analyze_voice_prompt()`, `VoiceCloneOptions`
    (`exact_upstream()` default, `enhanced()` preset), 3-arg
    `Engine::clone_voice(pcm, sr, options)`, anti-aliased Blackman-Harris
    windowed-sinc resampling (`resample_mono_pcm`), zero-phase Butterworth HPF,
    pause-aligned high-SNR speech window selection, smooth RMS downward-expander
    noise gate, and soft-limited RMS normalization (`-18 dBFS`). Added CLI flags
    `--clean-voice-prompt`, `--resample-voice`, `--max-voice-seconds`, and
    `--decoder-batch-frames` plus WAV chunk/sample-rate hardening in
    `tools/pocket_tts_wav.hpp`.
- Updated the native runtime dependency from **GGML v1.2.0 to v1.3.0**. Kept
  PTQ1.0 ternary quantization disabled until Pocket TTS quality, CPU/CUDA
  kernel support, and release-corpus parity are measured.

- Rewrote inference execution onto **whole-stage GGML v1.2.0 compute graphs**
  (`GgmlGraphExecutor` + exact F32 primitives `ggml_exact_gelu_tanh`,
  `ggml_streaming_conv1d`, `ggml_streaming_convtranspose1d`):
  - **Flow LM Graph**: full prefill and 1-step decode on CPU/CUDA with
    persistent backend KV cache, native GQA head broadcast, `ggml_rope_ext`,
    and exact F32 tanh-GELU.
  - **Flow Net Graph**: cached timestep embeddings per `decode_steps` and up to
    16 sampler steps unrolled in a single GGML graph across all 4 flow types.
  - **Mimi Decoder Graph**: fused Mimi Decoder Transformer + all 11 streaming
    SEANet `Conv1d`/`ConvTranspose1d` layers into a single graph dispatch, with
    an **exact ping-pong sliding-window KV cache** resolving the prior
    ring-buffer context-rollover audio mismatch.
  - **Zero-duplicate weight staging**: staged all weights into a single GGML
    backend buffer and freed raw GGUF host memory immediately after load, plus
    removed OpenMP contention from `engine_audio_ops.cpp` / `engine.cpp`.
- Added full upstream **2M & 7M model support** (`english_2m_2026-10`,
  `english_7m_2026-10`, `german_24l`): GQA (`flow_attn_dim`,
  `flow_num_kv_heads`), low-rank `LUTConditioner` (`conditioner_rank`),
  `pointwise` flow sampler, GQA voice-state cloning/saving, and pinned
  Hugging Face revisions in the downloader.
- Added **infinite-length text support**: safe word-boundary splitting for
  arbitrarily long unpunctuated clauses and upstream-exact
  `GenerationOptions::teacher_force_previous_chunk` (`--teacher-force-previous-chunk`)
  in both `Engine::generate()` and `GenerationSession`.
- Overhauled the native engine (`src/pocket_tts/`) to execute Flow LM, Mimi
  decoder, and Mimi encoder transformer projections through a persistent
  `GgmlMatMulRunner` (`ggml_gallocr_t` + pre-allocated metadata arena) supporting
  full-precision (`F32`, `F16`, `BF16`) and quantized (`Q8_0`, `Q6_K`, `Q4_K`)
  weights with `F32` accumulation on CPU and optional CUDA.
- Added dynamic model-architecture discovery supporting 6L and 24L Flow LM
  models, `lsd`/`flow_matching`/`drifting`/`pointwise` flow samplers, optional
  `z_proj`, `insert_bos_before_voice`, dynamic `mimi.downsample` output
  dimensions (`512` and `32`), and models with or without voice-cloning weights.
- Added native HuggingFace `tokenizer.json` support (Unigram and BPE via yyjson)
  alongside SentencePiece `.model`, plus canonical upstream multilingual
  character-replacement tables (`english`, `german`, `french`, `spanish`,
  `italian`, `portuguese`, `dutch`, `english_18m_2026-10`), post-quote
  punctuation cleanup, and decimal-number gluing.
- Upgraded the native Safetensors-to-GGUF converter (`pocket-tts-converter` /
  `pocket-tts-convert` / `tools/pocket_tts_convert.ps1`) with full architecture
  metadata inference, `--language`, `--name`, `--overwrite`, and Pocket-TTS-aware
  selective quantization (`none`, `f16`, `q8_0`, `q6_k`, `q4_k`) targeting Flow
  LM transformer attention and FFN weights only.
- Fixed `GenerationSession` true incremental streaming: isolated per-session KV
  caches and Mimi states, pre-flush sentence/clause audio emission, exact
  `GenerationChunk::final` lookahead for both EOS and `max_frames` termination,
  `Engine::create_session(options)` overload, `ModelInfo` inspection, and
  `first_audio_latency_seconds` tracking.
- Fixed bugs in `end_voice_prompt_on_pause` (partial tail-frame RMS, all-silence
  handling), `engine_voice_io.cpp` (prevented divide-by-zero on unsupported
  dtypes, added `F16` support, accepted upstream slash-separated voice keys),
  `engine_audio_ops.cpp` (unified packed F32 `ConvTranspose1d` layout),
  `engine_math_ops.cpp` (hoisted RoPE trig tables), and
  `thread_policy_guard` (OpenMP restore bug and backend argument parsing).
- Extended `pocket-tts-generate` with `--language`, `--stream`, `--model-info`,
  `--clone-voice` (CLI-only WAV reader in `tools/pocket_tts_wav.hpp`), and
  `--save-voice`.
- Added focused core parity, converter, and WAV-writer test coverage. The
  Windows CPU Release build, install, and
  CTest passed 6/6 on 2026-12-16. The local Python reference suite reports
  15 passed, 5 failed, and 2 skipped; the remaining failures are real-checkpoint
  PCM parity and long-text output length. See the README for the current matched
  CPU comparison and exact discrepancies.
- Added an experimental native CUDA backend for the four Mimi transformer
  projections. CUDA inference requires `NVIDIA_TF32_OVERRIDE=0` before process
  startup; long-output CUDA parity and audio quality remain open as noted
  above.
- Added a native Safetensors-to-GGUF converter with tensor metadata and data
  range validation.
- Added a PowerShell launcher for the native converter.
- Added reproducible Windows binary and source release packaging with
  SHA-256 file manifests.
- Added native CPU build, test, install, and package-consumer CI for Windows,
  Linux, and macOS; gated model parity remains a separate authorized workflow.
- Made model and voice loading transactional so failed loads leave the Engine
  reusable and do not retain partially initialized resources.
- Closed converter input streams explicitly on every success and error path.
- Rejected Q8_0 and Q6_K Mimi projection quantization after the full reference
  suite failed at unchanged tolerances; quantized models remain unsupported.
- Defined the component boundary: HTTP, playback, and media decoding remain
  application concerns; voice cloning from PCM and streaming sessions are
  required engine capabilities and remain release blockers.
- Split runtime implementation responsibilities into tensor/GGML, audio,
  math/RoPE, text/tokenization, and voice-I/O modules while keeping the public
  API unchanged.
- Avoided nested GGML/OpenMP oversubscription by assigning the requested CPU
  worker count to GGML and keeping project-owned loops serial.
- Specialized matrix-vector weight decoding by tensor type outside the inner
  product loop while retaining double-precision accumulation and output
  behavior.
- Added a reproducible OpenMP-free Release build profile to the PowerShell
  build entry point.
- Kept explicit thread limits usable in OpenMP-free builds: they control GGML
  CPU threads while project-owned loops run serially.
- Added a portable CPU Release profile that disables host-specific GGML SIMD
  flags for builds intended to run across x86-64 CPU generations.
- Reworked the streaming Conv1d output traversal to use frame/channel loops
  and contiguous weight/input vectors without changing accumulation order.
- Added per-layer Flow timing and optional prompt/sampler activation capture,
  with hash-pinned differential checks against the local PyTorch reference.
- The whole-stage Mimi decoder graph reports aggregate timing; per-layer and
  per-operation Mimi timing fields are currently unavailable. Native benchmark
  reports should use the aggregate decoder timing for this graph.
- Fixed propagation of the Mimi activation-capture call count into native JSON
  results, and updated the Windows integration checks for whole-stage timing.
- Routed the Mimi decoder-transformer self-attention input/output and FFN
  linear1/linear2 projections through the GGML CPU backend, with load-time F16
  weight staging and F32 accumulation. Numerical parity still requires
  validation across the complete real-checkpoint audio path.
- Added optional hash-pinned differential capture of the first two consecutive
  Mimi decoder-transformer calls against the PyTorch reference.
- Added C++ API input/state validation and focused API tests to the Windows
  build and test entry point.
- Added native batch C++ inference returning mono float32 PCM and a CLI that
  writes 24 kHz mono WAV output.
- Added an installable CMake package and a clean external-consumer test.
- Added end-to-end testing that converts the original local Safetensors
  checkpoint with the native converter before native inference and reference
  parity checks.
- Earlier pre-overhaul Linux/WSL runs passed CTest 5/5 and a local Python suite;
  those results do not replace the current Windows real-checkpoint validation.
- Native inference remains experimental; performance, platform coverage,
  model/voice compatibility, streaming, and redistribution terms are not yet
  release-ready.
