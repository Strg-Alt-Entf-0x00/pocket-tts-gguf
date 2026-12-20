# Pocket TTS GGUF

[![Version](https://img.shields.io/badge/version-0.1.0-blue.svg)](https://github.com/Strg-Alt-Entf-0x00/pocket-tts-gguf)
[![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-blue.svg)](LICENSE)
[![CI](https://github.com/Strg-Alt-Entf-0x00/pocket-tts-gguf/actions/workflows/ci.yml/badge.svg)](https://github.com/Strg-Alt-Entf-0x00/pocket-tts-gguf/actions/workflows/ci.yml)
[![C++ standard](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://isocpp.org/)

A native C++20 inference library and CLI component for Pocket TTS built on
GGML 1.3.0, yyjson, and SentencePiece. The engine loads Pocket TTS models
converted from original upstream Safetensors checkpoints into GGUF, executes
**entire inference stages** (Flow LM Transformer with persistent backend KV
cache, unrolled Flow Net sampler, Mimi Decoder Transformer with exact ping-pong
sliding-window KV cache, and the full 11-layer streaming SEANet Decoder) inside
whole-stage GGML compute graphs on CPU or optional CUDA, Metal, and Vulkan
backends, and returns mono 24 kHz float32 PCM.

The Safetensors-to-GGUF converter (`pocket-tts-converter` / `pocket-tts-convert`)
operates exclusively on original upstream Safetensors checkpoints, infers model
architecture metadata automatically (including GQA, low-rank `LUTConditioner`,
and all upstream 100M / 24L / 18M / 7M / 2M layouts), and supports both
precision-preserving conversion and Pocket-TTS-aware selective quantization
(`f16`, `q8_0`, `q6_k`, `q4_k`).

## Project status

**Experimental; not release-ready.** At commit `88bf742` (2026-12-18), the
Windows CPU Release static and shared-library builds both built, passed CTest
**8/8**, and installed successfully, and the CUDA Release build passed **9/9**.
In subsequent 2026-12-18 120-frame Windows measurements on the same Ryzen 7
9800X3D + RTX 3060 host, native CPU BF16 ran at `0.653 s` (`14.70x RTF`,
`0.488 s` / `19.67x RTF` with `--pipeline`, SHA-256 identical) versus
`1.610 s` for Python, while the earlier long natural-EOS run differed by up to
`374` int16 PCM steps. With the `avoid_cuda_mmf` numerical fix, native CUDA
120-frame drift dropped from `~8,035` to `160` int16 steps (`RMSE 6.39`) at
`1.88x–2.31x` over PyTorch CUDA. Quantized (`q8_0`) runs were faster and
smaller (`254.8 MiB` working set) and showed no obvious audible degradation in
a small informal listening check, but still show large sample-by-sample PCM
divergence at `temperature=0`. These results do not establish formal perceptual
quality, general superiority, or release readiness.

The CPU profiles do not verify GPU execution. The CUDA profile was separately
built and tested on the local RTX 3060; Metal and Vulkan were not tested in
this verification pass and require their corresponding GGML build options and
hardware.

The component currently supports:

- Loading Pocket TTS GGUF models converted from original Safetensors checkpoints
  with zero-duplicate backend weight staging (raw GGUF host buffers are freed
  immediately after staging into the GGML backend buffer)
- Dynamic model-architecture discovery across all upstream variants:
  - 6-layer, 24-layer, 18M, 7M, and 2M Flow LM backbones (`d_model`, `attn_dim`,
    `num_heads`, `num_kv_heads` GQA, `ffn_dim`, optional `z_proj`, and low-rank
    `LUTConditioner`)
  - Flow samplers: `lsd`, `flow_matching`, `drifting` (`english_18m_2026-10`),
    and `pointwise` (`english_7m_2026-10`, `english_2m_2026-10`)
  - Legacy (`b6369a24`, `downsample_out_dim=512`), v2 multilingual
    (`insert_bos_before_voice`, `downsample_out_dim=32`), and small-context
    (`mimi_decoder_context=50`) Mimi layouts
  - Models with and without voice-cloning weights
- Unified tokenizer supporting both SentencePiece (`tokenizer.model`) and
  HuggingFace `tokenizer.json` (Unigram and BPE)
- Canonical upstream multilingual text normalization (`english`, `german`,
  `german_24l`, `french`, `spanish`, `italian`, `portuguese`, `dutch`,
  `english_18m_2026-10`, `english_7m_2026-10`, `english_2m_2026-10`),
  decimal/punctuation-aware chunking, safe word-boundary splitting for
  arbitrarily long unpunctuated inputs, and optional cross-chunk prosody
  continuation (`teacher_force_previous_chunk`). German `german` and
  `german_24l` checkpoints have a limited local CPU end-to-end verification;
  other non-English checkpoints remain unverified. German natural-EOS output
  still diverges substantially from the Python reference at the recommended
  sampling temperature.
- Whole-stage GGML v1.3.0 compute graphs (`GgmlGraphExecutor` with persistent
  `ggml_gallocr_t`, pre-allocated metadata arena, persistent
  `ggml_threadpool_t`, reusable generation runtime with O(1) voice-prefix KV
  caching, streaming `no_alloc` GGUF loader, and hardware-accelerated lossless
  CPU `F16` staging for `BF16` weights) on CPU and optional GGML CUDA, Metal, or
  Vulkan backends:
  - Flow LM prefill & 1-step decode with native GQA broadcast, fused exact RoPE,
    fused exact F32 tanh-GELU (`ggml_exact_gelu_tanh`), and persistent backend
    KV cache
  - Flow Net with cached timestep embeddings and up to 16 sampler steps unrolled
    in a single graph
  - Mimi Decoder Transformer (exact ping-pong sliding-window KV cache fixing
    context-window rollover drift) fused with all 11 streaming SEANet
    `Conv1d` / `ConvTranspose1d` layers in a single graph dispatch, plus opt-in
    batched Mimi decode (`GenerationOptions::decoder_batch_frames = 1..8`)
- Native Safetensors-to-GGUF conversion with precision preservation and
  Pocket-TTS-aware selective quantization (`none`, `f16`, `q8_0`, `q6_k`,
  `q4_k` applied only to Flow LM transformer attention and FFN weights,
  preserving `flow_net`, embeddings, norms, and all Mimi weights in high
  precision)
- Loading compatible Safetensors voice states and cloning voices from
  caller-owned mono float32 PCM (upstream-exact 24 kHz default via
  `VoiceCloneOptions::exact_upstream()`, plus opt-in prompt diagnostics via
  `analyze_voice_prompt()` and opt-in anti-aliased resampling / HPF / best
  speech window selection / smooth noise gate / RMS normalization via
  `VoiceCloneOptions::enhanced()`)
- Exporting and reloading cloned voice states with model compatibility checks
- True incremental text-to-PCM streaming via `GenerationSession` (isolated
  per-session backend KV caches and Mimi states, interleavable `append_text()`
  + `next_chunk()` before `flush()`, `teacher_force_previous_chunk` support,
  exact `GenerationChunk::final` semantics via lookahead, cancellation, reset,
  and `first_audio_latency_seconds` reporting)
- C++20 library API (`pocket-tts::core`, `pocket-tts::converter`) and CLI tools
  (`pocket-tts-convert`, `pocket-tts-generate`)
- C ABI for C and FFI consumers, including file/memory model and voice loading,
  generation, voice cloning, and incremental streaming sessions
- Component boundary strictly preserved: core emits/accepts mono float32 PCM
  only; WAV I/O stays in the CLI adapter, with no HTTP server or audio playback
  in core

## Verification status

- **Linux CPU Release — Real Checkpoint (`b6369a24`, GGML 1.3.0 `1b7fc2e`,
  GCC 12.2, 4-core AMD Zen 3 AVX2/FMA/F16C, 2026-12-17):** Full Release build
  with zero warnings and CTest **6/6 passed** (including real-checkpoint
  inference and pause-boundary voice-windowing regression coverage).
  Layer-by-layer activation parity (`1.04e-7..4.77e-6`), all 15 v3 voice states,
  and matched benchmark tests pass. Native C++ is bit-exact across `1..8`
  threads and passes both Mimi context-rollover (`2 <= 5`) and long-text chunk
  (`10 <= 12`) parity gates against single-threaded PyTorch 2.6.0-CPU (on this
  Linux host, PyTorch `4T` diverges from its own `1T` output by `16` int16
  steps). Voice-cloning prompts also reached natural EOS in the local
  diagnostics; no subjective quality claim is made. See the hardware-labeled
  Linux real-checkpoint comparison table below.
- **Windows CPU Release (GGML 1.3.0, commit `a25dd24`, 2026-12-17):**
  Historical benchmark build and install succeeded, CTest passed **6/6**, and
  the Python suite passed `24` / skipped `2`. Its matched CPU timings and PCM
  differences are detailed below; they are not measurements of the current
  commit.
- **Windows CPU Release (commit `88bf742`, 2026-12-18):** Static and shared
  builds both built and installed successfully with zero project warnings.
  CTest passed **8/8** for each, including native inference, C API, hardening,
  and installed-package tests.
- **Windows x64 CPU Release (Visual Studio 18 2026, CMake 4.3.2,
  2026-12-19):** After moving the automated tests into their dedicated CMake
  directories, `build.ps1 -Profile CPU` completed configure, build, CTest,
  and installation; CTest passed **8/8**, including local native inference
  and installed-package consumption.
- **Windows CUDA Release (commit `88bf742`, RTX 3060, CUDA 13.3,
  2026-12-18):** Fresh build and install succeeded with zero project warnings;
  CTest passed **9/9**, including the CUDA native-inference test. This
  functional test does not replace the longer audio-quality comparison below.
- **Windows ARM64 CPU and CPU-SHARED Release (Snapdragon 7c Gen 2,
  Windows 11 build 26100, MSVC 19.44, GGML 1.3.0, 2026-12-19):** Native ARM64
  Release builds and installs succeeded; each passed CTest **7/7**, including
  installed-package consumption. Both ZIPs passed PE-machine validation, and
  the installed CLI tools ran natively. The benchmark Python unit tests passed
  **15/15**. A real English checkpoint also generated two 24 kHz voice samples
  each for Alba, Anna, George, and Marius on the same ARM64 device. In a
  separate three-run, 120-frame test, median generation was **23.373 s**
  (9.60 s audio, **0.411x RTF**) without pipeline and **24.559 s**
  (**0.391x RTF**) with pipeline; outputs were bit-identical and pipeline was
  5.1% slower in this configuration. This confirms native inference, not
  real-time performance, Python-reference parity, or subjective audio quality.
- **Linux Shared-Library & Sanitizer Verification (GCC 12.2, GGML 1.3.0,
  2026-12-18):** Shared-library Release (`-DPOCKET_TTS_BUILD_SHARED=ON`) passed
  CTest **7/7** including relocatable external installed-package verification;
  AddressSanitizer + LeakSanitizer + UBSan (`RelWithDebInfo`,
  `detect_leaks=1:halt_on_error=1`) passed **6/6** (converter, API, WAV, core
  parity, C11 ABI, and malformed-input / multi-session concurrency / pipelining
  hardening) with zero leaks and zero undefined behavior.
- **Linux portable CPU Release (WSL2/Ubuntu x86_64, GCC 15.2, CMake 4.2.3,
  2026-12-19):** After reorganizing tests into `tests/unit/` and
  `tests/package-consumer/`, the complete build and CTest suite passed **8/8**,
  including local real-checkpoint CPU inference and installed-package
  consumption. A separate clean public-source tree with no local model or
  developer data configured and built successfully and passed CTest **7/7**;
  the optional model-inference test was not registered in that clean build.
- **Windows CUDA Release (RTX 3060, commit `a25dd24`, 2026-12-17):** Full
  build and install succeeded, CTest passed **7/7**, including GPU inference.
  The longer matched CUDA comparison showed substantial PCM divergence, so
  CUDA audio quality remains unverified despite the measured speedup.
- **German CPU pilot:** Both official German checkpoint variants converted and
  generated audio against the official Python reference on Windows. The
  limited results and natural-EOS/audio divergence are detailed below; this is
  one preset voice and a small prompt set, not a quality or release claim.
- **Language/model matrix:** German `german` and `german_24l` have limited
  end-to-end CPU verification with the `juergen` preset. Other non-English
  checkpoints and preset voices remain unverified.

## Architecture

```text
Text (batch or incremental append_text())
  -> Language-aware normalization & SentencePiece / tokenizer.json tokenization
  -> Punctuation/decimal/word-boundary chunking (arbitrarily long text)
  -> Graph 1: Flow LM Transformer (GGML v1.3.0: GQA, fused RoPE, fused exact tanh-GELU, backend KV cache)
  -> Graph 2: Flow Net Sampler (cached time embeddings, up to 16 steps unrolled in 1 graph)
  -> Latent audio frames (12.5 Hz)
  -> Graph 3: Mimi Decoder Transformer (ping-pong sliding-window KV) + all 11 streaming SEANet layers in 1 graph
  -> Mono 24 kHz float32 PCM returned by pocket-tts-core
  -> (CLI only) Mono 16-bit PCM WAV
```

The public API lives in [`include/pocket_tts/engine.hpp`](include/pocket_tts/engine.hpp)
and [`include/pocket_tts/converter.hpp`](include/pocket_tts/converter.hpp).
The C ABI is declared in
[`include/pocket_tts/pocket_tts_c.h`](include/pocket_tts/pocket_tts_c.h);
its opaque engine, voice, and session handles expose loading from files or
memory, generation, voice cloning, and streaming. Audio buffers returned by
the C API must be released with `pocket_tts_audio_free()`.
Internal responsibilities are split into `engine_tensor_ops.cpp` (`GgmlGraphExecutor`
and exact F32 / fused CPU GGML graph primitives), `engine_audio_ops.cpp`
(voice prompt diagnostics, anti-aliased resampling, conditioning, streaming convs),
`engine_math_ops.cpp`, `engine_text.cpp` (SentencePiece + `tokenizer.json` +
multilingual normalization/chunking), `engine_voice_io.cpp`, and `engine.cpp`.

## Numerical precision & selective quantization

- Default conversion (`--quantize none`) preserves the exact Safetensors tensor
  precision (`BF16`/`F32`). On CPUs with hardware FP16->FP32 conversion
  (`AVX-512`, `AVX+F16C`, or ARM `FP16`), `BF16` 2D projection and SEANet conv
  weights are staged as `GGML_TYPE_F16` (bit-exact for `|v| >= 6.1035e-5` or
  `0`, `<= 2.98e-8` subnormal rounding below, verified within `[-65504, 65504]`)
  with `F32` accumulation (`GGML_PREC_F32`).
- Selective quantization (`--quantize f16|q8_0|q6_k|q4_k`) follows upstream
  Pocket TTS guidance by quantizing **only** the Flow LM transformer attention
  (`in_proj`, `out_proj`) and FFN (`linear1`, `linear2`) projection matrices,
  while keeping `flow_net`, embeddings, layer norms, and all Mimi encoder/decoder
  tensors in their original precision.
- **Real-checkpoint guidance (`b6369a24`, Linux CPU evaluation):**
  - `none` / `f16`: Reference quality (`f16` is bit-identical to `none` with
    ~33% faster load).
  - **`q8_0` (best tested quantized profile on that Linux setup):** `-30%` file
    size (`157.3 MiB`),
    `-20%` peak RSS (`262.8 MiB`), exact EOS fidelity (`139/139` and `34/34`
    frames), low spectral error (`LSD = 1.52 dB`, `SpecCorr = 0.9916` on
    standard prompt), and up to `5.27x RTF` (`decoder_batch_frames=4`, 4 Zen 3
    cores). These results apply only to that measured Linux configuration and
    are not a general recommendation; confirm quality on the target system.
  - `q6_k`: Optional (`-38%` size, `+4`-frame EOS drift on multi-sentence,
    `LSD = 5.93–10.82 dB`); verify subjectively before use.
  - `q4_k`: Experimental / not recommended for production quality (`+26%`
    duration/EOS drift, `LSD = 13.23–14.47 dB`).
- On the current Windows checkpoint, quantized model files were `157.3 MiB`
  (`q8_0`), `139.9 MiB` (`q6_k`), and `121.3 MiB` (`q4_k`). For the long
  natural-EOS prompt they generated `188`, `189`, and `180` frames,
  respectively, versus `191` for the Python reference. An informal, non-blind
  listening check of six natural-EOS comparisons (18 samples) at temperature
  `0.3` across three voices found no obvious audible q8_0 degradation versus
  BF16; C++ sounded slightly cleaner at the onset in two cases. This limited
  single-listener check is not a general quality validation; keep these
  profiles experimental.
- A separate five-run, fixed-120-frame Windows CPU comparison on the Ryzen 7
  9800X3D (`GGML_CPU_REPACK=ON`, seed `0`, temperature `0`) found substantially
  larger q8 PCM differences than BF16:

  | Threads | BF16 generation | q8_0 generation | BF16 max PCM delta / RMSE | q8_0 max PCM delta / RMSE |
  | ---: | ---: | ---: | ---: | ---: |
  | 1 | 1.842 s | 1.788 s | 19 / 0.932 | 18,780 / 2,527.553 |
  | 2 | 1.092 s | 0.985 s | 28 / 1.474 | 18,781 / 2,527.557 |
  | 4 | 0.714 s | 0.569 s | 29 / 1.521 | 18,781 / 2,527.554 |
  | 8 | 0.653 s | 0.500 s | 54 / 3.006 | 18,782 / 2,527.572 |

  Both engines generated 120 frames in every run. PCM metrics compare each
  native output with the official Python output. Because sample-by-sample
  time-domain int16 delta is highly sensitive to tiny autoregressive
  micro-timing and phase shifts introduced by 8-bit weight quantization (even
  when speech remains clean), raw PCM delta at `temperature=0` is not a
  perceptual quality metric for `q8_0`. In the separate informal listening
  check, `q8_0` did not sound obviously worse than BF16, but six non-blind
  single-listener samples are not sufficient for formal quality certification;
  keep `q8_0` experimental until broader blind/spectral validation is completed.

Public C++ interface:

- `pocket_tts::Engine`
- `pocket_tts::ModelInfo`
- `pocket_tts::VoiceState`
- `pocket_tts::VoicePromptAnalysis`, `pocket_tts::VoiceCloneOptions`, `pocket_tts::analyze_voice_prompt`
- `pocket_tts::GenerationOptions`
- `pocket_tts::GenerationSession`
- `pocket_tts::GenerationChunk`
- `pocket_tts::GenerationResult`
- `pocket_tts::QuantizationType`, `pocket_tts::ConversionOptions`, `pocket_tts::convert_safetensors_to_gguf`

The engine loads the model and tokenizer separately from the voice state. This
allows a loaded model to be reused with different compatible voice states.
`Engine::generate` returns unencoded mono float32 PCM samples and the sample
rate/channel metadata. Applications own playback, audio-device integration,
resampling, and any format conversion; the native CLI writes WAV as a
convenience and is not required by library users. The returned samples are not
clipped to a specific amplitude range; the WAV CLI clamps them to `[-1, 1]`
when converting to signed 16-bit PCM.

## Requirements

- CMake 3.21 or newer
- A C++20 compiler
- Git and network access to fetch pinned dependencies during the first configure
- ggml 1.3.0, yyjson 0.13.0, and SentencePiece 0.2.3, fetched through CMake

## Build and test

On Windows, run the standard build entry point:

```powershell
pwsh -File build.ps1 -Profile CPU
```

The build produces:

- `pocket-tts-core`: native C++ engine library
- `pocket-tts-converter`: Safetensors-to-GGUF converter library
- `pocket-tts-convert`: converter command-line application
- `pocket-tts-generate`: native text-to-WAV generator
- The available converter and engine tests

The script configures a Release build, compiles all targets, runs CTest, and
writes a timestamped build log. After tests pass, it installs the package to
the configured CMake install prefix.
When the original checkpoint, tokenizer, and a voice state are available
locally, the build can also convert that checkpoint with the native converter
and use the generated GGUF for native inference tests. Pass all three explicit
file paths with `-TestSafetensorsPath`, `-TestTokenizerPath`, and
`-TestVoicePath` to `build.ps1` to enable this optional real-model test; leave
them empty to skip it. Python is not required for the native build or runtime;
the development-only Python reference workflow is not included in the public
source archive.

The optional Qt manual engine workbench is documented in
[`tests/manual/README.md`](tests/manual/README.md). It can select model assets
and generation settings, inspect model metadata, generate and play WAV output,
and display engine timings. It is not part of the default build, CTest,
installation, or binary release packages.

The install includes a CMake package named `pocket-tts-gguf`, its public
headers, libraries, command-line tools, and the dependencies built by the
default configuration. It includes the SentencePiece v0.2.3 shared runtime;
consumers do not need a separate SentencePiece installation. A consumer can
link the engine and converter targets:

```cmake
find_package(pocket-tts-gguf CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE pocket-tts::core pocket-tts::converter)
```

The package requires CMake package configurations for GGML and yyjson to be
discoverable alongside the installation or through `CMAKE_PREFIX_PATH`. If
configured with `POCKET_TTS_FETCH_DEPENDENCIES=OFF`, SentencePiece must also be
available as a CMake package.

The default build creates a static core library. To build the core as a shared
library for C/FFI consumers, run `pwsh -File build.ps1 -Profile CPU-SHARED`
(or pass `-DPOCKET_TTS_BUILD_SHARED=ON` to CMake on Linux/macOS). The C ABI
declarations are in `include/pocket_tts/pocket_tts_c.h`. On Windows, target
architecture and optional compiler toolset can be selected with
`-Architecture Native|x64|ARM64` and `-Toolset <name>`. On Windows ARM64, the
MSVC build uses `-Profile CPU -Architecture ARM64` because GGML v1.3.0
requires `GGML_NATIVE=ON`. An optional `-Toolset ClangCL` build enables ARM64
FP16 NEON intrinsics and supports `-Profile PORTABLE`; it requires the Visual
Studio ClangCL build tools (a standalone LLVM `clang-cl.exe` is not sufficient).
Optional experimental GPU backends can be enabled with
`-DPOCKET_TTS_GGML_METAL=ON` (macOS) or `-DPOCKET_TTS_GGML_VULKAN=ON`
(`build.ps1 -Profile VULKAN`). The Windows ARM64 MSVC CPU Release path has been
hardware-verified on a Snapdragon 7c Gen 2 device; the optional ClangCL
`PORTABLE` variant has not. Metal and Vulkan have not yet been
hardware-verified.

For a Debug build:

```powershell
pwsh -File build.ps1 -Profile DEBUG
```

For a Release build with OpenMP discovery disabled:

```powershell
pwsh -File build.ps1 -Profile NO-OPENMP
```

For a Release build using the portable CPU baseline instead of host-specific
GGML SIMD flags:

```powershell
pwsh -File build.ps1 -Profile PORTABLE
```

The portable profile disables optional x86 SIMD instruction sets in GGML,
which can reduce performance. It does not replace testing on the target CPU.

An experimental native CUDA build is available with
`pwsh -File build.ps1 -Profile CUDA`. It enables CUDA for GGML transformer
matrix projections in the Flow LM and Mimi stages; other work remains
CPU-owned. CUDA inference requires a CUDA-enabled GGML build and device. Set
`NVIDIA_TF32_OVERRIDE=0` before starting a process that uses the CUDA backend;
the engine fails with an actionable error if this precision setting is absent.
The CUDA integration tests set it automatically.
For direct CLI use, set the variable before starting the process:

```powershell
$env:NVIDIA_TF32_OVERRIDE = "0"
<build-output>\bin\pocket-tts-generate.exe --backend cuda ...
```

The Windows CUDA build passed its 9-test suite at commit `88bf742` (and 7/7 at
commit `a25dd24`), including a short differential inference test. With the
`avoid_cuda_mmf` GEMM padding fix, the 120-frame matched run below reduced the
maximum PCM difference against PyTorch CUDA from `~8,035` to `160` int16 steps
(`RMSE 6.39`). Because perceptual listening validation and multi-GPU /
multi-OS coverage are still pending, CUDA remains experimental.

## Models and voice states

Obtain the original checkpoint, tokenizer, and a compatible voice state from
their official upstream sources. Review and accept each artifact's current
terms directly with its host before downloading; the project does not bundle
or redistribute these files.

The native engine also requires a compatible voice state in Safetensors format.
The [checkpoint repository](https://huggingface.co/kyutai/pocket-tts) requires
accepting its current Hugging Face terms before access. Those terms include
restrictions on unlawful or harmful use, deception, and voice impersonation or
cloning without lawful consent. Read and accept the current terms directly with
the host before obtaining model artifacts. The project does not bundle or
provide a public model downloader. The
[tokenizer repository](https://huggingface.co/kyutai/pocket-tts-without-voice-cloning)
and voice artifacts have their own terms. Do not redistribute these artifacts
unless their respective terms explicitly permit it. The project source license
does not grant rights to them.

## Native speech generation

After building, run the native CLI from its build output directory:

```powershell
<build-output>\bin\pocket-tts-generate.exe `
  -m "<path>\model.gguf" `
  --tokenizer "<path>\tokenizer.model" `
  -v "<path>\voice.safetensors" `
  -t "Hello world." `
  -o "output.wav"
```

Available options:

| Option | Default | Description |
| --- | ---: | --- |
| `-m`, `--model` | Required | Path to the GGUF file |
| `--tokenizer` | Required | Path to `tokenizer.model` (SentencePiece) or `tokenizer.json` (HuggingFace) |
| `-v`, `--voice` | Required* | Path to the Safetensors voice state (`*` or use `--clone-voice`) |
| `--clone-voice` | Optional | Path to a mono PCM/float WAV file to clone on the fly (requires 24 kHz unless `--resample-voice` or `--clean-voice-prompt` is set) |
| `--clean-voice-prompt` | Disabled | Apply opt-in `VoiceCloneOptions::enhanced()` conditioning (anti-aliased resampling, 70 Hz HPF, pause-aligned `<= 12 s` high-SNR window, soft noise gate, `-18 dBFS` RMS normalization); use `--temperature >= 0.3` for listening |
| `--resample-voice` | Disabled | Resample non-24 kHz `--clone-voice` WAVs with the anti-aliased windowed-sinc resampler without other conditioning |
| `--max-voice-seconds` | `12.0` (`enhanced`) | Cap conditioned voice-prompt duration (snaps to interior quiet pauses) |
| `--save-voice` | Optional | Save the cloned voice state to a `.safetensors` file |
| `-t`, `--text` | Required | Text to synthesize |
| `-o`, `--output` | Required | Output WAV file |
| `--language` | Model default | Language normalization profile (`english`, `german`, `french`, `spanish`, `italian`, `portuguese`, `dutch`) |
| `--stream` | Disabled | Synthesize via incremental `GenerationSession` |
| `--model-info` | Disabled | Inspect model architecture/metadata and exit |
| `--temperature` | `0.3` | Sampling temperature (`0.0` for deterministic parity tests; `0.3`–`0.7` recommended for real voice-cloning listening) |
| `--eos-threshold` | Model default | EOS detection threshold (`-4.0` standard, `-1.0` for 18M drifting) |
| `--seed` | `0` | Seed for reproducible generation |
| `--threads` | Runtime default | `0` keeps the runtime default; positive values configure GGML CPU threads while keeping outer loops serial |
| `--backend` | `cpu` | Select `cpu`, `cuda`, `metal`, or `vulkan`; CUDA requires a CUDA build and `NVIDIA_TF32_OVERRIDE=0` before process startup (`metal` and `vulkan` are experimental and unverified) |
| `--decoder-batch-frames` | `1` | Batch `1..8` Mimi latent frames per decoder graph dispatch in batch mode (`1` is bit-exact with `--stream`) |
| `--pipeline` | Disabled | Overlap Flow LM latent generation and Mimi decoding on a dedicated CPU worker (`threads >= 2`) in batch mode (`Engine::generate()`, not `--stream`) with bit-exact PCM output |
| `--max-frames` | `2048` | Maximum number of generated audio frames |
| `--max-tokens` | `50` | Maximum token count per text chunk |
| `--sampler-decode-steps` | `1` | Number of sampler decoding steps |
| `--noise-clamp` | Disabled | Optional positive noise clamp |
| `--frames-after-eos` | Automatic | Audio frames generated after EOS detection |
| `--teacher-force-previous-chunk` | Disabled | Teacher-force previous chunk text/latents and warm up Mimi (12 frames) for seamless multi-chunk prosody |
| `--remove-semicolons` | Model default | Replace semicolons with commas |
| `--no-terminal-punctuation` | Disabled | Disable automatic terminal punctuation |
| `--no-capitalize-first-letter` | Disabled | Disable capitalization of the first letter |
| `--pad-short-prompts` | Disabled | Pad short inputs as in the reference model |
| `--json` | Disabled | Print result, `first_audio_latency_seconds`, and stage timing data as JSON |
| `--capture-flow-prompt` | Disabled | Include six Flow prompt-layer activation arrays in JSON; requires `--json` |
| `--capture-flow-sampler` | Disabled | Include six first-frame, first-decode-step Flow block activations in JSON; requires `--json` |
| `--capture-mimi-transformer` | Disabled | Include the first two Mimi decoder-transformer calls in JSON; requires `--json` |

Example with reproducible sampling settings and JSON output:

```powershell
<build-output>\bin\pocket-tts-generate.exe `
  -m "<path>\model.gguf" `
  --tokenizer "<path>\tokenizer.model" `
  -v "<path>\voice.safetensors" `
  -t "This is a native Pocket TTS test." `
  -o "native-output.wav" `
  --seed 0 `
  --threads 4 `
  --temperature 0.3 `
  --eos-threshold -4.0 `
  --sampler-decode-steps 1 `
  --max-frames 2048 `
  --max-tokens 50 `
  --json
```

JSON output includes the sample rate, sample count, generated frames, chunk
count, and model, voice, text, prompt, Flow, Mimi, and total timings. Flow
backbone, Flow sampler, and Mimi transformer timings are also reported per
layer. The GGML-backed Mimi input-projection and FFN linear1 timings, along
with decoder Conv1d/ConvTranspose timings, are reported separately.

## C++ API

```cpp
#include "pocket_tts/engine.hpp"

pocket_tts::Engine engine;
engine.load("model.gguf", "tokenizer.model");
engine.load_voice("voice.safetensors");

pocket_tts::GenerationOptions options;
options.temperature = 0.3F;
options.eos_threshold = -4.0F;
options.seed = 0;
options.max_frames = 2048;
options.max_tokens = 50;
options.sampler_decode_steps = 1;

const pocket_tts::GenerationResult result =
    engine.generate("Hello world.", options);

// result.samples contains unencoded mono float32 PCM;
// result.sample_rate is 24000 and result.channels is 1.
```

Voice cloning accepts mono float32 PCM at exactly 24 kHz. Samples must be
finite and within `[-1, 1]`; the caller retains ownership of the input buffer.

```cpp
std::vector<float> reference_pcm = load_mono_pcm_24000();
const pocket_tts::VoiceState voice =
    engine.clone_voice(reference_pcm, 24000);
engine.load_voice(voice);
engine.save_voice(voice, "cloned-voice.safetensors");

const std::string voice_fingerprint = voice.fingerprint();
```

Cloning is subject to applicable law and the model's terms. Use only reference
audio for which you have explicit lawful consent, and do not use cloned voices
for impersonation, deception, fraud, or other prohibited purposes.

Models, tokenizers, and voice states can also be loaded directly from
caller-owned memory buffers with zero temporary files via
`engine.load_from_memory(gguf_bytes, tokenizer_bytes)` and
`engine.load_voice_from_memory(voice_state_bytes)`.

Streaming sessions produce one mono 24 kHz PCM chunk per generated model frame.
Keep each individual `GenerationSession` on one thread at a time; multiple
`GenerationSession` instances created from the same loaded `Engine` may run
concurrently on separate threads (each session owns isolated runtime state and
CPU workers). Do not call `Engine::load()` concurrently with active sessions.

```cpp
auto session = engine.create_session(voice, options);
session.append_text("Incremental ");
session.append_text("text input.");
session.flush();

while (const auto chunk = session.next_chunk()) {
    consume_pcm(chunk->samples, chunk->sample_rate, chunk->channels);
}

session.cancel();
session.reset();
```

See [`include/pocket_tts/engine.hpp`](include/pocket_tts/engine.hpp) for the
other `GenerationOptions` fields.

### C ABI (FFI)

For C, Rust, C#, Python `ctypes`, or Swift consumers, include
[`include/pocket_tts/pocket_tts_c.h`](include/pocket_tts/pocket_tts_c.h) and
link against `pocket-tts-core` (static or shared via `POCKET_TTS_BUILD_SHARED=ON`):

```c
#include "pocket_tts/pocket_tts_c.h"

pocket_tts_engine* engine = pocket_tts_engine_create();
pocket_tts_engine_load(engine, "model.gguf", "tokenizer.model", POCKET_TTS_BACKEND_CPU);
pocket_tts_engine_load_voice(engine, "voice.safetensors");

pocket_tts_generation_options opts = pocket_tts_generation_options_default();
pocket_tts_audio audio = {0};
if (pocket_tts_engine_generate(engine, "Hello world.", &opts, &audio) == POCKET_TTS_OK) {
    /* consume audio.samples[0..audio.sample_count) at audio.sample_rate Hz */
    pocket_tts_audio_free(&audio);
}
pocket_tts_engine_destroy(engine);
```

## GGUF conversion

The converter operates exclusively on original upstream Safetensors checkpoints:

```powershell
pwsh -File tools\pocket_tts_convert.ps1 `
  -InputPath "<path>\model.safetensors" `
  -OutputPath "<path>\model.gguf" `
  -Quantize q8_0 `
  -Language german
```

To run the converter executable directly:

```powershell
<build-output>\bin\pocket-tts-convert.exe `
  --quantize q8_0 --language german --overwrite `
  "<path>\model.safetensors" `
  "<path>\model.gguf"
```

The converter:

- Preserves exact tensor precision by default (`--quantize none`)
- Supports Pocket-TTS-aware selective quantization (`--quantize f16|q8_0|q6_k|q4_k`) on Flow LM transformer attention and FFN weights while keeping `flow_net`, embeddings, norms, and Mimi high-precision
- Automatically infers architectural GGUF metadata (`flow_lm.num_layers`, `d_model`, `num_heads`, `flow_type`, `insert_bos_before_voice`, `has_voice_cloning`, Mimi decoder/encoder dimensions, `downsample_out_dim`) and embeds canonical language defaults when `--language` is given
- Validates tensor names, shapes, and non-overlapping data ranges
- Refuses to overwrite existing output files unless `--overwrite` is passed
- Reports read/validation, GGUF preparation, and write/finalization timings

Successfully creating a GGUF file does not by itself prove perceptual parity on
real checkpoints; run differential reference verification on target models.

## Release packaging

Build and install a profile, then create a public archive with a checksummed
manifest:

```powershell
.\build.ps1 -Profile CPU
.\package-release.ps1 -Profile CPU
.\package-source.ps1
```

The binary archive contains only installed runtime, headers, CMake package
files, and license notices. The source archive contains public project files.
Neither archive includes model, tokenizer, voice, benchmark, source-reference,
build, or developer artifacts. Model artifacts remain outside the package
because their separate distribution terms have not been resolved.

## Public benchmarks

The benchmark scripts are developer tools, are not part of CMake, and are not
included in release packages. They require a local Release build of
`pocket-tts-generate` plus model, voice, and tokenizer files; they do not
download model assets automatically. Fetch the official Python reference
source explicitly before a matched comparison:

```powershell
.\benchmarks\fetch_reference_sources.ps1
```

The fetcher checks out the pinned official revision from
`benchmarks/reference-sources.json` into an ignored local cache. The matched
runner verifies both the exact commit and a clean source tree before running.
Supply local asset paths explicitly:

```powershell
python benchmarks/benchmark_pocket_tts_native.py `
  --executable "<path-to-pocket-tts-generate>" `
  --model "<path-to-model.gguf>" `
  --voice "<path-to-voice.safetensors>" `
  --tokenizer "<path-to-tokenizer.model>"

python benchmarks/benchmark_pocket_tts_matched.py `
  --native-executable "<path-to-pocket-tts-generate>" `
  --model "<path-to-model.gguf>" `
  --reference-model "<path-to-reference-model.safetensors>" `
  --voice "<path-to-voice.safetensors>" `
  --tokenizer "<path-to-tokenizer.model>" `
  --reference-tokenizer "<path-to-reference-tokenizer.json>"
```

The matched comparison requires the official Python reference dependencies.
Reports include raw run records, phase medians, latency distributions,
artifact hashes, machine metadata, and the pinned reference revision. Output
folders are unique per run and existing reports or audio files are never
overwritten. JSON reports, traces, and generated WAV files are local outputs;
direct explicit output paths to an ignored or external directory.

## Python reference comparison

The public performance comparison is against the official Pocket TTS Python
implementation, using the same model, voice, tokenizer, prompt, generation
settings, output duration, hardware, and thread count. Measurements below are
specific to the recorded system and do not establish perceptual quality or
general performance on other hardware.

### Windows CPU measurements (historical diagnostic, five runs each)

- **Benchmark commit:** `a25dd24` (`GGML 1.3.0`, upstream GGML commit
  `1b7fc2e968acd728a254926a97e673ce375e0942`)
- **Run:** 2026-12-17; Windows 11 build 26200
- **System:** AMD Ryzen 7 9800X3D, 8 logical CPUs
- **Software:** Visual Studio 18 2026 / MSVC 19.50; Python 3.13.14,
  PyTorch 2.11.0+cu128 in CPU mode
- **Inputs:** same English `b6369a24` BF16 checkpoint, Alba voice and tokenizer;
  seed 0, temperature 0, one sampler step, 8 threads

Natural-EOS requests:

| Prompt | Audio | Native generation | Python generation | Native RTF | Python RTF | Max PCM delta / RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short prompt | 2.00 s | 0.143 s | 0.350 s | 13.97 | 5.71 | 2 / 0.211 |
| Long multi-sentence prompt | 15.28 s | 1.082 s | 2.847 s | 14.12 | 5.37 | 374 / 8.796 |

Fixed-duration requests used a 58-token prompt and a high EOS threshold to
produce the requested number of frames:

| Frames | Audio | Native generation | Python generation | Native RTF | Python RTF | Max PCM delta / RMSE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 2.40 s | 0.198 s | 0.448 s | 12.15 | 5.36 | 6 / 0.362 |
| 60 | 4.80 s | 0.339 s | 0.847 s | 14.18 | 5.67 | 54 / 3.116 |
| 120 | 9.60 s | 0.703 s | 1.720 s | 13.65 | 5.58 | 54 / 3.006 |

At 120 frames, peak working set was approximately `322 MiB` native versus
`1,300 MiB` Python. Thread scaling for this fixed workload was:

| Threads | Native generation | Python generation | Native/Python speedup |
| ---: | ---: | ---: | ---: |
| 1 | 1.858 s | 1.657 s | 0.89x |
| 2 | 1.127 s | 1.684 s | 1.49x |
| 4 | 0.738 s | 1.589 s | 2.15x |
| 8 | 0.703 s | 1.720 s | 2.45x |

At 8 threads and 120 frames, native Flow generation took `0.381 s` and Mimi
decoding `0.292 s` of `0.703 s`; these are the two principal measured stages.
Four-frame decoder batching did not improve this CPU case. The one-thread
native run was slower than Python, so the speedup is workload- and thread-count
specific.

In the follow-up 2026-12-18 five-run measurements on the same Ryzen 7 9800X3D
host (`GGML_CPU_REPACK=ON`, 8 threads, same 120-frame workload):

- **BF16 (`none`), batch without pipeline:** `0.653 s` (`14.70x RTF`),
  `321.9 MiB` working set, `first_audio = 29.3 ms` vs. PyTorch `1.610 s` (`5.97x RTF`).
- **BF16 (`none`), batch with `--pipeline`:** `0.488 s` (`19.67x RTF`, `+34%`
  throughput / `3.31x` vs. PyTorch `1.614 s`), `322.8 MiB` working set,
  `first_audio = 40.2 ms`, and **SHA-256 bit-identical** across all five runs
  (applies to batch `Engine::generate()`, not `GenerationSession`/`--stream`).
- **`q8_0`, batch without pipeline:** `0.500 s` (`19.21x RTF`, `3.19x` vs.
  PyTorch `1.595 s`), `254.8 MiB` working set, `0.191 s` model load (experimental;
  see quantization notes above).

### Windows CUDA measurements (RTX 3060 12 GB, CUDA 13.3, five runs each)

Both engines used the same local checkpoint, voice, tokenizer, fixed 120-frame
workload, seed `0`, temperature `0`, and 8 CPU threads, with
`NVIDIA_TF32_OVERRIDE=0`. After the CUDA `avoid_cuda_mmf` numerical fix, all
five runs generated 120 frames in both engines:

| Decoder batch | Native CUDA | Python CUDA | Speedup | Max PCM delta / RMSE |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.626 s | 1.176 s | 1.88x | 160 / 6.394 |
| 4 | 0.503 s | 1.164 s | 2.31x | 160 / 6.393 |

The numerical difference is substantially lower than the previous measurement
(max PCM delta 8,035–8,043; RMSE about 468), but is not zero. These are
diagnostic timings, not a quality result or release recommendation; perceptual
evaluation is still needed before CUDA can be described as quality-validated.

### German CPU pilot (three runs per case)

- **System:** Windows 11 build 26200, AMD Ryzen 7 9800X3D, 8 logical CPUs
- **Software:** MSVC 19.50, GGML 1.3.0, Python 3.13.14, PyTorch 2.11.0+cu128
  in CPU mode
- **Voice and settings:** `juergen`, seed `0`, 4 threads. The matched-length
  diagnostic used temperature `0.0` and 92 frames; the 120-frame request ended
  at 120 native frames but only 92 Python frames, so those lengths are not
  directly comparable.

| Model | Matched audio | Native generation | Python generation | Speedup | Max PCM delta / RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| `german` | 7.36 s | 0.527 s | 1.184 s | 2.25x | 4 / 0.100 |
| `german_24l` | 7.36 s | 1.469 s | 3.833 s | 2.61x | 20 / 0.747 |

At temperature `0.3` with natural EOS, output duration differed substantially:

| Model | Native duration | Python duration | Common-prefix max PCM delta / RMSE |
| --- | ---: | ---: | ---: |
| `german` | 16.80 s | 11.84 s | 9,624 / 1,111.623 |
| `german_24l` | 19.52 s | 7.28 s | 16,855 / 1,783.918 |

The fixed-temperature PCM results show close numerical agreement only for the
matched 92-frame diagnostic. Natural-EOS duration and temperature-`0.3` PCM
differences remain significant; matching seeds do not make the native and
PyTorch random streams identical. Only one German preset voice and a small
number of prompts were tested, and no subjective listening assessment has
been made. These measurements do not establish perceptual quality or readiness
for release.

These narrow measurements do not prove overall superiority. PCM differences
increase for some longer outputs and have not received a perceptual assessment.
Fresh-process end-to-end latency also includes process startup and Python
setup, so the generation timings above should not be presented as warm,
persistent-service latency.

### Linux CPU real-checkpoint measurements (GGML 1.3.0 runtime upgrade, 2026-12-17)

- **System:** Linux x86_64, 4-core AMD Zen 3 (AVX2/FMA/F16C), GCC 12.2 Release
- **Reference:** Python 3.11, PyTorch 2.6.0+cpu (same host, separate processes)
- **Inputs:** real English `b6369a24` BF16 checkpoint, `alba.safetensors` voice,
  `tokenizer.model`, `seed=0`, `temperature=0.0`, `eos_threshold=-4.0`, 1
  sampler step

| Workload (`multi_sentence` = 139f / 11.12 s) | PyTorch 2.6.0-CPU | Native BF16 (`b1` / `b4`) | Native `q8_0` (`b1` / `b4`) |
| --- | ---: | ---: | ---: |
| `multi_sentence`, 1 thread | 25.395 s (0.44x RTF) | 6.467 s (1.72x) / — | 5.853 s (1.90x) / — |
| `multi_sentence`, 2 threads | 18.913 s (0.59x RTF) | 3.847 s (2.89x) / — | 3.411 s (3.26x) / — |
| `multi_sentence`, 4 threads | 6.587 s (1.69x RTF) | 2.747 s (4.05x) / 2.544 s (4.37x) | 2.403 s (4.63x) / **2.110 s (5.27x)** |
| Standard prompt (`34f` / 2.72 s), 4 threads | 1.571 s (1.73x RTF) | 0.673 s (4.04x) / — | — |
| Model load / Peak RSS | 1.561 s / 1,774–2,452 MiB | 0.948 s / 328.5–338.6 MiB | **0.538 s / 262.8–271.6 MiB** |
| Streaming 1st-audio latency (`multi` / `"Hello world."`) | — | 125.2 ms / 46.6 ms | 108.6 ms / — |

10-run 4/4-core tail stability (`none`/BF16, `multi_sentence`): `min 2.591 s / median 2.713 s (4.10x RTF) / max 2.785 s` (`max/median = 1.027x`).
These Linux Zen 3 measurements are strictly separate from the Windows MSVC and
RTX 3060 CUDA validation reported above. Neither host's measurements establish
performance or audio quality on other hardware.

## License and upstream resources

The project source code is licensed under the PolyForm Noncommercial License
1.0.0, as stated in [`LICENSE`](LICENSE). This license does not automatically
apply to model, tokenizer, or voice files.

Models and language-specific files may be subject to additional license,
access, and usage terms. Review the current terms from the upstream hosts
before use or redistribution.

This repository is strictly an inference and conversion component. Model
training and fine-tuning are intentionally out of scope and belong in the
upstream Pocket TTS or dedicated training repositories.
