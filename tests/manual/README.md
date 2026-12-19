# Pocket TTS manual engine workbench

The optional Qt 6 workbench drives the same `pocket-tts-generate` executable
that is built and packaged by the project. It provides file pickers for a GGUF
model, tokenizer, preset voice or voice-cloning WAV, and output path; exposes
generation and diagnostic options; shows model metadata and JSON timings; and
can play the generated WAV.

The workbench is not built by default, registered with CTest, installed, or
included in binary release packages. Enable it only for manual evaluation:

```powershell
$buildDir = 'path-to-build-directory'
$qtPrefix = 'path-to-Qt-installation'
cmake -S . -B $buildDir `
  -DPOCKET_TTS_BUILD_MANUAL_WORKBENCH=ON `
  "-DCMAKE_PREFIX_PATH=$qtPrefix"
cmake --build $buildDir --config Release --target pocket-tts-manual-workbench
```

For a multi-configuration Windows build, run it with Qt's `bin` directory on
`PATH`:

```powershell
$env:PATH = "$qtPrefix\bin;$env:PATH"
& "$buildDir\bin\Release\pocket-tts-manual-workbench.exe"
```

The Qt Widgets and Multimedia modules are required only for this target. The
workbench defaults to the sibling `pocket-tts-generate` executable; use the
executable picker if it is elsewhere. Models, tokenizers, voices, and audio
files are selected by the user. Recent choices are stored in the user's
application settings, not in the repository. GPU choices appear only for
backends enabled in the current CMake build; a compatible driver and device
are still required at runtime.

For automated real-checkpoint tests, configure all three optional CMake cache
file paths: `POCKET_TTS_TEST_SAFETENSORS`, `POCKET_TTS_TEST_TOKENIZER`, and
`POCKET_TTS_TEST_VOICE`. Leave all three empty to omit the model-dependent
inference test from a clean build.
