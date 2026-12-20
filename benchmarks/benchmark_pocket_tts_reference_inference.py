#!/usr/bin/env python3
"""Generate validated reference audio from a local Pocket TTS Safetensors bundle."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PINNED_REFERENCE_COMMIT = "796abfa0037a4172e9334566b3cfbf6df8eec240"

import scipy.io.wavfile
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the reference PyTorch implementation with local model artifacts."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / ".models" / "py" / "tts_b6369a24.safetensors",
    )
    parser.add_argument(
        "--voice",
        type=Path,
        default=PROJECT_ROOT / ".models" / "py" / "alba.safetensors",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=PROJECT_ROOT / ".models" / "py" / "tokenizer.json",
    )
    parser.add_argument(
        "--text",
        default="Hello world.",
    )
    parser.add_argument(
        "--text-file",
        type=Path,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--eos-threshold", type=float, default=-4.0)
    parser.add_argument("--sampler-decode-steps", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--language",
        choices=("english", "german", "german_24l"),
        default="english",
    )
    parser.add_argument("--noise-clamp", type=float)
    parser.add_argument("--max-frames", type=int, default=2048)
    parser.add_argument("--frames-after-eos", type=int)
    parser.add_argument("--max-tokens", type=int, default=50)
    parser.add_argument("--flow-prompt-trace", type=Path)
    parser.add_argument("--flow-sampler-trace", type=Path)
    parser.add_argument("--mimi-transformer-trace", type=Path)
    parser.add_argument(
        "--reference-root",
        type=Path,
        default=PROJECT_ROOT
        / ".builds"
        / "benchmark-deps"
        / "references"
        / "pocket-tts",
    )
    return parser.parse_args()


def resolve_device(device_name: str) -> torch.device:
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA device.")
    return device


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as artifact:
        for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(root.rglob("*.py"))
    if not files:
        raise FileNotFoundError(f"No Python source files found under {root}")
    for path in files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()

def verify_reference_checkout(reference_root: Path) -> str:
    try:
        commit = subprocess.run(
            ["git", "-C", str(reference_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            [
                "git",
                "-C",
                str(reference_root),
                "status",
                "--porcelain",
                "--untracked-files=all",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        raise RuntimeError("Could not verify the pinned Pocket TTS reference checkout.") from error
    if commit != PINNED_REFERENCE_COMMIT:
        raise RuntimeError(
            "Pocket TTS reference must be at pinned revision "
            f"{PINNED_REFERENCE_COMMIT}, found {commit}."
        )
    if status:
        raise RuntimeError("Pinned Pocket TTS reference checkout is not clean.")
    return commit

def make_config(
    model: Path,
    tokenizer: Path,
    language: str = "english",
    reference_root: Path | None = None,
) -> dict:
    if language != "english":
        if language not in ("german", "german_24l"):
            raise ValueError(f"Unsupported reference language: {language}")
        import yaml

        config_path = (
            (
                reference_root
                or PROJECT_ROOT
                / ".builds"
                / "benchmark-deps"
                / "references"
                / "pocket-tts"
            )
            / "pocket_tts"
            / "config"
            / f"{language}.yaml"
        )
        with config_path.open(encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
        config["weights_path"] = str(model)
        config["weights_path_without_voice_cloning"] = None
        config["flow_lm"]["lookup_table"]["tokenizer_path"] = str(tokenizer)
        return config

    return {
        "weights_path": str(model),
        "default_temperature": 0.3,
        "default_eos_threshold": -4.0,
        "replace_characters": {"’": "'", "‘": "'"},
        "pad_with_spaces_for_short_inputs": False,
        "remove_semicolons": False,
        "append_terminal_punctuation": True,
        "capitalize_first_letter": True,
        "flow_lm": {
            "insert_bos_before_voice": False,
            "dtype": "float32",
            "flow": {"depth": 6, "dim": 512, "type": "lsd"},
            "transformer": {
                "d_model": 1024,
                "hidden_scale": 4,
                "max_period": 10000,
                "num_heads": 16,
                "num_layers": 6,
            },
            "lookup_table": {
                "dim": 1024,
                "n_bins": 4000,
                "tokenizer": "tokenizers",
                "tokenizer_path": str(tokenizer),
            },
        },
        "mimi": {
            "dtype": "float32",
            "sample_rate": 24000,
            "inner_dim": 512,
            "outer_dim": 512,
            "channels": 1,
            "frame_rate": 12.5,
            "seanet": {
                "dimension": 512,
                "channels": 1,
                "n_filters": 64,
                "n_residual_layers": 1,
                "ratios": [6, 5, 4],
                "kernel_size": 7,
                "residual_kernel_size": 3,
                "last_kernel_size": 3,
                "dilation_base": 2,
                "pad_mode": "constant",
                "compress": 2,
            },
            "transformer": {
                "d_model": 512,
                "input_dimension": 512,
                "output_dimensions": [512],
                "num_heads": 8,
                "num_layers": 2,
                "layer_scale": 0.01,
                "context": 250,
                "dim_feedforward": 2048,
            },
            "quantizer": {"dimension": 32, "output_dimension": 512},
        },
    }


def collect_audio_chunks(chunks, max_samples: int, stop: threading.Event):
    collected = []
    sample_count = 0
    for chunk in chunks:
        remaining = max_samples - sample_count
        if remaining > 0:
            kept = chunk[:remaining]
            collected.append(kept)
            sample_count += kept.shape[-1]
        if sample_count >= max_samples:
            stop.set()
    return torch.cat(collected, dim=0) if collected else torch.empty(0)


def main() -> int:
    args = parse_args()
    try:
        device = resolve_device(args.device)
    except (RuntimeError, ValueError) as error:
        print(f"Invalid --device: {error}", file=sys.stderr)
        return 2
    if args.max_frames < 1 or args.max_tokens < 1:
        print("--max-frames and --max-tokens must be positive.", file=sys.stderr)
        return 2
    if args.sampler_decode_steps < 1:
        print("--sampler-decode-steps must be positive.", file=sys.stderr)
        return 2
    if args.threads < 1:
        print("--threads must be positive.", file=sys.stderr)
        return 2
    if args.frames_after_eos is not None and args.frames_after_eos < 0:
        print("--frames-after-eos cannot be negative.", file=sys.stderr)
        return 2
    if args.noise_clamp is not None and (
        not math.isfinite(args.noise_clamp) or args.noise_clamp <= 0
    ):
        print("--noise-clamp must be a finite positive number.", file=sys.stderr)
        return 2
    if (
        not math.isfinite(args.temperature)
        or args.temperature < 0
        or not math.isfinite(args.eos_threshold)
    ):
        print(
            "Temperature and EOS threshold must be finite; "
            "temperature cannot be negative.",
            file=sys.stderr,
        )
        return 2
    if args.text_file is not None:
        if not args.text_file.is_file():
            print(f"Text file is missing: {args.text_file}", file=sys.stderr)
            return 2
        args.text = args.text_file.read_text(encoding="utf-8")
    if not args.text.strip():
        print("Text prompt cannot be empty.", file=sys.stderr)
        return 2
    if not args.reference_root.is_dir():
        print("Reference implementation root is missing.", file=sys.stderr)
        return 2
    try:
        reference_commit = verify_reference_checkout(args.reference_root)
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 2
    sys.path.insert(0, str(args.reference_root))

    run_started = datetime.now(timezone.utc)
    if args.output is None:
        run_id = run_started.strftime("%Y%m%dT%H%M%S%fZ")
        args.output = (
            PROJECT_ROOT
            / ".data"
            / "benchmarks"
            / "pocket-tts-reference"
            / run_id
            / "reference.wav"
        )
    else:
        args.output = args.output.resolve()
    trace_paths = [
        path
        for path in (
            args.output,
            args.flow_prompt_trace,
            args.flow_sampler_trace,
            args.mimi_transformer_trace,
        )
        if path is not None
    ]
    existing_output = next((path for path in trace_paths if path.exists()), None)
    if existing_output is not None:
        print(f"Refusing to overwrite benchmark output: {existing_output}", file=sys.stderr)
        return 2

    for required in (args.model, args.voice, args.tokenizer):
        if not required.is_file():
            print(f"Required artifact is missing: {required}", file=sys.stderr)
            return 2

    try:
        artifact_hashes = {
            "model_sha256": sha256(args.model),
            "voice_sha256": sha256(args.voice),
            "tokenizer_sha256": sha256(args.tokenizer),
            "reference_source_commit": reference_commit,
            "reference_source_sha256": source_tree_sha256(
                args.reference_root / "pocket_tts"
            ),
        }

        from pocket_tts.models.tts_model import TTSModel
        from pocket_tts.utils.config import Config

        torch.set_num_threads(args.threads)
        torch.manual_seed(args.seed)

        model_load_started = time.perf_counter()
        model_config = Config(
            **make_config(
                args.model,
                args.tokenizer,
                args.language,
                args.reference_root,
            )
        )
        model = TTSModel._from_pydantic_config_with_weights(
            model_config,
            temp=args.temperature,
            sampler_decode_steps=args.sampler_decode_steps,
            noise_clamp=args.noise_clamp,
            eos_threshold=args.eos_threshold,
            origin=None,
        )
        model.eval()
        model.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        model_load_elapsed = time.perf_counter() - model_load_started

        voice_load_started = time.perf_counter()
        voice_state = model.get_state_for_audio_prompt(args.voice)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        voice_load_elapsed = time.perf_counter() - voice_load_started

        flow_prompt_activations: list[torch.Tensor | None] = [None] * len(
            model.flow_lm.transformer.layers
        )
        flow_sampler_activations: list[torch.Tensor | None] = [None] * len(
            model.flow_lm.flow_net.res_blocks
        )
        flow_sampler_forward_counts = [0] * len(flow_sampler_activations)
        mimi_transformer_activations: list[list[torch.Tensor | None]] = [
            [None, None]
            for _ in model.mimi.decoder_transformer.transformer.layers
        ]
        mimi_transformer_forward_counts = [0] * len(mimi_transformer_activations)
        trace_handles = []
        if args.flow_prompt_trace is not None:
            for index, layer in enumerate(model.flow_lm.transformer.layers):
                def capture_prompt_layer(
                    _module,
                    _inputs,
                    output,
                    layer_index=index,
                ) -> None:
                    if flow_prompt_activations[layer_index] is None:
                        if not isinstance(output, torch.Tensor):
                            raise TypeError("Flow transformer layer returned a non-tensor.")
                        flow_prompt_activations[layer_index] = (
                            output.detach().to(torch.float32).cpu().squeeze(0).contiguous()
                        )

                trace_handles.append(layer.register_forward_hook(capture_prompt_layer))
        if args.flow_sampler_trace is not None:
            for index, block in enumerate(model.flow_lm.flow_net.res_blocks):
                def capture_sampler_block(
                    _module,
                    _inputs,
                    output,
                    block_index=index,
                ) -> None:
                    call_index = flow_sampler_forward_counts[block_index]
                    flow_sampler_forward_counts[block_index] += 1
                    if call_index == args.sampler_decode_steps:
                        # The reference runs and discards the sampler during text prefill.
                        if not isinstance(output, torch.Tensor):
                            raise TypeError("Flow sampler block returned a non-tensor.")
                        flow_sampler_activations[block_index] = (
                            output.detach().to(torch.float32).cpu().squeeze(0).contiguous()
                        )

                trace_handles.append(block.register_forward_hook(capture_sampler_block))
        if args.mimi_transformer_trace is not None:
            model.max_decoder_frames_per_call = 1
            for index, layer in enumerate(
                model.mimi.decoder_transformer.transformer.layers
            ):
                def capture_mimi_layer(
                    _module,
                    _inputs,
                    output,
                    layer_index=index,
                ) -> None:
                    call_index = mimi_transformer_forward_counts[layer_index]
                    mimi_transformer_forward_counts[layer_index] += 1
                    if call_index < 2:
                        if not isinstance(output, torch.Tensor):
                            raise TypeError("Mimi transformer layer returned a non-tensor.")
                        mimi_transformer_activations[layer_index][call_index] = (
                            output.detach().to(torch.float32).cpu().squeeze(0).contiguous()
                        )

                trace_handles.append(layer.register_forward_hook(capture_mimi_layer))

        stop = threading.Event()
        max_samples = math.ceil(
            args.max_frames * model.sample_rate / model.mimi.frame_rate
        )
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        audio = collect_audio_chunks(
            model.generate_audio_stream(
                voice_state,
                args.text,
                frames_after_eos=args.frames_after_eos,
                max_tokens=args.max_tokens,
                copy_state=True,
                stop=stop,
            ),
            max_samples,
            stop,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        for handle in trace_handles:
            handle.remove()
        elapsed = time.perf_counter() - started
        samples = audio.detach().clamp(-1.0, 1.0).cpu().numpy()
        pcm = (samples * 32767.0).astype("int16")

        args.output.parent.mkdir(parents=True, exist_ok=True)
        scipy.io.wavfile.write(args.output, model.sample_rate, pcm)
        if args.flow_prompt_trace is not None:
            if any(activation is None for activation in flow_prompt_activations):
                raise RuntimeError("The reference did not capture every Flow prompt layer.")
            first_activation = flow_prompt_activations[0]
            assert first_activation is not None
            prompt_activations = [
                activation.tolist()
                for activation in flow_prompt_activations
                if activation is not None
            ]
            args.flow_prompt_trace.parent.mkdir(parents=True, exist_ok=True)
            args.flow_prompt_trace.write_text(
                json.dumps(
                    {
                        "format_version": 1,
                        **artifact_hashes,
                        "text": args.text,
                        "seed": args.seed,
                        "temperature": args.temperature,
                        "eos_threshold": args.eos_threshold,
                        "sampler_decode_steps": args.sampler_decode_steps,
                        "max_frames": args.max_frames,
                        "max_tokens": args.max_tokens,
                        "frames_after_eos": args.frames_after_eos,
                        "token_count": int(first_activation.shape[0]),
                        "hidden_size": int(first_activation.shape[-1]),
                        "layer_outputs": prompt_activations,
                    },
                    separators=(",", ":"),
                )
                + "\n",
                encoding="utf-8",
            )
        if args.flow_sampler_trace is not None:
            if any(activation is None for activation in flow_sampler_activations):
                raise RuntimeError("The reference did not capture every Flow sampler block.")
            first_activation = flow_sampler_activations[0]
            assert first_activation is not None
            sampler_activations = [
                activation.tolist()
                for activation in flow_sampler_activations
                if activation is not None
            ]
            args.flow_sampler_trace.parent.mkdir(parents=True, exist_ok=True)
            args.flow_sampler_trace.write_text(
                json.dumps(
                    {
                        "format_version": 1,
                        **artifact_hashes,
                        "text": args.text,
                        "seed": args.seed,
                        "temperature": args.temperature,
                        "eos_threshold": args.eos_threshold,
                        "sampler_decode_steps": args.sampler_decode_steps,
                        "max_frames": args.max_frames,
                        "max_tokens": args.max_tokens,
                        "frames_after_eos": args.frames_after_eos,
                        "reference_forward_call_index": args.sampler_decode_steps,
                        "hidden_size": int(first_activation.shape[-1]),
                        "block_outputs": sampler_activations,
                    },
                    separators=(",", ":"),
                )
                + "\n",
                encoding="utf-8",
            )
        if args.mimi_transformer_trace is not None:
            if any(
                activation is None
                for layer_activations in mimi_transformer_activations
                for activation in layer_activations
            ):
                raise RuntimeError(
                    "The reference did not capture two Mimi transformer calls for every layer."
                )
            first_activation = mimi_transformer_activations[0][0]
            assert first_activation is not None
            args.mimi_transformer_trace.parent.mkdir(parents=True, exist_ok=True)
            args.mimi_transformer_trace.write_text(
                json.dumps(
                    {
                        "format_version": 1,
                        **artifact_hashes,
                        "text": args.text,
                        "seed": args.seed,
                        "temperature": args.temperature,
                        "eos_threshold": args.eos_threshold,
                        "sampler_decode_steps": args.sampler_decode_steps,
                        "max_frames": args.max_frames,
                        "max_tokens": args.max_tokens,
                        "frames_after_eos": args.frames_after_eos,
                        "decoder_frames_per_call": [
                            int(mimi_transformer_activations[0][call_index].shape[0])
                            for call_index in range(2)
                            if mimi_transformer_activations[0][call_index] is not None
                        ],
                        "hidden_size": int(first_activation.shape[-1]),
                        "max_decoder_frames_per_call": 1,
                        "calls": [
                            [
                                activation.tolist()
                                for layer_activations in mimi_transformer_activations
                                if (activation := layer_activations[call_index])
                                is not None
                            ]
                            for call_index in range(2)
                        ],
                    },
                    separators=(",", ":"),
                )
                + "\n",
                encoding="utf-8",
            )
    except Exception as error:
        print(f"Reference generation failed: {error}", file=sys.stderr)
        return 1

    duration = samples.shape[-1] / model.sample_rate
    rtf = duration / elapsed if elapsed > 0 else 0.0
    metrics = {
        "schema_version": 1,
        "benchmark": "pocket-tts.reference-inference",
        "run_id": run_started.strftime("%Y%m%dT%H%M%S%fZ"),
        "generated_at_utc": datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z"),
        "samples": int(samples.shape[-1]),
        "sample_rate": int(model.sample_rate),
        "audio_seconds": duration,
        "model_load_seconds": model_load_elapsed,
        "voice_load_seconds": voice_load_elapsed,
        "generation_seconds": elapsed,
        "real_time_factor": rtf,
        "seed": args.seed,
        "temperature": args.temperature,
        "sampler_decode_steps": args.sampler_decode_steps,
        "noise_clamp": args.noise_clamp,
        "eos_threshold": args.eos_threshold,
        "frames_after_eos": args.frames_after_eos,
        "max_frames": args.max_frames,
        "max_tokens": args.max_tokens,
        "language": args.language,
        **artifact_hashes,
        "output_sha256": sha256(args.output),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "device": str(model.device),
        "device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
        "device_memory_peak_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "device_memory_peak_reserved_bytes": (
            torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
        ),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
    }
    print(json.dumps(metrics, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
