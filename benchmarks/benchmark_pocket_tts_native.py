#!/usr/bin/env python3
"""Run repeatable native Pocket TTS inference benchmarks and record JSON results."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import wave


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    default_voice = project_root / ".models" / "py" / "alba.safetensors"
    if not default_voice.exists():
        default_voice = project_root / ".models" / "py" / "v3" / "alba.safetensors"
    executable_override = os.environ.get("POCKET_TTS_NATIVE_EXECUTABLE")
    if executable_override:
        default_executable = Path(executable_override)
        if not default_executable.is_absolute():
            default_executable = project_root / default_executable
    else:
        default_executable = project_root / ".builds" / "cpu"
        if os.name == "nt":
            default_executable /= "Release"
        default_executable /= "bin"
        if os.name == "nt":
            default_executable /= "Release"
        default_executable /= (
            "pocket-tts-generate.exe" if os.name == "nt" else "pocket-tts-generate"
        )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--executable",
        type=Path,
        default=default_executable,
    )
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    model_override = os.environ.get("POCKET_TTS_NATIVE_MODEL")
    if model_override:
        default_model = Path(model_override)
        if not default_model.is_absolute():
            default_model = project_root / default_model
    else:
        default_model = project_root / ".models" / "gguf" / "pocket-tts-b6369a24.gguf"
    parser.add_argument(
        "--model",
        type=Path,
        default=default_model,
    )
    parser.add_argument(
        "--voice",
        type=Path,
        default=default_voice,
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=project_root / ".models" / "py" / "tokenizer.model",
    )
    parser.add_argument("--text", default="Hello world.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--eos-threshold", type=float, default=-4.0)
    parser.add_argument("--sampler-decode-steps", type=int, default=1)
    parser.add_argument("--noise-clamp", type=float)
    parser.add_argument("--max-frames", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=50)
    parser.add_argument("--frames-after-eos", type=int)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as artifact:
        for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def source_revision(project_root: Path) -> tuple[str, str]:
    commit = subprocess.run(
        ["git", "-C", str(project_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if commit.returncode != 0:
        return "unavailable", "unavailable"
    status = subprocess.run(
        [
            "git",
            "-C",
            str(project_root),
            "status",
            "--porcelain",
            "--untracked-files=all",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if status.returncode != 0:
        return commit.stdout.strip(), "unavailable"
    return commit.stdout.strip(), str(bool(status.stdout.strip())).lower()


def latency_summary(values: list[float]) -> dict[str, float | int]:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Latency summary requires at least one sample.")
    p95_rank = max(1, math.ceil(0.95 * len(ordered)))
    return {
        "count": len(ordered),
        "mean_seconds": statistics.fmean(ordered),
        "median_seconds": statistics.median(ordered),
        "p95_nearest_rank_seconds": ordered[p95_rank - 1],
        "min_seconds": ordered[0],
        "max_seconds": ordered[-1],
        "population_stddev_seconds": statistics.pstdev(ordered),
    }


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    if args.samples < 1:
        print("Sample count must be at least 1.", file=sys.stderr)
        return 2
    if args.max_frames < 1 or args.max_tokens < 1 or args.sampler_decode_steps < 1:
        print("Frame, token, and sampler-step limits must be positive.", file=sys.stderr)
        return 2
    if args.frames_after_eos is not None and args.frames_after_eos < 0:
        print("Frames after EOS cannot be negative.", file=sys.stderr)
        return 2
    if args.threads < 1:
        print("Thread count must be at least 1.", file=sys.stderr)
        return 2
    if (
        not args.executable.is_file()
        or not args.model.is_file()
        or not args.voice.is_file()
        or not args.tokenizer.is_file()
    ):
        print("The executable or a required model artifact is missing.", file=sys.stderr)
        return 2

    started_at = datetime.now(timezone.utc)
    run_id = started_at.strftime("%Y%m%dT%H%M%S%fZ")
    if args.output is None:
        args.output = (
            project_root
            / ".data"
            / "benchmarks"
            / "pocket-tts-native"
            / run_id
            / "report.json"
        )
    else:
        args.output = args.output.resolve()
    output_paths = [
        args.output,
        *[
            args.output.with_name(f"{args.output.stem}_{index + 1:02d}.wav")
            for index in range(args.samples)
        ],
    ]
    existing_output = next((path for path in output_paths if path.exists()), None)
    if existing_output is not None:
        print(
            f"Refusing to overwrite benchmark output: {existing_output}",
            file=sys.stderr,
        )
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)

    hashes = {
        "native_executable_sha256": sha256(args.executable),
        "model_sha256": sha256(args.model),
        "voice_sha256": sha256(args.voice),
        "tokenizer_sha256": sha256(args.tokenizer),
    }
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = str(args.threads)
    if args.backend == "cuda":
        environment["NVIDIA_TF32_OVERRIDE"] = "0"
    generation_config = {
        "text": args.text,
        "seed": args.seed,
        "temperature": args.temperature,
        "eos_threshold": args.eos_threshold,
        "sampler_decode_steps": args.sampler_decode_steps,
        "noise_clamp": args.noise_clamp,
        "max_frames": args.max_frames,
        "max_tokens": args.max_tokens,
        "frames_after_eos": args.frames_after_eos,
        "backend": args.backend,
        "threads": args.threads,
        "nvidia_tf32_override": environment.get("NVIDIA_TF32_OVERRIDE"),
    }
    runs = []
    output_hashes = set()
    for index in range(args.samples):
        wav_path = args.output.with_name(f"{args.output.stem}_{index + 1:02d}.wav")
        command = [
            str(args.executable),
            "--backend",
            args.backend,
            "--threads",
            str(args.threads),
            "--model",
            str(args.model),
            "--tokenizer",
            str(args.tokenizer),
            "--voice",
            str(args.voice),
            "--text",
            args.text,
            "--output",
            str(wav_path),
            "--seed",
            str(args.seed),
            "--temperature",
            str(args.temperature),
            "--eos-threshold",
            str(args.eos_threshold),
            "--sampler-decode-steps",
            str(args.sampler_decode_steps),
            "--max-frames",
            str(args.max_frames),
            "--max-tokens",
            str(args.max_tokens),
            "--json",
        ]
        if args.noise_clamp is not None:
            command.extend(["--noise-clamp", str(args.noise_clamp)])
        if args.frames_after_eos is not None:
            command.extend(["--frames-after-eos", str(args.frames_after_eos)])

        started = time.perf_counter()
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        wall_seconds = time.perf_counter() - started
        if completed.returncode != 0:
            sys.stderr.write(completed.stderr)
            print(f"Native benchmark sample {index + 1} failed.", file=sys.stderr)
            return completed.returncode or 1
        try:
            metrics = json.loads(completed.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            print("Native CLI did not report valid JSON metrics.", file=sys.stderr)
            return 1

        with wave.open(str(wav_path), "rb") as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                print("Native output WAV has an unsupported format.", file=sys.stderr)
                return 1
            samples = wav.getnframes()
            sample_rate = wav.getframerate()
        if samples != metrics["samples"] or sample_rate != metrics["sample_rate"]:
            print("Native WAV header does not match the reported metrics.", file=sys.stderr)
            return 1
        digest = sha256(wav_path)
        output_hashes.add(digest)
        runs.append(
            {
                "sample": index + 1,
                "samples": samples,
                "sample_rate": sample_rate,
                "audio_seconds": samples / sample_rate,
                "wall_seconds": wall_seconds,
                "output_sha256": digest,
                "stage_seconds": {
                    key: metrics[key]
                    for key in (
                        "model_load_seconds",
                        "voice_load_seconds",
                        "text_preparation_seconds",
                        "prompt_seconds",
                        "flow_seconds",
                        "mimi_seconds",
                        "mimi_embedding_seconds",
                        "mimi_transformer_seconds",
                        "mimi_decoder_seconds",
                        "total_generation_seconds",
                    )
                },
                "flow_backbone_layer_seconds": metrics[
                    "flow_backbone_layer_seconds"
                ],
                "flow_net_block_seconds": metrics["flow_net_block_seconds"],
                "mimi_transformer_layer_seconds": metrics[
                    "mimi_transformer_layer_seconds"
                ],
                "mimi_transformer_ggml_projection_seconds": metrics[
                    "mimi_transformer_ggml_projection_seconds"
                ],
                "mimi_transformer_ggml_out_proj_seconds": metrics[
                    "mimi_transformer_ggml_out_proj_seconds"
                ],
                "mimi_transformer_ggml_linear1_seconds": metrics[
                    "mimi_transformer_ggml_linear1_seconds"
                ],
                "mimi_transformer_ggml_linear2_seconds": metrics[
                    "mimi_transformer_ggml_linear2_seconds"
                ],
                "frames_generated": metrics["frames_generated"],
                "text_chunks": metrics["text_chunks"],
            }
        )

    if len(output_hashes) != 1:
        print("Repeated runs produced different audio for the same seed.", file=sys.stderr)
        return 1

    stage_names = runs[0]["stage_seconds"]
    summary = {
        f"mean_{stage_name}": statistics.fmean(
            run["stage_seconds"][stage_name] for run in runs
        )
        for stage_name in stage_names
    }
    for metric, label in (
        ("flow_backbone_layer_seconds", "flow_backbone_layer"),
        ("flow_net_block_seconds", "flow_net_block"),
        ("mimi_transformer_layer_seconds", "mimi_transformer_layer"),
        (
            "mimi_transformer_ggml_projection_seconds",
            "mimi_transformer_ggml_projection",
        ),
        (
            "mimi_transformer_ggml_out_proj_seconds",
            "mimi_transformer_ggml_out_proj",
        ),
        (
            "mimi_transformer_ggml_linear1_seconds",
            "mimi_transformer_ggml_linear1",
        ),
        (
            "mimi_transformer_ggml_linear2_seconds",
            "mimi_transformer_ggml_linear2",
        ),
    ):
        for index in range(len(runs[0][metric])):
            summary[f"mean_{label}_{index}_seconds"] = statistics.fmean(
                run[metric][index] for run in runs
            )
    summary["mean_wall_seconds"] = statistics.fmean(
        run["wall_seconds"] for run in runs
    )
    summary["mean_real_time_factor"] = statistics.fmean(
        run["audio_seconds"] / run["stage_seconds"]["total_generation_seconds"]
        for run in runs
        if run["stage_seconds"]["total_generation_seconds"] > 0
    )
    summary["wall_latency_seconds"] = latency_summary(
        [run["wall_seconds"] for run in runs]
    )
    summary["generation_latency_seconds"] = latency_summary(
        [run["stage_seconds"]["total_generation_seconds"] for run in runs]
    )
    completed_at = datetime.now(timezone.utc)
    source_commit, source_dirty = source_revision(project_root)
    result = {
        "schema_version": 1,
        "benchmark": "pocket-tts.native-inference",
        "run_id": run_id,
        "started_at_utc": started_at.isoformat(timespec="milliseconds").replace(
            "+00:00", "Z"
        ),
        "completed_at_utc": completed_at.isoformat(timespec="milliseconds").replace(
            "+00:00", "Z"
        ),
        "generated_at": completed_at.isoformat(timespec="seconds").replace(
            "+00:00", "Z"
        ),
        "workload": {
            "generation_config": generation_config,
            "samples": args.samples,
            "warmups": 0,
            "fresh_process_per_sample": True,
        },
        "software": {
            "source_revision": source_commit,
            "source_tree_dirty": source_dirty,
        },
        "inputs": hashes,
        "sample_count": args.samples,
        "generation_config": generation_config,
        "artifacts": hashes,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
        },
        "runs": runs,
        "summary": summary,
    }
    try:
        with args.output.open("x", encoding="utf-8", newline="\n") as report_file:
            report_file.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    except FileExistsError:
        print(f"Refusing to overwrite benchmark report: {args.output}", file=sys.stderr)
        return 2
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
