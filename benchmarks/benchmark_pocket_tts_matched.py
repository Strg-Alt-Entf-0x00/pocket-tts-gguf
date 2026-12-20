#!/usr/bin/env python3
"""Run matched native and PyTorch reference benchmarks for local model files."""

from __future__ import annotations

import argparse
from collections.abc import Callable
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

import numpy as np
import scipy.io.wavfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PINNED_REFERENCE_COMMIT = "796abfa0037a4172e9334566b3cfbf6df8eec240"
DEFAULT_VOICE = PROJECT_ROOT / ".models" / "py" / "alba.safetensors"
NATIVE_EXECUTABLE = (
    PROJECT_ROOT
    / ".builds"
    / "cpu"
    / "Release"
    / "bin"
    / "Release"
    / ("pocket-tts-generate.exe" if os.name == "nt" else "pocket-tts-generate")
)
NATIVE_CONVERTED_MODEL = (
    PROJECT_ROOT
    / ".builds"
    / "cpu"
    / "Release"
    / "pocket-tts-native-test-model.gguf"
)
DEFAULT_MODEL = (
    NATIVE_CONVERTED_MODEL
    if NATIVE_CONVERTED_MODEL.is_file()
    else PROJECT_ROOT / ".models" / "gguf" / "pocket-tts-b6369a24.gguf"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark native and PyTorch Pocket TTS with matched settings."
    )
    parser.add_argument(
        "--native-executable",
        type=Path,
        default=NATIVE_EXECUTABLE,
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
    )
    parser.add_argument(
        "--reference-model",
        type=Path,
        default=PROJECT_ROOT / ".models" / "py" / "tts_b6369a24.safetensors",
    )
    voice_options = parser.add_mutually_exclusive_group()
    voice_options.add_argument(
        "--voice",
        type=Path,
        default=DEFAULT_VOICE,
    )
    voice_options.add_argument("--clone-voice", type=Path)
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=PROJECT_ROOT / ".models" / "py" / "tokenizer.model",
        help="Native tokenizer file (SentencePiece model or tokenizer.json).",
    )
    parser.add_argument(
        "--reference-tokenizer",
        type=Path,
        default=PROJECT_ROOT / ".models" / "py" / "tokenizer.json",
    )
    parser.add_argument(
        "--reference-root",
        type=Path,
        default=PROJECT_ROOT
        / ".builds"
        / "benchmark-deps"
        / "references"
        / "pocket-tts",
    )
    parser.add_argument("--text", default="This is a longer test.")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--native-backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--reference-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--language",
        choices=("english", "german", "german_24l"),
        default="english",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--eos-threshold", type=float, default=1000000.0)
    parser.add_argument("--sampler-decode-steps", type=int, default=1)
    parser.add_argument("--decoder-batch-frames", type=int, default=1)
    parser.add_argument(
        "--pipeline",
        action="store_true",
        help="Enable native asynchronous CPU pipelining.",
    )
    parser.add_argument("--max-frames", type=int, default=30)
    parser.add_argument("--max-tokens", type=int, default=50)
    parser.add_argument("--frames-after-eos", type=int)
    parser.add_argument("--noise-clamp", type=float)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=PROJECT_ROOT / ".data" / "benchmarks" / "pocket-tts-matched",
    )
    return parser.parse_args()


def paired_execution_order(run_index: int) -> tuple[str, str]:
    return (
        ("native", "reference")
        if run_index % 2
        else ("reference", "native")
    )

def verify_reference_checkout(reference_root: Path) -> str:
    commit = subprocess.run(
        ["git", "-C", str(reference_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if commit != PINNED_REFERENCE_COMMIT:
        raise SystemExit(
            "The Pocket TTS reference is not at the pinned revision "
            f"{PINNED_REFERENCE_COMMIT}; fetch it with "
            "benchmarks/fetch_reference_sources.ps1."
        )
    status = subprocess.run(
        ["git", "-C", str(reference_root), "status", "--porcelain", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if status:
        raise SystemExit("The pinned Pocket TTS reference checkout is not clean.")
    return commit


def summarize_latency(values: list[float]) -> dict[str, float | int]:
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


def native_voice_arguments(voice_path: Path, clone_voice: bool) -> list[str]:
    return ["--clone-voice" if clone_voice else "--voice", str(voice_path)]


def describe_generation_mode(eos_threshold: float, max_frames: int) -> str:
    if eos_threshold >= 1000.0:
        return (
            f"This run used a high EOS threshold ({eos_threshold:g}) and "
            f"requested a maximum of {max_frames} frames. Actual output lengths "
            "may still differ between engines; use each run's generated-frame "
            "count when interpreting parity."
        )
    return (
        f"This run used natural EOS (threshold {eos_threshold:g}) with a "
        f"{max_frames}-frame safety cap."
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as artifact:
        for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_clone_voice_prompt(
    source: Path,
    output: Path,
    reference_root: Path,
) -> None:
    reference_root_text = str(reference_root)
    if reference_root_text not in sys.path:
        sys.path.insert(0, reference_root_text)
    from pocket_tts.data.audio import audio_read
    from pocket_tts.data.audio_utils import convert_audio

    audio, sample_rate = audio_read(source)
    mono_24khz = convert_audio(audio, sample_rate, 24000, 1)
    samples = mono_24khz.squeeze(0).detach().cpu().numpy()
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    scipy.io.wavfile.write(output, 24000, pcm)


def processor_name() -> str:
    fallback = platform.processor() or platform.machine()
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return str(name).strip() or fallback
        except OSError:
            return fallback
    return fallback


def process_memory_monitor(
    pid: int,
) -> tuple[
    Callable[[], tuple[int | None, int | None]],
    Callable[[], None],
    str,
]:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCountersEx(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [
            wintypes.DWORD,
            wintypes.BOOL,
            wintypes.DWORD,
        ]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCountersEx),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = kernel32.OpenProcess(0x0400 | 0x0010, False, pid)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())

        def sample() -> tuple[int, int]:
            counters = ProcessMemoryCountersEx()
            counters.cb = ctypes.sizeof(counters)
            if not psapi.GetProcessMemoryInfo(
                handle,
                ctypes.byref(counters),
                counters.cb,
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            return counters.PeakWorkingSetSize, counters.PeakPagefileUsage

        def close() -> None:
            if not kernel32.CloseHandle(handle):
                raise ctypes.WinError(ctypes.get_last_error())

        return (
            sample,
            close,
            "Windows GetProcessMemoryInfo",
        )

    if sys.platform.startswith("linux"):
        status_path = Path(f"/proc/{pid}/status")

        def sample_linux() -> tuple[int | None, int | None]:
            try:
                status = status_path.read_text(encoding="ascii")
            except FileNotFoundError:
                return None, None
            return parse_linux_process_memory(status, status_path), None

        return (
            sample_linux,
            lambda: None,
            "Linux /proc VmHWM with sampled VmRSS fallback",
        )

    return lambda: (None, None), lambda: None, "unavailable on this operating system"


def parse_linux_process_memory(status: str, status_path: Path) -> int | None:
    resident_bytes = None
    process_state = None
    for line in status.splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024
        if line.startswith("VmRSS:"):
            resident_bytes = int(line.split()[1]) * 1024
        elif line.startswith("State:"):
            process_state = line.split()[1]
    if process_state == "Z":
        return None
    if resident_bytes is not None:
        return resident_bytes
    raise RuntimeError(f"VmHWM and VmRSS are missing from {status_path}.")


def run_json_command(
    command: list[str], environment: dict[str, str] | None = None
) -> tuple[dict, float, dict]:
    started = time.perf_counter()
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=PROJECT_ROOT,
        env=environment,
    )
    try:
        sample_memory, close_memory, memory_profiler = process_memory_monitor(
            process.pid
        )
    except OSError:
        process.kill()
        process.communicate()
        raise

    peak_working_set_bytes = None
    peak_commit_bytes = None
    try:
        while process.poll() is None:
            working_set, commit = sample_memory()
            if working_set is not None:
                peak_working_set_bytes = max(
                    peak_working_set_bytes or 0,
                    working_set,
                )
            if commit is not None:
                peak_commit_bytes = max(peak_commit_bytes or 0, commit)
            time.sleep(0.01)
        stdout, stderr = process.communicate()
        working_set, commit = sample_memory()
        if working_set is not None:
            peak_working_set_bytes = max(
                peak_working_set_bytes or 0,
                working_set,
            )
        if commit is not None:
            peak_commit_bytes = max(peak_commit_bytes or 0, commit)
    except Exception:
        if process.poll() is None:
            process.kill()
        process.communicate()
        raise
    finally:
        close_memory()

    wall_seconds = time.perf_counter() - started
    if process.returncode != 0:
        raise subprocess.CalledProcessError(
            process.returncode,
            command,
            output=stdout,
            stderr=stderr,
        )
    for line in reversed(stdout.splitlines()):
        try:
            metrics = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(metrics, dict):
            memory = {
                "peak_working_set_bytes": peak_working_set_bytes,
                "peak_commit_bytes": peak_commit_bytes,
                "profiler": memory_profiler,
            }
            return metrics, wall_seconds, memory
    raise RuntimeError(
        f"Command did not emit a JSON metrics object: {command[0]}"
    )


def read_pcm(path: Path) -> tuple[int, np.ndarray]:
    sample_rate, samples = scipy.io.wavfile.read(path)
    if samples.dtype != np.int16 or samples.ndim != 1:
        raise RuntimeError(f"Expected mono int16 WAV output: {path}")
    return sample_rate, samples


def rms_dbfs(samples: np.ndarray) -> float:
    scaled = samples.astype(np.float64) / 32768.0
    rms = float(np.sqrt(np.mean(scaled * scaled))) if scaled.size else 0.0
    return float(20.0 * np.log10(rms + 1e-12))


def stft_magnitude(
    samples: np.ndarray,
    *,
    n_fft: int = 512,
    hop_length: int = 128,
) -> np.ndarray:
    signal = samples.astype(np.float64) / 32768.0
    if signal.size < n_fft:
        padded = np.zeros(n_fft, dtype=np.float64)
        padded[: signal.size] = signal
        frames = padded[np.newaxis, :]
    else:
        frames = np.lib.stride_tricks.sliding_window_view(signal, n_fft)[::hop_length]
    window = np.hanning(n_fft)
    window_scale = float(np.sum(window) * 0.5)
    return np.abs(np.fft.rfft(frames * window, axis=-1)) / window_scale


def compute_spectral_metrics(
    native_audio: np.ndarray,
    reference_audio: np.ndarray,
    *,
    n_fft: int = 512,
    hop_length: int = 128,
) -> dict[str, float]:
    common_samples = min(native_audio.size, reference_audio.size)
    native_mag = stft_magnitude(
        native_audio[:common_samples], n_fft=n_fft, hop_length=hop_length
    )
    reference_mag = stft_magnitude(
        reference_audio[:common_samples], n_fft=n_fft, hop_length=hop_length
    )
    # -80 dBFS power floor avoids amplifying inaudible int16 quantization noise in empty bins.
    power_floor = 1e-8
    native_log_power = 10.0 * np.log10(native_mag * native_mag + power_floor)
    reference_log_power = 10.0 * np.log10(reference_mag * reference_mag + power_floor)
    lsd_db = float(
        np.mean(
            np.sqrt(np.mean((native_log_power - reference_log_power) ** 2, axis=-1))
        )
    )
    ref_norm = float(np.linalg.norm(reference_mag))
    diff_norm = float(np.linalg.norm(native_mag - reference_mag))
    spectral_convergence = (
        0.0
        if (ref_norm == 0.0 and diff_norm == 0.0)
        else float(diff_norm / (ref_norm + 1e-10))
    )
    return {
        "log_spectral_distance_db": lsd_db,
        "spectral_convergence": spectral_convergence,
        "native_rms_dbfs": rms_dbfs(native_audio),
        "reference_rms_dbfs": rms_dbfs(reference_audio),
        "duration_ratio": float(native_audio.size / reference_audio.size),
    }


def compare_audio_outputs(
    native_rate: int,
    native_audio: np.ndarray,
    reference_rate: int,
    reference_audio: np.ndarray,
) -> tuple[dict | None, dict | None]:
    if (
        native_rate != reference_rate
        or not native_audio.size
        or not reference_audio.size
    ):
        return None, None

    common_samples = min(native_audio.size, reference_audio.size)
    difference = (
        native_audio[:common_samples].astype(np.int32)
        - reference_audio[:common_samples].astype(np.int32)
    )
    spectral = compute_spectral_metrics(native_audio, reference_audio)
    prefix_comparison = {
        "sample_rate": native_rate,
        "samples": int(common_samples),
        "native_samples": int(native_audio.size),
        "reference_samples": int(reference_audio.size),
        "max_pcm_delta": int(np.max(np.abs(difference), initial=0)),
        "pcm_rmse": float(np.sqrt(np.mean(difference.astype(np.float64) ** 2))),
        **spectral,
    }
    if native_audio.shape == reference_audio.shape:
        return prefix_comparison, prefix_comparison
    return None, prefix_comparison


def summarize(records: list[dict], audio_duration_seconds: float) -> dict:
    generation_key = "generation_seconds"
    if generation_key not in records[0]:
        generation_key = "total_generation_seconds"
    peak_working_sets = [
        record["peak_working_set_bytes"]
        for record in records
        if record["peak_working_set_bytes"] is not None
    ]
    peak_commits = [
        record["peak_commit_bytes"]
        for record in records
        if record["peak_commit_bytes"] is not None
    ]
    summary = {
        "runs": len(records),
        "median_wall_seconds": statistics.median(
            record["wall_seconds"] for record in records
        ),
        "median_model_load_seconds": statistics.median(
            record["model_load_seconds"] for record in records
        ),
        "median_voice_load_seconds": (
            statistics.median(
                record["voice_load_seconds"]
                for record in records
                if record.get("voice_load_seconds") is not None
            )
            if any(
                record.get("voice_load_seconds") is not None
                for record in records
            )
            else None
        ),
        "median_generation_seconds": statistics.median(
            record[generation_key] for record in records
        ),
        "audio_duration_seconds": audio_duration_seconds,
        "generation_real_time_factor": (
            audio_duration_seconds
            / statistics.median(record[generation_key] for record in records)
        ),
        "end_to_end_real_time_factor": (
            audio_duration_seconds
            / statistics.median(record["wall_seconds"] for record in records)
        ),
        "median_peak_working_set_bytes": (
            statistics.median(peak_working_sets) if peak_working_sets else None
        ),
        "median_peak_commit_bytes": (
            statistics.median(peak_commits) if peak_commits else None
        ),
        "median_device_memory_peak_allocated_bytes": (
            statistics.median(
                record["device_memory_peak_allocated_bytes"]
                for record in records
                if record.get("device_memory_peak_allocated_bytes") is not None
            )
            if any(
                record.get("device_memory_peak_allocated_bytes") is not None
                for record in records
            )
            else None
        ),
        "median_device_memory_peak_reserved_bytes": (
            statistics.median(
                record["device_memory_peak_reserved_bytes"]
                for record in records
                if record.get("device_memory_peak_reserved_bytes") is not None
            )
            if any(
                record.get("device_memory_peak_reserved_bytes") is not None
                for record in records
            )
            else None
        ),
    }
    summary["wall_latency_seconds"] = summarize_latency(
        [record["wall_seconds"] for record in records]
    )
    summary["generation_latency_seconds"] = summarize_latency(
        [record[generation_key] for record in records]
    )
    return summary


def render_markdown(report: dict) -> str:
    native = report["measurements"]["native"]
    reference = report["measurements"]["reference"]
    native_summary = report["summary"]["native"]
    reference_summary = report["summary"]["reference"]
    parity = report["audio_comparison"]
    memory_mib = 1024 * 1024
    reference_device = reference[0]["device"]
    reference_device_name = reference[0].get("device_name")
    if reference_device_name:
        reference_device = f"{reference_device} ({reference_device_name})"

    def format_memory(value: float | None) -> str:
        return f"{value / memory_mib:.1f} MiB" if value is not None else "not measured"

    def format_seconds(value: float | None) -> str:
        return f"{value:.3f}" if value is not None else "not exposed"
    lines = [
        "# Pocket TTS benchmark",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Language: `{report['settings']['language']}`",
        f"- Prompt: `{report['settings']['text']}`",
        f"- Settings: seed={report['settings']['seed']}, "
        f"temperature={report['settings']['temperature']}, "
        f"sampler steps={report['settings']['sampler_decode_steps']}, "
        f"threads={report['settings']['threads']}, "
        f"native decoder batch={report['settings']['native_decoder_batch_frames']}, "
        f"native pipeline={report['settings']['native_pipeline']}, "
        f"voice input={report['settings']['voice_input']}, "
        f"clone prompt preprocessing={report['settings']['clone_prompt_preprocessing']}, "
        f"max frames={report['settings']['max_frames']}, "
        f"max tokens={report['settings']['max_tokens']}",
        f"- CPU: {report['environment']['processor']} "
        f"({report['environment']['logical_cpu_count']} logical CPUs)",
        f"- OS: {report['environment']['platform']}",
        f"- Reference commit: `{report['software']['reference_source_commit']}`",
        f"- Compute: native {native[0].get('ggml_backend', 'unspecified')} "
        f"OMP_NUM_THREADS={report['settings']['threads']}; "
        f"reference {reference_device} with "
        f"{reference[0]['torch_threads']} PyTorch threads",
        "",
        "| Implementation | Median model load (s) | Median voice load (s) | "
        "Median generation (s) | Generation p95 (s) | Median end-to-end (s) | "
        "End-to-end p95 (s) | Generation RTF |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        "| Native C++ | "
        f"{native_summary['median_model_load_seconds']:.3f} | "
        f"{format_seconds(native_summary['median_voice_load_seconds'])} | "
        f"{native_summary['median_generation_seconds']:.3f} | "
        f"{native_summary['generation_latency_seconds']['p95_nearest_rank_seconds']:.3f} | "
        f"{native_summary['median_wall_seconds']:.3f} | "
        f"{native_summary['wall_latency_seconds']['p95_nearest_rank_seconds']:.3f} | "
        f"{native_summary['generation_real_time_factor']:.3f} |",
        "| PyTorch reference | "
        f"{reference_summary['median_model_load_seconds']:.3f} | "
        f"{format_seconds(reference_summary['median_voice_load_seconds'])} | "
        f"{reference_summary['median_generation_seconds']:.3f} | "
        f"{reference_summary['generation_latency_seconds']['p95_nearest_rank_seconds']:.3f} | "
        f"{reference_summary['median_wall_seconds']:.3f} | "
        f"{reference_summary['wall_latency_seconds']['p95_nearest_rank_seconds']:.3f} | "
        f"{reference_summary['generation_real_time_factor']:.3f} |",
        "",
        "Median peak process memory:",
        "",
        f"- Native working set: "
        f"{format_memory(native_summary['median_peak_working_set_bytes'])}",
        f"- Reference working set: "
        f"{format_memory(reference_summary['median_peak_working_set_bytes'])}",
        f"- Native commit: "
        f"{format_memory(native_summary['median_peak_commit_bytes'])}",
        f"- Reference commit: "
        f"{format_memory(reference_summary['median_peak_commit_bytes'])}",
        f"- Measurement: {report['environment']['memory_profiler']}",
        f"- Reference device peak allocated: "
        f"{format_memory(reference_summary['median_device_memory_peak_allocated_bytes'])}",
        f"- Reference device peak reserved: "
        f"{format_memory(reference_summary['median_device_memory_peak_reserved_bytes'])}",
        "",
        "Native stage medians:",
        "",
    ]
    for metric, label in (
        ("text_preparation_seconds", "Text preparation"),
        ("prompt_seconds", "Prompt"),
        ("flow_seconds", "Flow"),
        ("mimi_embedding_seconds", "Mimi embedding"),
        ("mimi_transformer_seconds", "Mimi transformer"),
        ("mimi_decoder_seconds", "Mimi decoder"),
        ("mimi_decoder_conv1d_seconds", "Mimi decoder Conv1d"),
        ("mimi_decoder_convtranspose_seconds", "Mimi decoder ConvTranspose"),
    ):
        lines.append(
            f"- {label}: {statistics.median(record[metric] for record in native):.3f} s"
        )
    for key, label in (
        ("flow_backbone_layer_seconds", "Flow backbone"),
        ("flow_net_block_seconds", "Flow sampler block"),
        ("mimi_transformer_layer_seconds", "Mimi transformer"),
        (
            "mimi_transformer_ggml_projection_seconds",
            "GGML Mimi in-projection",
        ),
        (
            "mimi_transformer_ggml_out_proj_seconds",
            "GGML Mimi attention out-projection",
        ),
        (
            "mimi_transformer_ggml_linear1_seconds",
            "GGML Mimi FFN linear1",
        ),
        (
            "mimi_transformer_ggml_linear2_seconds",
            "GGML Mimi FFN linear2",
        ),
    ):
        lines.extend(["", f"{label} layer medians:", ""])
        count = len(native[0][key])
        for index in range(count):
            median_seconds = statistics.median(
                record[key][index] for record in native
            )
            lines.append(f"- Layer {index}: {median_seconds:.3f} s")
    lines.extend(
        [
            "",
            "RTF is audio duration divided by generation time; values above 1 "
            "are faster than real time. End-to-end time is measured in a fresh "
            "process and includes startup and model loading. "
            + describe_generation_mode(
                report["settings"]["eos_threshold"],
                report["settings"]["max_frames"],
            )
            + " Results are specific to this machine and configuration.",
            "",
        ]
    )
    if parity["available"]:
        lines.extend(
            [
                f"- Audio duration: {parity['audio_duration_seconds']:.3f} s",
                f"- Maximum PCM delta: {parity['max_pcm_delta']} int16 steps",
                f"- PCM RMSE: {parity['pcm_rmse']:.3f} int16 steps",
            ]
        )
        if parity.get("log_spectral_distance_db") is not None:
            lines.extend(
                [
                    f"- Log-spectral distance (LSD): {parity['log_spectral_distance_db']:.3f} dB",
                    f"- Spectral convergence: {parity['spectral_convergence']:.4f}",
                    f"- RMS loudness (native / reference): "
                    f"{parity['native_rms_dbfs']:.2f} dBFS / {parity['reference_rms_dbfs']:.2f} dBFS",
                ]
            )
    else:
        lines.append(
            "- Full-output audio parity unavailable because the output sample "
            "rates or lengths differ."
        )
        prefix = parity["common_prefix"]
        if prefix["available"]:
            lines.extend(
                [
                    f"- Common-prefix comparison: {prefix['compared_samples']} "
                    f"samples ("
                    f"{prefix['compared_samples'] / report['measurements']['native'][0]['sample_rate']:.3f} s)",
                    f"- Common-prefix maximum PCM delta: "
                    f"{prefix['max_pcm_delta']} int16 steps",
                    f"- Common-prefix PCM RMSE: {prefix['pcm_rmse']:.3f} int16 steps",
                ]
            )
            if prefix.get("log_spectral_distance_db") is not None:
                lines.extend(
                    [
                        f"- Common-prefix log-spectral distance (LSD): "
                        f"{prefix['log_spectral_distance_db']:.3f} dB",
                        f"- Common-prefix spectral convergence: "
                        f"{prefix['spectral_convergence']:.4f}",
                        f"- Full-clip RMS loudness (native / reference): "
                        f"{prefix['native_rms_dbfs']:.2f} dBFS / {prefix['reference_rms_dbfs']:.2f} dBFS "
                        f"(duration ratio: {prefix['duration_ratio']:.3f}x)",
                    ]
                )
            lines.append(
                "- Prefix metrics exclude all output-length and EOS differences; "
                "they do not imply duration parity."
            )
    lines.extend(
        [
            "",
            "## Artifact SHA-256",
            "",
        ]
    )
    for artifact, digest in report["artifacts"].items():
        lines.append(f"- `{artifact}`: `{digest}`")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    clone_voice = args.clone_voice is not None
    if clone_voice:
        args.voice = args.clone_voice
    if args.voice == DEFAULT_VOICE and not args.voice.is_file():
        versioned_voice = PROJECT_ROOT / ".models" / "py" / "v3" / "alba.safetensors"
        if versioned_voice.is_file():
            args.voice = versioned_voice
    if args.repeats < 1:
        raise SystemExit("--repeats must be at least 1.")
    if args.threads < 1:
        raise SystemExit("--threads must be positive.")
    if not args.text.strip():
        raise SystemExit("--text must not be empty.")
    if args.max_frames < 1 or args.max_tokens < 1:
        raise SystemExit("--max-frames and --max-tokens must be positive.")
    if args.max_frames > 2**31 - 1:
        raise SystemExit("--max-frames exceeds the supported native range.")
    if args.sampler_decode_steps < 1:
        raise SystemExit("--sampler-decode-steps must be positive.")
    if args.sampler_decode_steps > 2**31 - 1:
        raise SystemExit("--sampler-decode-steps exceeds the supported range.")
    if not 1 <= args.decoder_batch_frames <= 8:
        raise SystemExit("--decoder-batch-frames must be between 1 and 8.")
    if args.pipeline and args.native_backend != "cpu":
        raise SystemExit("--pipeline requires --native-backend cpu.")
    if not 0 <= args.seed <= 2**32 - 1:
        raise SystemExit("--seed must fit in an unsigned 32-bit integer.")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        raise SystemExit("--temperature must be finite and non-negative.")
    if not math.isfinite(args.eos_threshold):
        raise SystemExit("--eos-threshold must be finite.")
    if args.frames_after_eos is not None and args.frames_after_eos < 0:
        raise SystemExit("--frames-after-eos cannot be negative.")
    if args.noise_clamp is not None and (
        not math.isfinite(args.noise_clamp) or args.noise_clamp <= 0
    ):
        raise SystemExit("--noise-clamp must be finite and positive.")

    for attribute in (
        "native_executable",
        "model",
        "reference_model",
        "voice",
        "tokenizer",
        "reference_tokenizer",
        "reference_root",
    ):
        setattr(args, attribute, getattr(args, attribute).resolve())
    args.output_directory = args.output_directory.resolve()

    required_paths = {
        "native executable": args.native_executable,
        "GGUF model": args.model,
        "reference model": args.reference_model,
        "voice prompt": args.voice,
        "native tokenizer": args.tokenizer,
        "reference tokenizer": args.reference_tokenizer,
        "reference implementation": args.reference_root,
    }
    for name, path in required_paths.items():
        if not path.exists():
            raise SystemExit(f"Missing {name}: {path}")
    reference_commit = verify_reference_checkout(args.reference_root)

    started_at = datetime.now(timezone.utc)
    run_id = started_at.strftime("%Y%m%dT%H%M%S%fZ")
    run_directory = args.output_directory / run_id
    run_directory.mkdir(parents=True, exist_ok=False)
    voice_source = args.voice
    if clone_voice:
        args.voice = run_directory / "clone-prompt-24khz-mono.wav"
        prepare_clone_voice_prompt(voice_source, args.voice, args.reference_root)

    common = [
        "--text",
        args.text,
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
    ]
    if args.frames_after_eos is not None:
        common.extend(["--frames-after-eos", str(args.frames_after_eos)])
    if args.noise_clamp is not None:
        common.extend(["--noise-clamp", str(args.noise_clamp)])

    native_records = []
    reference_records = []
    comparison_records = []
    prefix_comparison_records = []
    native_environment = os.environ.copy()
    native_environment["OMP_NUM_THREADS"] = str(args.threads)
    if args.native_backend == "cuda":
        native_environment["NVIDIA_TF32_OVERRIDE"] = "0"
    reference_environment = os.environ.copy()
    if args.reference_device == "cuda":
        reference_environment["NVIDIA_TF32_OVERRIDE"] = "0"
    for run_index in range(1, args.repeats + 1):
        native_wav = run_directory / f"native-{run_index:02d}.wav"
        reference_wav = run_directory / f"reference-{run_index:02d}.wav"
        commands = {
            "native": (
                [
                    str(args.native_executable),
                    "--language",
                    args.language,
                    "--model",
                    str(args.model),
                    "--tokenizer",
                    str(args.tokenizer),
                    *native_voice_arguments(args.voice, clone_voice),
                    "--threads",
                    str(args.threads),
                    "--backend",
                    args.native_backend,
                    "--output",
                    str(native_wav),
                    *common,
                    "--decoder-batch-frames",
                    str(args.decoder_batch_frames),
                    *(["--pipeline"] if args.pipeline else []),
                    "--json",
                ],
                native_environment,
            ),
            "reference": (
                [
                    sys.executable,
                    str(
                        PROJECT_ROOT
                        / "benchmarks"
                        / "benchmark_pocket_tts_reference_inference.py"
                    ),
                    "--model",
                    str(args.reference_model),
                    "--tokenizer",
                    str(args.reference_tokenizer),
                    "--voice",
                    str(args.voice),
                    "--reference-root",
                    str(args.reference_root),
                    "--language",
                    args.language,
                    "--output",
                    str(reference_wav),
                    *common,
                    "--threads",
                    str(args.threads),
                    "--device",
                    args.reference_device,
                ],
                reference_environment,
            ),
        }
        results = {}
        for implementation in paired_execution_order(run_index):
            command, environment = commands[implementation]
            results[implementation] = run_json_command(
                command,
                environment=environment,
            )
        native_json, native_wall, native_memory = results["native"]
        reference_json, reference_wall, reference_memory = results["reference"]
        native_records.append(
            {
                **native_json,
                "voice_load_seconds": (
                    None if clone_voice else native_json["voice_load_seconds"]
                ),
                "wall_seconds": native_wall,
                **native_memory,
                "output_sha256": sha256(native_wav),
                "output_path": native_wav.name,
            }
        )
        reference_records.append(
            {
                **reference_json,
                "wall_seconds": reference_wall,
                **reference_memory,
                "output_sha256": sha256(reference_wav),
                "output_path": reference_wav.name,
            }
        )

        native_rate, native_audio = read_pcm(native_wav)
        reference_rate, reference_audio = read_pcm(reference_wav)
        comparison, prefix_comparison = compare_audio_outputs(
            native_rate,
            native_audio,
            reference_rate,
            reference_audio,
        )
        if comparison is not None:
            comparison_records.append(comparison)
        if prefix_comparison is not None:
            prefix_comparison_records.append(prefix_comparison)

    native_audio_duration = statistics.median(
        record["samples"] / record["sample_rate"] for record in native_records
    )
    reference_audio_duration = statistics.median(
        record["samples"] / record["sample_rate"]
        for record in reference_records
    )
    audio_comparison = {
        "available": len(comparison_records) == args.repeats,
        "runs": comparison_records,
        "common_prefix": {
            "available": len(prefix_comparison_records) == args.repeats,
            "compared_samples": (
                min(item["samples"] for item in prefix_comparison_records)
                if prefix_comparison_records
                else 0
            ),
            "max_pcm_delta": (
                max(item["max_pcm_delta"] for item in prefix_comparison_records)
                if prefix_comparison_records
                else None
            ),
            "pcm_rmse": (
                statistics.mean(
                    item["pcm_rmse"] for item in prefix_comparison_records
                )
                if prefix_comparison_records
                else None
            ),
            "log_spectral_distance_db": (
                statistics.mean(
                    item["log_spectral_distance_db"]
                    for item in prefix_comparison_records
                )
                if prefix_comparison_records
                else None
            ),
            "spectral_convergence": (
                statistics.mean(
                    item["spectral_convergence"]
                    for item in prefix_comparison_records
                )
                if prefix_comparison_records
                else None
            ),
            "native_rms_dbfs": (
                statistics.mean(
                    item["native_rms_dbfs"] for item in prefix_comparison_records
                )
                if prefix_comparison_records
                else None
            ),
            "reference_rms_dbfs": (
                statistics.mean(
                    item["reference_rms_dbfs"]
                    for item in prefix_comparison_records
                )
                if prefix_comparison_records
                else None
            ),
            "duration_ratio": (
                statistics.mean(
                    item["duration_ratio"] for item in prefix_comparison_records
                )
                if prefix_comparison_records
                else None
            ),
            "runs": prefix_comparison_records,
        },
    }
    if audio_comparison["available"]:
        audio_comparison["audio_duration_seconds"] = native_audio_duration
        audio_comparison["max_pcm_delta"] = max(
            item["max_pcm_delta"] for item in comparison_records
        )
        audio_comparison["pcm_rmse"] = statistics.mean(
            item["pcm_rmse"] for item in comparison_records
        )
        audio_comparison["log_spectral_distance_db"] = statistics.mean(
            item["log_spectral_distance_db"] for item in comparison_records
        )
        audio_comparison["spectral_convergence"] = statistics.mean(
            item["spectral_convergence"] for item in comparison_records
        )
        audio_comparison["native_rms_dbfs"] = statistics.mean(
            item["native_rms_dbfs"] for item in comparison_records
        )
        audio_comparison["reference_rms_dbfs"] = statistics.mean(
            item["reference_rms_dbfs"] for item in comparison_records
        )
        audio_comparison["duration_ratio"] = statistics.mean(
            item["duration_ratio"] for item in comparison_records
        )

    artifacts = {
        "native_executable": sha256(args.native_executable),
        "gguf_model": sha256(args.model),
        "reference_model": sha256(args.reference_model),
        "voice": sha256(voice_source),
        **(
            {"prepared_clone_prompt": sha256(args.voice)}
            if clone_voice
            else {}
        ),
        "tokenizer_model": sha256(args.tokenizer),
        "reference_tokenizer": sha256(args.reference_tokenizer),
    }
    native_summary = summarize(native_records, native_audio_duration)
    reference_summary = summarize(reference_records, reference_audio_duration)
    completed_at = datetime.now(timezone.utc)
    report = {
        "schema_version": 1,
        "benchmark": "pocket-tts.matched-inference",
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
            "settings": {
                "language": args.language,
                "text": args.text,
                "seed": args.seed,
                "temperature": args.temperature,
                "eos_threshold": args.eos_threshold,
                "sampler_decode_steps": args.sampler_decode_steps,
                "max_frames": args.max_frames,
                "max_tokens": args.max_tokens,
                "repeats": args.repeats,
                "warmups": 0,
            },
            "fresh_process_per_sample": True,
            "paired_execution_order": "alternating",
        },
        "environment": {
            "platform": platform.platform(),
            "processor": processor_name(),
            "logical_cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "memory_profiler": native_records[0]["profiler"],
        },
        "software": {
            "native_executable_sha256": artifacts["native_executable"],
            "reference_source_commit": reference_commit,
        },
        "inputs": {
            key: value
            for key, value in artifacts.items()
            if key != "native_executable"
        },
        "measurements": {
            "native": native_records,
            "reference": reference_records,
        },
        "summary": {
            "native": native_summary,
            "reference": reference_summary,
        },
        "settings": {
            "language": args.language,
            "text": args.text,
            "seed": args.seed,
            "temperature": args.temperature,
            "eos_threshold": args.eos_threshold,
            "sampler_decode_steps": args.sampler_decode_steps,
            "native_decoder_batch_frames": args.decoder_batch_frames,
            "native_pipeline": args.pipeline,
            "voice_input": "audio clone prompt" if clone_voice else "precomputed voice state",
            "clone_prompt_preprocessing": (
                "official Python audio_read + convert_audio to mono 24 kHz"
                if clone_voice
                else "not applicable"
            ),
            "max_frames": args.max_frames,
            "max_tokens": args.max_tokens,
            "frames_after_eos": args.frames_after_eos,
            "noise_clamp": args.noise_clamp,
            "repeats": args.repeats,
            "threads": args.threads,
            "native_backend": args.native_backend,
            "reference_device": args.reference_device,
            "native_nvidia_tf32_override": native_environment.get(
                "NVIDIA_TF32_OVERRIDE"
            ),
            "reference_nvidia_tf32_override": reference_environment.get(
                "NVIDIA_TF32_OVERRIDE"
            ),
        },
        "artifacts": artifacts,
        "audio_comparison": audio_comparison,
    }
    json_path = run_directory / "report.json"
    markdown_path = run_directory / "report.md"
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    print(markdown_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
