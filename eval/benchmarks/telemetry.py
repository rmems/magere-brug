from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess  # nosec B404
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from benchmarks.corinth_canal import CorinthCanalRun, load_corinth_canal, try_load_corinth_canal
from benchmarks.corinth_canal_values import _as_float, _as_int
from benchmarks.jsonio import write_json
from benchmarks.metrics import SnnMetricOverlay


@dataclass(frozen=True)
class SystemSnapshot:
    """Cross-platform hardware snapshot collected at benchmark start."""

    cpu_count_logical: int | None
    cpu_count_physical: int | None
    memory_total_gb: float | None
    memory_available_gb: float | None
    gpu_count: int | None
    gpu_names: list[str] | None
    gpu_driver_version: str | None
    cuda_version: str | None
    platform: str
    python_version: str


@dataclass(frozen=True)
class GPUMetrics:
    """GPU telemetry when pynvml / nvidia-ml-py is available."""

    index: int
    name: str
    utilization_percent: float | None
    memory_used_mb: int | None
    memory_total_mb: int | None
    temperature_c: int | None
    power_draw_w: float | None
    clock_sm_mhz: int | None
    clock_memory_mhz: int | None


@dataclass(frozen=True)
class RoutingMetrics:
    """Neuromorphic / SNN routing metrics."""

    routing_entropy: float | None = None
    spike_density: float | None = None
    latent_stability: float | None = None
    dv_dt_reductions: float | None = None
    event_rate: float | None = None
    firing_rate: float | None = None
    membrane_dv_dt: float | None = None


@dataclass(frozen=True)
class TelemetrySnapshot:
    """Complete telemetry collected for a benchmark run or dataset."""

    system: SystemSnapshot
    gpu_metrics: list[GPUMetrics] | None = None
    routing: RoutingMetrics | None = None
    kernel_occupancy: float | None = None
    vram_bandwidth_gbps: float | None = None
    notes: str | None = None
    model_family: str | None = None
    telemetry_run_id: str | None = None
    telemetry_source: str | None = None
    myelin_benchmark_id: str | None = None


# ---------------------------------------------------------------------------
# System collectors (no CUDA kernels)
# ---------------------------------------------------------------------------

def collect_system_snapshot() -> SystemSnapshot:
    cpu_count_logical = os.cpu_count()
    cpu_count_physical = None
    memory_total_gb = None
    memory_available_gb = None

    try:
        import psutil

        cpu_count_physical = psutil.cpu_count(logical=False)
        mem = psutil.virtual_memory()
        memory_total_gb = mem.total / (1024**3)
        memory_available_gb = mem.available / (1024**3)
    except ImportError:
        pass

    gpu_count, gpu_names, gpu_driver = _collect_gpu_info_nvidia()
    cuda_version = _collect_cuda_version()

    return SystemSnapshot(
        cpu_count_logical=cpu_count_logical,
        cpu_count_physical=cpu_count_physical,
        memory_total_gb=memory_total_gb,
        memory_available_gb=memory_available_gb,
        gpu_count=gpu_count,
        gpu_names=gpu_names,
        gpu_driver_version=gpu_driver,
        cuda_version=cuda_version,
        platform=platform.platform(),
        python_version=platform.python_version(),
    )


def _collect_cuda_version() -> str | None:
    """Prefer the driver report, falling back to the installed compiler."""
    # Resolve both executables explicitly and pass only fixed arguments.
    if smi := shutil.which("nvidia-smi"):
        try:
            report = subprocess.check_output(  # nosec B603 B607
                ["nvidia-smi"], executable=smi, text=True, stderr=subprocess.DEVNULL, timeout=5,
            )
        except (OSError, subprocess.SubprocessError, UnicodeError):
            report = ""
        if parts := report.partition("CUDA Version:")[2].split():
            return parts[0]
    if nvcc := shutil.which("nvcc"):
        try:
            report = subprocess.check_output(  # nosec B603 B607
                ["nvcc", "--version"], executable=nvcc, text=True, stderr=subprocess.DEVNULL, timeout=5,
            )
            return report.partition("release ")[2].partition(",")[0].strip() or None
        except (OSError, subprocess.SubprocessError, UnicodeError):
            return None
    return None


def _optional_metric[T](read: Callable[[], T]) -> T | None:
    try:
        return read()
    except Exception:
        return None


def _collect_gpu_info_nvidia() -> tuple[int | None, list[str] | None, str | None]:
    """Use pynvml if available; otherwise return None. No CUDA kernels."""
    try:
        from pynvml import (
            nvmlDeviceGetCount,
            nvmlDeviceGetHandleByIndex,
            nvmlDeviceGetName,
            nvmlInit,
            nvmlShutdown,
            nvmlSystemGetDriverVersion,
        )

        nvmlInit()
        try:
            count = nvmlDeviceGetCount()
            names = []
            for i in range(count):
                handle = nvmlDeviceGetHandleByIndex(i)
                name_bytes = nvmlDeviceGetName(handle)
                names.append(name_bytes.decode("utf-8") if isinstance(name_bytes, bytes) else str(name_bytes))
            driver = nvmlSystemGetDriverVersion()
            driver_str = driver.decode("utf-8") if isinstance(driver, bytes) else str(driver)
            return count, names, driver_str
        finally:
            nvmlShutdown()
    except Exception:
        return None, None, None


def collect_gpu_metrics() -> list[GPUMetrics] | None:
    """Per-GPU telemetry when pynvml is available."""
    try:
        from pynvml import (
            nvmlDeviceGetCount,
            nvmlDeviceGetHandleByIndex,
            nvmlDeviceGetClockInfo,
            nvmlDeviceGetMemoryInfo,
            nvmlDeviceGetName,
            nvmlDeviceGetPowerUsage,
            nvmlDeviceGetTemperature,
            nvmlDeviceGetUtilizationRates,
            nvmlInit,
            nvmlShutdown,
            NVML_CLOCK_SM,
            NVML_CLOCK_MEM,
            NVML_TEMPERATURE_GPU,
        )

        nvmlInit()
        try:
            metrics: list[GPUMetrics] = []
            count = nvmlDeviceGetCount()
            for i in range(count):
                handle = nvmlDeviceGetHandleByIndex(i)
                name_bytes = nvmlDeviceGetName(handle)
                name = name_bytes.decode("utf-8") if isinstance(name_bytes, bytes) else str(name_bytes)

                utilization = _optional_metric(lambda handle=handle: nvmlDeviceGetUtilizationRates(handle).gpu)
                memory = _optional_metric(lambda handle=handle: nvmlDeviceGetMemoryInfo(handle))
                temperature = _optional_metric(lambda handle=handle: nvmlDeviceGetTemperature(handle, NVML_TEMPERATURE_GPU))
                power = _optional_metric(lambda handle=handle: nvmlDeviceGetPowerUsage(handle) / 1000.0)
                clock_sm = _optional_metric(lambda handle=handle: nvmlDeviceGetClockInfo(handle, NVML_CLOCK_SM))
                clock_mem = _optional_metric(lambda handle=handle: nvmlDeviceGetClockInfo(handle, NVML_CLOCK_MEM))

                metrics.append(
                    GPUMetrics(
                        index=i,
                        name=name,
                        utilization_percent=utilization,
                        memory_used_mb=memory.used // (1024 * 1024) if memory else None,
                        memory_total_mb=memory.total // (1024 * 1024) if memory else None,
                        temperature_c=temperature,
                        power_draw_w=power,
                        clock_sm_mhz=clock_sm,
                        clock_memory_mhz=clock_mem,
                    )
                )
            return metrics
        finally:
            nvmlShutdown()
    except Exception:
        return None


def collect_telemetry_snapshot() -> TelemetrySnapshot:
    system = collect_system_snapshot()
    gpu_metrics = collect_gpu_metrics()
    return TelemetrySnapshot(system=system, gpu_metrics=gpu_metrics)


# ---------------------------------------------------------------------------
# Compatibility hooks for upstream telemetry artifacts
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CorinthCanalArtifact:
    """Compatibility hook for corinth-canal SNN / telemetry output files."""

    artifact_version: str
    experiment_id: str
    routing_entropy: float | None = None
    spike_density: float | None = None
    event_rate: float | None = None
    latent_stability: float | None = None
    dv_dt_reductions: float | None = None
    raw_path: str | None = None
    firing_rate: float | None = None
    membrane_dv_dt: float | None = None
    model_family: str | None = None
    model_slug: str | None = None
    ticks_completed: int | None = None
    latent_rows: int | None = None
    skipped: tuple[str, ...] = ()
    telemetry_source: str | None = None

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> "CorinthCanalArtifact":
        return CorinthCanalArtifact(
            artifact_version=raw.get("artifact_version", "unknown"),
            experiment_id=raw.get("experiment_id") or raw.get("run_id", ""),
            telemetry_source=raw.get("telemetry_source"),
            routing_entropy=_as_float(raw.get("routing_entropy")),
            spike_density=_as_float(raw.get("spike_density")),
            event_rate=_as_float(raw.get("event_rate")),
            latent_stability=_as_float(raw.get("latent_stability")),
            dv_dt_reductions=_as_float(raw.get("dv_dt_reductions")),
            raw_path=raw.get("raw_path"),
            firing_rate=_as_float(raw.get("firing_rate")),
            membrane_dv_dt=_as_float(raw.get("membrane_dv_dt")),
            model_family=raw.get("model_family"),
            model_slug=raw.get("model_slug"),
            ticks_completed=_as_int(raw.get("ticks_completed")),
            latent_rows=_as_int(raw.get("latent_rows")),
        )

    @staticmethod
    def from_run(run: CorinthCanalRun) -> "CorinthCanalArtifact":
        return CorinthCanalArtifact(
            artifact_version=run.artifact_version,
            experiment_id=run.experiment_id,
            telemetry_source=run.telemetry_source,
            routing_entropy=run.routing_entropy,
            spike_density=run.spike_density,
            event_rate=run.event_rate,
            latent_stability=run.latent_stability,
            dv_dt_reductions=run.dv_dt_reductions,
            raw_path=run.raw_path,
            firing_rate=run.firing_rate,
            membrane_dv_dt=run.membrane_dv_dt,
            model_family=run.model_family,
            model_slug=run.model_slug,
            ticks_completed=run.ticks_completed,
            latent_rows=run.latent_rows,
            skipped=run.skipped,
        )

    @staticmethod
    def from_file(path: Path) -> "CorinthCanalArtifact":
        return CorinthCanalArtifact.from_path(path)

    @staticmethod
    def from_path(path: Path) -> "CorinthCanalArtifact":
        return CorinthCanalArtifact.from_run(load_corinth_canal(path))

    @staticmethod
    def try_from_path(path: Path) -> "CorinthCanalArtifact | None":
        run = try_load_corinth_canal(path)
        if run is None:
            return None
        return CorinthCanalArtifact.from_run(run)

    def to_snn_overlay(self) -> SnnMetricOverlay:
        return SnnMetricOverlay(
            routing_entropy=self.routing_entropy,
            firing_rate=self.firing_rate,
            membrane_dv_dt=self.membrane_dv_dt,
            spike_density=self.spike_density,
        )


@dataclass(frozen=True)
class MyelinAcceleratorArtifact:
    """Compatibility hook for myelin-accelerator benchmark artifacts."""

    artifact_version: str
    benchmark_id: str
    kernel_occupancy: float | None = None
    vram_bandwidth_gbps: float | None = None
    gpu_utilization_percent: float | None = None
    latency_ms: float | None = None
    throughput_tops: float | None = None
    raw_path: str | None = None

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> "MyelinAcceleratorArtifact":
        return MyelinAcceleratorArtifact(
            artifact_version=raw.get("artifact_version", "unknown"),
            benchmark_id=raw.get("benchmark_id", ""),
            kernel_occupancy=_as_float(raw.get("kernel_occupancy")),
            vram_bandwidth_gbps=_as_float(raw.get("vram_bandwidth_gbps")),
            gpu_utilization_percent=_as_float(raw.get("gpu_utilization_percent")),
            latency_ms=_as_float(raw.get("latency_ms")),
            throughput_tops=_as_float(raw.get("throughput_tops")),
            raw_path=raw.get("raw_path"),
        )

    @staticmethod
    def from_file(path: Path) -> "MyelinAcceleratorArtifact":
        with path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        return MyelinAcceleratorArtifact.from_dict(raw)


# ---------------------------------------------------------------------------
# Merge upstream artifacts into a TelemetrySnapshot
# ---------------------------------------------------------------------------

def merge_upstream_artifacts(
    telemetry: TelemetrySnapshot,
    corinth: CorinthCanalArtifact | None = None,
    myelin: MyelinAcceleratorArtifact | None = None,
) -> TelemetrySnapshot:
    if corinth is not None:
        telemetry = _merge_corinth(telemetry, corinth)
    if myelin is not None:
        telemetry = _merge_myelin(telemetry, myelin)
    return telemetry


def _merge_corinth(telemetry: TelemetrySnapshot, corinth: CorinthCanalArtifact) -> TelemetrySnapshot:
    base = telemetry.routing or RoutingMetrics()
    notes = telemetry.notes
    if corinth.skipped:
        skipped_note = "skipped corinth-canal artifacts: " + ", ".join(corinth.skipped)
        notes = f"{notes}; {skipped_note}" if notes else skipped_note
    return replace(
        telemetry,
        routing=_routing_from_corinth(base, corinth),
        telemetry_run_id=corinth.experiment_id or None,
        telemetry_source=corinth.telemetry_source,
        notes=notes,
        model_family=_coalesce(corinth.model_family, telemetry.model_family),
    )


def _routing_from_corinth(base: RoutingMetrics, corinth: CorinthCanalArtifact) -> RoutingMetrics:
    return RoutingMetrics(
        routing_entropy=_coalesce(corinth.routing_entropy, base.routing_entropy),
        spike_density=_coalesce(corinth.spike_density, base.spike_density),
        latent_stability=_coalesce(corinth.latent_stability, base.latent_stability),
        dv_dt_reductions=_coalesce(corinth.dv_dt_reductions, base.dv_dt_reductions),
        event_rate=_coalesce(corinth.event_rate, base.event_rate),
        firing_rate=_coalesce(corinth.firing_rate, base.firing_rate),
        membrane_dv_dt=_coalesce(corinth.membrane_dv_dt, base.membrane_dv_dt),
    )


def _merge_myelin(
    telemetry: TelemetrySnapshot, myelin: MyelinAcceleratorArtifact
) -> TelemetrySnapshot:
    return replace(
        telemetry,
        myelin_benchmark_id=myelin.benchmark_id or None,
        kernel_occupancy=_coalesce(myelin.kernel_occupancy, telemetry.kernel_occupancy),
        vram_bandwidth_gbps=_coalesce(myelin.vram_bandwidth_gbps, telemetry.vram_bandwidth_gbps),
    )


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------

def telemetry_to_dict(telemetry: TelemetrySnapshot) -> dict[str, Any]:
    """Convert a TelemetrySnapshot to a plain dict for JSON/CSV embedding."""
    d: dict[str, Any] = {}
    sys_dict = asdict(telemetry.system)
    for k, v in sys_dict.items():
        d[f"sys_{k}"] = v
    if telemetry.gpu_metrics:
        d["gpu_metrics"] = [asdict(g) for g in telemetry.gpu_metrics]
    d.update(asdict(telemetry.routing or RoutingMetrics()))
    d["model_family"] = telemetry.model_family
    d["kernel_occupancy"] = telemetry.kernel_occupancy
    d["vram_bandwidth_gbps"] = telemetry.vram_bandwidth_gbps
    d["telemetry_notes"] = telemetry.notes
    d["telemetry_run_id"] = telemetry.telemetry_run_id
    d["myelin_benchmark_id"] = telemetry.myelin_benchmark_id
    d["telemetry_source"] = telemetry.telemetry_source
    return d


def write_telemetry_json(path: Path, telemetry: TelemetrySnapshot) -> None:
    """Write the standalone telemetry artifact as standard JSON.

    A benchmark run writes this alongside its main report, and hardware probes
    can legitimately yield a non-finite reading, so it goes through the same
    guard as every other report rather than calling json.dump directly.
    """
    write_json(path, telemetry_to_dict(telemetry))


def _coalesce(new: Any, old: Any) -> Any:
    return new if new is not None else old
