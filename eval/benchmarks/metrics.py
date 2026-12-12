from __future__ import annotations

import math
from dataclasses import dataclass

from benchmarks.datasets import DatasetRecord
from benchmarks.models import Prediction


@dataclass(frozen=True)
class SnnMetricOverlay:
    """SNN scalars mapped from corinth-canal telemetry into a metrics summary."""

    firing_rate: float | None = None
    membrane_dv_dt: float | None = None
    spike_density: float | None = None
    routing_entropy: float | None = None


@dataclass(frozen=True)
class MetricsSummary:
    accuracy: float | None
    perplexity: float | None
    throughput: float
    latency_ms: float
    vram_gb: float
    routing_entropy: float | None
    spike_density: float | None = None
    # Optional MoE and SNN measurements.
    route_top1_agreement: float | None = None
    route_top2_agreement: float | None = None
    block_output_cosine: float | None = None
    resid_in_drift: float | None = None
    block_index: int | None = None
    expert_load_js: float | None = None
    scale_source: str | None = None
    sparsity: float | None = None
    firing_rate: float | None = None
    membrane_dv_dt: float | None = None


class MetricsAccumulator:
    def __init__(self) -> None:
        self._total = 0
        self._scored = 0
        self._correct = 0
        self._logprob_sum = 0.0
        self._token_count = 0
        self._lm_logprob_sum = 0.0
        self._lm_tokens = 0
        self._snn: SnnMetricOverlay | None = None

    def apply_snn(self, overlay: SnnMetricOverlay) -> None:
        """Attach SNN telemetry so ``summary()`` emits it beside traditional metrics."""

        self._snn = overlay

    def add(
        self,
        record: DatasetRecord,
        prediction: Prediction,
        *,
        language_modeling: bool = False,
    ) -> None:
        self._total += 1
        if language_modeling:
            self._add_language_model(prediction)
            return
        self._scored += 1
        self._logprob_sum += prediction.logprob
        self._token_count += prediction.tokens

        expected = record.answer_index if record.is_multiple_choice else record.reference
        if prediction.output == expected:
            self._correct += 1

    def _add_language_model(self, prediction: Prediction) -> None:
        values = prediction.token_logprobs or ()
        self._lm_logprob_sum += sum(values)
        self._lm_tokens += len(values)
        self._token_count += len(values)

    def summary(self, total_time_s: float, vram_gb: float) -> MetricsSummary:
        accuracy = self._correct / self._scored if self._scored else None
        if self._lm_tokens:
            perplexity = math.exp(-self._lm_logprob_sum / self._lm_tokens)
        elif self._scored:
            perplexity = math.exp(-self._logprob_sum / self._scored)
        else:
            perplexity = None
        throughput = self._token_count / total_time_s if total_time_s else 0.0
        latency_ms = (total_time_s / self._total * 1000.0) if self._total else 0.0

        activity = self._snn or SnnMetricOverlay()
        return MetricsSummary(
            accuracy=accuracy,
            perplexity=perplexity,
            throughput=throughput,
            latency_ms=latency_ms,
            vram_gb=vram_gb,
            routing_entropy=activity.routing_entropy,
            spike_density=activity.spike_density,
            firing_rate=activity.firing_rate,
            membrane_dv_dt=activity.membrane_dv_dt,
        )

    @property
    def token_count(self) -> int:
        return self._token_count
