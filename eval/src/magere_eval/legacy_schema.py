"""Schema versions and metric names shared by experiment import and plotting."""

from __future__ import annotations

from typing import Any


SCHEMA_MULTIBLOCK_V1 = "magere_eval.multiblock_metrics.v1"
SCHEMA_ROUTE_PRESERVATION_V1 = "magere_eval.route_preservation.v1"

# Tuple (not a set): membership must not raise TypeError when a JSON
# object or array is supplied under a version key.
_SUPPORTED_SCHEMA_VERSIONS = (1, "1", "v1", "1.0")

#: Canonical keys that select the import schema version, in precedence order.
#: The pre-rename spelling ``combine_import_schema`` is not a selector (it
#: must not override ``schema_version``) and is probed only so a declared
#: unsupported or null version is rejected instead of silently read as v1.
SCHEMA_VERSION_KEYS = ("peira_import_schema", "schema_version")
_PRERENAME_SCHEMA_VERSION_KEY = "combine_import_schema"


def experiment_identity(provenance: dict[str, Any]) -> dict[str, Any]:
    """Only declared IDs identify trials. An issue is a fallback for older inputs."""
    issue = provenance.get("issue")
    trial = provenance.get("experiment_id")
    return {"experiment_id": trial if trial is not None else issue, "issue": issue}


def is_supported_schema_version(version: object) -> bool:
    """JSON booleans are not version numbers, even though True equals 1."""
    return not isinstance(version, bool) and version in _SUPPORTED_SCHEMA_VERSIONS


def declared_schema_version(raw: dict[str, Any]) -> Any:
    """Return the first non-null declared version under ``SCHEMA_VERSION_KEYS``.

    Returns ``1`` only when no canonical version key is present at all
    (unversioned legacy input). A canonical key that is present but ``None``
    yields ``None`` so an explicit null is rejected instead of silently
    treated as v1.

    If the pre-rename key is present and is not a supported version (including
    an explicit ``None``), that value is returned so callers reject it. A
    supported value under the pre-rename key is ignored for selection.
    """
    if _PRERENAME_SCHEMA_VERSION_KEY in raw:
        prerename = raw[_PRERENAME_SCHEMA_VERSION_KEY]
        if not is_supported_schema_version(prerename):
            return prerename
    return next(
        (raw[key] for key in SCHEMA_VERSION_KEYS if raw.get(key) is not None),
        None if any(key in raw for key in SCHEMA_VERSION_KEYS) else 1,
    )


EXPERIMENT_SCHEMAS = {SCHEMA_MULTIBLOCK_V1, SCHEMA_ROUTE_PRESERVATION_V1}
ARMS = ("expert_only", "fp16_control")
# Use declared quantization units. The route schema's undeclared JS log base is rewritten
# when a record is built. Legacy speed/VRAM presets are not in this allowlist.
EXPERIMENT_METRICS = {
    "route_top1_agreement": ("fraction", "Top-1 router agreement with FP16", "router"),
    "route_top2_agreement": (
        "fraction",
        "Top-2 router set agreement with FP16",
        "router",
    ),
    "block_output_cosine": (
        "cosine",
        "Block output cosine similarity with FP16",
        "block",
    ),
    "resid_in_drift": (
        "relative norm",
        "Residual stream drift relative to FP16",
        "block",
    ),
    "expert_load_js": ("bits", "Expert-load Jensen-Shannon divergence", "router"),
}
RAW_METRIC_KEYS = (
    "router_top1_agreement",
    "router_top2_set_agreement",
    "router_topk_set_agreement",
    "block_output_cosine",
    "residual_drift_relative_norm",
    "expert_load_js_bits",
)
GATE_ALIASES = {
    "route_top1_agreement": "router_top1_agreement",
    "route_top2_agreement": "router_top2_set_agreement",
    "resid_in_drift": "residual_stream_drift",
    "expert_load_js": "expert_load_js_divergence",
}
