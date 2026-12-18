"""Check the configuration and device fields that determine comparability."""

import pytest

from magere_eval import environment_probe
from magere_eval.environment import REDACTED, digest_resolved_config, sanitize_mapping


@pytest.mark.parametrize("key", ["tokens", "max_tokens", "max_new_tokens"])
def test_token_counts_affect_config_digest_but_credentials_remain_redacted(key) -> None:
    options = {"home": "", "username": ""}
    assert digest_resolved_config({key: 10}, **options) != digest_resolved_config({key: 11}, **options)
    assert sanitize_mapping({key: "sensitive"}, **options)[key] == REDACTED
    for field in ("api_token", "token", "access_tokens", "client_secret"):
        assert sanitize_mapping({field: 42}, **options)[field] == REDACTED


def test_cuda_driver_does_not_establish_the_runtime_version(monkeypatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(environment_probe, "nvml_devices_and_driver", lambda: ((), None))
    monkeypatch.setattr(environment_probe, "_run_nvidia_smi_gpu_names", lambda _: "A100")
    monkeypatch.setattr(environment_probe, "_run_nvidia_smi",
                        lambda _: "Driver Version: 550.0 CUDA Version: 12.4")
    assert environment_probe.probe_accelerator() == ("cuda", ("A100",), "550.0", None)


@pytest.mark.parametrize("value,expected", [
    ("RTX,1", ()),
    ("0,A100,1", ("RTX 4090",)),
    ("GPU-abcd,0", ("A100", "RTX 4090")),
    ("GPU-ab,1", ()),
    ("0,-1,1", ("RTX 4090",)),
])
def test_cuda_visibility_stops_on_invalid_or_ambiguous_tokens(monkeypatch, value, expected) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", value)
    monkeypatch.setattr(environment_probe, "_nvidia_smi_uuid_to_name",
                        lambda _: {"gpu-ab12-0000": "RTX 4090", "gpu-abcd-0000": "A100"})
    assert environment_probe._apply_cuda_visibility(("RTX 4090", "A100")) == expected
