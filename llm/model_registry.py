"""Config-driven per-agent model routing for Phase 1 experiments."""
from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import yaml

from llm.qwen_wrapper import LLMBackend, MockBackend, QwenBackend, build_backend


class ModelRegistryError(ValueError):
    """Invalid or incomplete model routing configuration."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_fingerprint(model: Mapping[str, Any], root: Path) -> Optional[str]:
    supplied = model.get("sha256")
    if supplied:
        return str(supplied)
    location = model.get("path_or_hf_name") or model.get("hf_name")
    if not location:
        return None
    path = Path(str(location))
    if not path.is_absolute():
        path = root / path
    if path.is_file():
        return _sha256_file(path)
    return None


@dataclass
class LoadedModelRegistry:
    path: Path
    content: dict[str, Any]
    metadata: dict[str, Any]


def load_model_registry(config: dict[str, Any], project_root: str | Path) -> Optional[LoadedModelRegistry]:
    """Load and validate the optional registry; absent means legacy shared-model mode."""
    configured_path = config.get("models_file")
    if not configured_path:
        return None
    root = Path(project_root).resolve()
    path = Path(configured_path)
    if not path.is_absolute():
        path = root / path
    try:
        raw_bytes = path.read_bytes()
        registry = yaml.safe_load(raw_bytes)
    except (OSError, yaml.YAMLError) as exc:
        raise ModelRegistryError(f"could not load models file {path}: {exc}") from exc
    if not isinstance(registry, dict):
        raise ModelRegistryError("models file root must be a mapping")
    models = registry.get("models")
    if not isinstance(models, dict) or not models:
        raise ModelRegistryError("models file requires a non-empty models mapping")
    for key, entry in models.items():
        if not isinstance(key, str) or not isinstance(entry, dict):
            raise ModelRegistryError("models entries must map model keys to mappings")
        kind = entry.get("kind")
        if kind not in {"base", "adapter", "merged"}:
            raise ModelRegistryError(f"models.{key}.kind must be base, adapter, or merged")
        if kind == "base" and not entry.get("hf_name"):
            raise ModelRegistryError(f"models.{key}.hf_name is required for a base model")
        if kind in {"adapter", "merged"} and not entry.get("path_or_hf_name"):
            raise ModelRegistryError(f"models.{key}.path_or_hf_name is required for {kind}")
        if kind == "adapter" and not entry.get("base_model"):
            raise ModelRegistryError(f"models.{key}.base_model is required for an adapter")

    roles = registry.get("agents")
    if not isinstance(roles, dict):
        raise ModelRegistryError("models file requires an agents mapping")
    roles = {**roles, "hidden_states": registry.get("hidden_states"),
             "judge": registry.get("judge")}
    for role, model_key in roles.items():
        if model_key not in models:
            raise ModelRegistryError(f"role {role!r} references unknown model key {model_key!r}")

    mem1 = registry.get("mem1", {})
    if not isinstance(mem1, dict):
        raise ModelRegistryError("mem1 registry settings must be a mapping")
    interface = mem1.get("interface", "legacy_prompt")
    if interface not in {"legacy_prompt", "contract_v1_1"}:
        raise ModelRegistryError(f"unsupported MEM1 interface {interface!r}")
    if interface == "contract_v1_1" and not mem1.get("contract_file"):
        raise ModelRegistryError("contract_v1_1 requires mem1.contract_file")

    files: dict[str, dict[str, Any]] = {}
    paths_to_hash = {"models_file": path}
    contract_rel = mem1.get("contract_file")
    if contract_rel:
        contract_path = Path(contract_rel)
        if not contract_path.is_absolute():
            contract_path = root / contract_path
        paths_to_hash["contract_file"] = contract_path
        try:
            with contract_path.open(encoding="utf-8") as stream:
                contract_content = yaml.safe_load(stream)
        except (OSError, yaml.YAMLError) as exc:
            raise ModelRegistryError(f"could not read MEM1 contract {contract_path}: {exc}") from exc
        prompt_profiles = contract_content.get("prompt_profiles", {}) if isinstance(contract_content, dict) else {}
        prompts_dir = root / "agents" / "mem1" / "prompts"
        if interface == "contract_v1_1" and mem1.get("prompt_profile", "tuned") not in prompt_profiles:
            raise ModelRegistryError(
                f"MEM1 prompt profile {mem1.get('prompt_profile', 'tuned')!r} is absent from the contract")
        for profile_name, profile_path in prompt_profiles.items():
            p = Path(profile_path)
            if not p.is_absolute():
                p = prompts_dir / p
            paths_to_hash[f"prompt:{profile_name}"] = p
        ingest_text = contract_content.get("ingest", {}).get("user_text_file") if isinstance(contract_content, dict) else None
        if ingest_text:
            paths_to_hash["ingest_user_text"] = prompts_dir / ingest_text
    for name, file_path in paths_to_hash.items():
        if not file_path.is_file():
            raise ModelRegistryError(f"referenced registry file does not exist: {file_path}")
        files[name] = {"path": str(file_path), "sha256": _sha256_file(file_path)}

    artifacts = {}
    for key, entry in models.items():
        location = entry.get("path_or_hf_name") or entry.get("hf_name")
        artifacts[key] = {
            "kind": entry.get("kind"),
            "model_id_or_path": location,
            "base_model": entry.get("base_model"),
            "checkpoint_sha256": _checkpoint_fingerprint(entry, root),
        }
    metadata = {
        "models_file": str(path),
        "models_file_sha256": _sha256_file(path),
        "models_file_content": registry,
        "model_artifacts": artifacts,
        "agent_model_keys": dict(roles),
        "mem1_interface": interface,
        "mem1_prompt_profile": mem1.get("prompt_profile", "tuned"),
        "referenced_files": files,
    }
    return LoadedModelRegistry(path, registry, metadata)


@dataclass
class ModelRouting:
    backends: dict[str, LLMBackend]
    agent_keys: dict[str, str]
    role_keys: dict[str, str]
    metadata: Optional[dict[str, Any]] = None

    def for_agent(self, strategy: str) -> LLMBackend:
        try:
            return self.backends[self.agent_keys[strategy]]
        except KeyError as exc:
            raise ModelRegistryError(f"no model route configured for agent {strategy!r}") from exc

    def for_role(self, role: str) -> LLMBackend:
        try:
            return self.backends[self.role_keys[role]]
        except KeyError as exc:
            raise ModelRegistryError(f"no model route configured for role {role!r}") from exc


def _model_settings(entry: Mapping[str, Any], base: Mapping[str, Any], kind: str) -> dict[str, Any]:
    settings = {k: base[k] for k in ("generation_backend", "device", "dtype", "quantization",
                                      "attn_implementation") if k in base}
    settings.update({k: v for k, v in entry.items()
                     if k in {"generation_backend", "device", "dtype", "quantization",
                              "attn_implementation"}})
    if kind == "base":
        settings["hf_name"] = entry["hf_name"]
    else:
        settings["hf_name"] = entry["path_or_hf_name"]
    return settings


def _build_real_backend(model_key: str, entry: Mapping[str, Any], models: Mapping[str, Any],
                        built: dict[str, LLMBackend], config: dict[str, Any], root: Path) -> LLMBackend:
    kind = entry["kind"]
    if entry.get("generation_backend") == "mock":
        return MockBackend()
    if kind != "base" and str(entry.get("path_or_hf_name", "")).startswith("REPLACE_WITH_"):
        raise ModelRegistryError(
            f"models.{model_key}.path_or_hf_name is still a placeholder; real inference is disabled")
    if kind == "adapter":
        location = str(entry["path_or_hf_name"])
        base_key = entry["base_model"]
        if base_key not in built:
            raise ModelRegistryError(f"adapter base model {base_key!r} must be initialized before {model_key!r}")
        base_backend = built[base_key]
        if not isinstance(base_backend, QwenBackend):
            raise ModelRegistryError("PEFT adapters currently require a Transformers Qwen base backend")
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise ModelRegistryError("adapter loading requires PEFT; install it in the model environment") from exc
        try:
            adapter_path = Path(location)
            if not adapter_path.is_absolute() and (root / adapter_path).exists():
                location = str(root / adapter_path)
            peft_model = PeftModel.from_pretrained(base_backend.model, location)
        except Exception as exc:
            raise ModelRegistryError(f"could not load MEM1 adapter {location}: {exc}") from exc
        peft_model.eval()
        # Both handles share the base weights. The base handle disables the
        # adapter around generation/hidden-state extraction; MEM1 keeps it on.
        base_backend.model = peft_model
        base_backend._adapter_disabled = True
        adapter_backend = copy.copy(base_backend)
        adapter_backend._adapter_disabled = False
        adapter_backend.hidden_dim = peft_model.config.hidden_size
        return adapter_backend

    settings = _model_settings(entry, models.get("base", {}), kind)
    if kind == "merged":
        model_path = Path(settings["hf_name"])
        if not model_path.is_absolute() and (root / model_path).exists():
            settings["hf_name"] = str(root / model_path)
    settings.setdefault("generation_backend", "transformers")
    if settings["generation_backend"] == "mock":
        return MockBackend()
    model_config = dict(config)
    model_config["model"] = settings
    backend = build_backend(model_config)
    if kind == "base" and isinstance(backend, QwenBackend):
        backend._adapter_disabled = False
    return backend


def build_model_routing(config: dict[str, Any], project_root: str | Path,
                        registry: Optional[LoadedModelRegistry] = None,
                        backend_factory: Optional[Callable[..., LLMBackend]] = None) -> ModelRouting:
    """Build backends for registry mode, or preserve one shared legacy backend."""
    root = Path(project_root).resolve()
    if registry is None:
        llm = build_backend(config)
        return ModelRouting({"legacy": llm},
                            {strategy: "legacy" for strategy in config.get("strategies",
                                                                          ("rag", "episodic", "mem1"))},
                            {"hidden_states": "legacy", "judge": "legacy"}, None)

    content = registry.content
    models = content["models"]
    force_mock = config.get("model", {}).get("generation_backend") == "mock"
    if not force_mock:
        active_keys = set(content["agents"].values()) | {
            content.get("hidden_states"), content.get("judge")}
        for key in active_keys:
            entry = models[key]
            location = str(entry.get("path_or_hf_name", ""))
            if entry.get("kind") != "base" and location.startswith("REPLACE_WITH_"):
                raise ModelRegistryError(
                    f"models.{key}.path_or_hf_name is still a placeholder; real inference is disabled")
    built: dict[str, LLMBackend] = {}
    pending = dict(models)
    while pending:
        made_progress = False
        for key, entry in list(pending.items()):
            base_key = entry.get("base_model")
            if entry.get("kind") == "adapter" and base_key not in built:
                continue
            if force_mock:
                backend = (backend_factory(key, entry, built.get(base_key), True) if backend_factory
                           else MockBackend())
            elif backend_factory:
                backend = backend_factory(key, entry, built.get(base_key), False)
            else:
                backend = _build_real_backend(key, entry, models, built, config, root)
            built[key] = backend
            del pending[key]
            made_progress = True
        if not made_progress:
            raise ModelRegistryError("model registry has an unresolved adapter base or dependency cycle")

    agent_keys = dict(content["agents"])
    role_keys = {"hidden_states": content["hidden_states"], "judge": content["judge"]}
    return ModelRouting(built, agent_keys, role_keys, registry.metadata)


def attach_model_registry_metadata(config: dict[str, Any], registry: Optional[LoadedModelRegistry]) -> None:
    """Include referenced model/prompt identities in run configs and config hashes."""
    if registry is not None:
        config["_model_registry"] = registry.metadata
