"""Non-invasive runtime compatibility shim + Stage 1 timing observer for PR #12835 benchmark.

Loaded automatically via PYTHONPATH without modifying any repository files.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import json
import os
import sys
import time
from typing import Any

# Prevent httpx2 from trying to use socks5 ALL_PROXY without socksio.
os.environ.pop("ALL_PROXY", None)
os.environ.pop("all_proxy", None)

_LOG_PATH = os.environ.get("NVC_OBS_LOG")


def _log_event(record: dict[str, Any]) -> None:
    if not _LOG_PATH:
        return
    record.setdefault("wall_ts", time.time())
    record.setdefault("mono_ts", time.monotonic())
    record.setdefault("pid", os.getpid())
    try:
        with open(_LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _patch_vllm_kv_compat(module: Any, fullname: str) -> None:
    if fullname == "vllm.v1.core.kv_cache_planning":
        if not hasattr(module, "get_kv_cache_configs") and hasattr(module, "plan_kv_cache"):
            module.get_kv_cache_configs = module.plan_kv_cache
    elif fullname == "vllm.v1.core.kv_cache_utils":
        for attr in ("generate_scheduler_kv_cache_config", "resolve_kv_cache_block_sizes"):
            if not hasattr(module, attr):
                setattr(module, attr, lambda *a, **kw: None)


def _patch_talker_observer(module: Any) -> None:
    cls = getattr(module, "NemotronVoiceChatTalkerForConditionalGeneration", None)
    if cls is None or getattr(cls._native_preprocess, "_nvc_obs_wrapped", False):
        return
    orig = cls._native_preprocess
    session_start: dict[str, float] = {}
    call_idx: dict[str, int] = {}

    def wrapped(self: Any, input_ids: Any, info: dict[str, Any], device: Any, span: int, request_id: str) -> Any:
        now_m = time.monotonic()
        if request_id not in session_start:
            session_start[request_id] = now_m
            call_idx[request_id] = 0
        idx = call_idx[request_id]
        call_idx[request_id] = idx + 1
        offset_before = max(0, int(info.get("_omni_num_computed_tokens", 0) or 0))
        res = orig(self, input_ids, info, device, span, request_id)
        session = self._sessions.get(request_id)
        init_len = int(session["init_len"]) if session else -1
        step = int(session["step"]) if session else -1
        timeline_len = int(session["timeline"].numel()) if session else -1
        _log_event(
            {
                "event": "talker_preprocess",
                "req_id": str(request_id),
                "call_idx": idx,
                "offset": offset_before,
                "span": int(span),
                "init_len": init_len,
                "step": step,
                "timeline_len": timeline_len,
                "elapsed_from_first_s": round(now_m - session_start[request_id], 4),
            }
        )
        return res

    wrapped._nvc_obs_wrapped = True  # type: ignore[attr-defined]
    cls._native_preprocess = wrapped


def _patch_scheduler_observer(module: Any) -> None:
    cls = getattr(module, "OmniARScheduler", None)
    if cls is None or getattr(cls.schedule, "_nvc_obs_wrapped", False):
        return
    orig = cls.schedule
    seen_first_sched: set[str] = set()

    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = orig(self, *args, **kwargs)
        stage_id = getattr(self, "stage_id", None)
        if stage_id is None:
            vllm_cfg = getattr(self, "vllm_config", None)
            model_cfg = getattr(vllm_cfg, "model_config", None) if vllm_cfg is not None else None
            stage_id = getattr(model_cfg, "stage_id", None)
        num_sched = getattr(out, "num_scheduled_tokens", None) or {}
        for req_id, n_tok in num_sched.items():
            key = f"{stage_id}:{req_id}"
            if key in seen_first_sched:
                continue
            seen_first_sched.add(key)
            req = getattr(self, "requests", {}).get(req_id)
            _log_event(
                {
                    "event": "scheduler_first_step",
                    "stage_id": stage_id,
                    "req_id": str(req_id),
                    "scheduled_tokens": int(n_tok),
                    "num_tokens": getattr(req, "num_tokens", None),
                    "num_prompt_tokens": getattr(req, "num_prompt_tokens", None),
                    "num_computed_tokens": getattr(req, "num_computed_tokens", None),
                }
            )
        return out

    wrapped._nvc_obs_wrapped = True  # type: ignore[attr-defined]
    cls.schedule = wrapped


def _patch_vllm_plugins(module: Any) -> None:
    orig = getattr(module, "load_general_plugins", None)
    if orig is None or getattr(orig, "_nvc_obs_wrapped", False):
        return
    registered = {"done": False}

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        res = orig(*args, **kwargs)
        if not registered["done"]:
            registered["done"] = True
            try:
                from vllm_omni.engine.arg_utils import register_omni_models_to_vllm

                register_omni_models_to_vllm()
            except Exception as exc:
                _log_event({"event": "register_omni_models_error", "error": repr(exc)})
        return res

    wrapped._nvc_obs_wrapped = True  # type: ignore[attr-defined]
    module.load_general_plugins = wrapped


def _patch_omni_scheduler_mixin(module: Any) -> None:
    import msgspec

    orig_cls = getattr(module, "OmniEngineCoreOutput", None)
    if orig_cls is None or not isinstance(orig_cls, type):
        return
    valid_fields = {f.name for f in msgspec.structs.fields(orig_cls)}
    if "new_logprobs" in valid_fields:
        return

    def _compat_output(*args: Any, **kwargs: Any) -> Any:
        kwargs.pop("new_logprobs", None)
        return orig_cls(*args, **kwargs)

    module.OmniEngineCoreOutput = _compat_output


_WATCHED = {
    "vllm.plugins",
    "vllm.v1.core.kv_cache_planning",
    "vllm.v1.core.kv_cache_utils",
    "vllm_omni.core.sched.omni_scheduler_mixin",
    "vllm_omni.model_executor.models.nemotron_voicechat.nemotron_voicechat_talker",
    "vllm_omni.core.sched.omni_ar_scheduler",
}


class _PatchingLoader(importlib.abc.Loader):
    def __init__(self, wrapped_loader: Any, fullname: str) -> None:
        self._wrapped = wrapped_loader
        self._fullname = fullname

    def create_module(self, spec: Any) -> Any:
        if hasattr(self._wrapped, "create_module"):
            return self._wrapped.create_module(spec)
        return None

    def exec_module(self, module: Any) -> None:
        self._wrapped.exec_module(module)
        if self._fullname == "vllm.plugins":
            _patch_vllm_plugins(module)
        elif self._fullname.startswith("vllm.v1.core."):
            _patch_vllm_kv_compat(module, self._fullname)
        elif self._fullname == "vllm_omni.core.sched.omni_scheduler_mixin":
            _patch_omni_scheduler_mixin(module)
        elif self._fullname.endswith("nemotron_voicechat_talker"):
            _patch_talker_observer(module)
        elif self._fullname.endswith("omni_ar_scheduler"):
            _patch_scheduler_observer(module)


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target_name: str) -> None:
        self._target_name = target_name

    def create_module(self, spec: Any) -> Any:
        import importlib

        mod = importlib.import_module(self._target_name)
        sys.modules[spec.name] = mod
        return mod

    def exec_module(self, module: Any) -> None:
        pass


class _ObserverFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname == "vllm.model_executor.models.nemotron_h":
            return importlib.machinery.ModuleSpec(fullname, _AliasLoader("vllm.models.nemotron_h"))
        if fullname not in _WATCHED:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is not None and spec.loader is not None:
            spec.loader = _PatchingLoader(spec.loader, fullname)
        return spec


sys.meta_path.insert(0, _ObserverFinder())
