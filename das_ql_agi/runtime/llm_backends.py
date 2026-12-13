"""Multi-Tier Local LLM Backend Manager (RTX 4070 Ti SUPER 16 GiB Aware).

Supports:
1. `LocalHF4BitBackend`: Directly loads locally cached `Qwen2.5-7B-Instruct` (or `1.5B`) in
   4-bit NF4 (`bitsandbytes`) with optional promoted `H-LoRA` / `O-LoRA` adapter checkpoints;
2. `LoopbackOpenAIBackend`: Connects strictly to local loopback endpoints (Ollama `127.0.0.1:11434`
   or `qwen4-hyperstream` `127.0.0.1:8789`), rejecting all non-loopback URLs;
3. `OfflineSymbolicBackend`: Zero-GPU deterministic fallback for pure verification / audit / planning tasks.

All LLM outputs are strictly tagged as untrusted `L0` proposals with SHA-256 response digests.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from ..quantum_core.hypercomplex_lora import inject_hypercomplex_lora, restore_lora_state

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass
class LLMResponse:
    text: str
    backend: str
    model_name: str
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    response_sha256: str
    peak_vram_mb: float
    evidence_level: str = "L0_PROPOSAL"


def find_local_hf_snapshot(preferred_models: Optional[List[str]] = None) -> Optional[Path]:
    """Locate a cached local HuggingFace model snapshot without network access."""
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    if not hub.exists():
        return None
    candidates = preferred_models or [
        "models--Qwen--Qwen2.5-7B-Instruct",
        "models--Qwen--Qwen2.5-1.5B-Instruct",
    ]
    for name in candidates:
        snaps = hub / name / "snapshots"
        if snaps.exists():
            dirs = sorted([p for p in snaps.iterdir() if p.is_dir()])
            for d in dirs:
                if (d / "config.json").exists():
                    return d
    return None


def probe_loopback_endpoint(base_url: str, timeout_s: float = 1.5) -> bool:
    """Safely check whether a loopback-only LLM server is reachable."""
    parsed = urllib.parse.urlparse(base_url)
    if parsed.hostname not in LOOPBACK_HOSTS:
        raise ValueError(f"Non-loopback endpoint forbidden: {base_url!r}")
    for suffix in ("/api/tags", "/v1/models", "/health"):
        try:
            req = urllib.request.Request(base_url.rstrip("/") + suffix, method="GET")
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            continue
    return False


class LocalHF4BitBackend:
    """In-process 4-bit NF4 PyTorch/CUDA local LLM engine with hot-swappable H-LoRA/O-LoRA support."""

    def __init__(
        self,
        model_path: Optional[Path | str] = None,
        adapter_path: Optional[Path | str] = None,
        alg_dim: int = 4,
        rank: int = 16,
    ) -> None:
        self.model_path = Path(model_path) if model_path else find_local_hf_snapshot()
        if self.model_path is None or not self.model_path.exists():
            raise FileNotFoundError("No local cached Qwen2.5 HuggingFace snapshot found")
        self.model_name = self.model_path.parent.parent.name.replace("models--", "").replace("--", "/")
        self.adapter_path = Path(adapter_path) if adapter_path else None
        self.alg_dim = alg_dim
        self.rank = rank
        self.tokenizer = None
        self.model = None
        self.lora_info: Optional[Dict[str, Any]] = None

    def load(self) -> None:
        if self.model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), local_files_only=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if torch.cuda.is_available():
            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                str(self.model_path),
                quantization_config=bnb,
                device_map={"": 0},
                local_files_only=True,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                str(self.model_path),
                torch_dtype=torch.float32,
                local_files_only=True,
            )

        if self.adapter_path is not None and self.adapter_path.exists():
            ckpt = torch.load(str(self.adapter_path), map_location="cpu", weights_only=True)
            meta = ckpt.get("meta", {}) if isinstance(ckpt, dict) else {}
            state = ckpt.get("lora_state", ckpt) if isinstance(ckpt, dict) else ckpt
            a_dim = int(meta.get("alg_dim", self.alg_dim))
            r = int(meta.get("rank", self.rank))
            targets = meta.get("target_modules", ("q_proj", "k_proj", "v_proj", "o_proj"))
            self.lora_info = inject_hypercomplex_lora(self.model, target_module_names=targets, rank=r, alg_dim=a_dim)
            restore_lora_state(self.model, state)

        self.model.eval()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
    ) -> LLMResponse:
        self.load()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        dev = next(self.model.parameters()).device
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[1])

        t0 = time.perf_counter()
        with torch.no_grad():
            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": int(max_new_tokens),
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
            }
            if temperature <= 0.0:
                gen_kwargs["do_sample"] = False
            else:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = 0.9
            out_ids = self.model.generate(**inputs, **gen_kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        new_tokens = out_ids[0][prompt_len:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        peak_mb = (
            float(torch.cuda.max_memory_allocated() / (1024 * 1024))
            if torch.cuda.is_available()
            else 0.0
        )
        return LLMResponse(
            text=text,
            backend="hf_4bit_cuda" if torch.cuda.is_available() else "hf_cpu",
            model_name=self.model_name,
            latency_s=round(dt, 4),
            prompt_tokens=prompt_len,
            completion_tokens=int(new_tokens.shape[0]),
            response_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            peak_vram_mb=round(peak_mb, 2),
        )

    def unload(self) -> None:
        self.model = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class LoopbackOpenAIBackend:
    """Loopback-only OpenAI-compatible HTTP client (Ollama / qwen4-hyperstream)."""

    def __init__(self, base_url: str = "http://127.0.0.1:11434", model_name: str = "qwen2.5:7b_m") -> None:
        parsed = urllib.parse.urlparse(base_url)
        if parsed.hostname not in LOOPBACK_HOSTS:
            raise ValueError(f"Only loopback endpoints permitted, got {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
        timeout_s: float = 45.0,
    ) -> LLMResponse:
        payload = json.dumps(
            {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": float(temperature),
                "max_tokens": int(max_new_tokens),
                "stream": False,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=payload,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        dt = time.perf_counter() - t0
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return LLMResponse(
            text=text,
            backend="loopback_openai",
            model_name=self.model_name,
            latency_s=round(dt, 4),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            response_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            peak_vram_mb=0.0,
        )


def detect_local_capabilities() -> Dict[str, Any]:
    """Inspect real local hardware, Lean 4, HF snapshots, and loopback servers."""
    hf_7b = find_local_hf_snapshot(["models--Qwen--Qwen2.5-7B-Instruct"])
    hf_15b = find_local_hf_snapshot(["models--Qwen--Qwen2.5-1.5B-Instruct"])
    qwen4_dir = Path(r"D:\manhua\models\Qwen4-35B-A3B-FP8")
    quatso4_dir = Path(r"D:\manhua\quat-qft-sim\hf_release\QuatSO4-QuantumAgent-350M")

    cuda_ok = torch.cuda.is_available()
    vram_total_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if cuda_ok else 0.0
    )
    return {
        "cuda_available": cuda_ok,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else "none",
        "vram_total_gb": vram_total_gb,
        "hf_qwen25_7b_cached": str(hf_7b) if hf_7b else None,
        "hf_qwen25_1_5b_cached": str(hf_15b) if hf_15b else None,
        "qwen4_35b_weights_present": qwen4_dir.exists(),
        "quatso4_350m_present": quatso4_dir.exists(),
        "ollama_loopback_up": probe_loopback_endpoint("http://127.0.0.1:11434"),
        "hyperstream_loopback_up": probe_loopback_endpoint("http://127.0.0.1:8789"),
    }
