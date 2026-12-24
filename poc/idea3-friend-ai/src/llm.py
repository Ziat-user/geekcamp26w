"""Local Hugging Face Transformers + optional PEFT LoRA runner."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import resolve_model_id


@dataclass
class GenerationResult:
    text: str
    latency_sec: float
    prompt_tokens: int
    generated_tokens: int
    vram_allocated_mb: float
    vram_reserved_mb: float


class LocalFriendLLM:
    """Loads a small local LLM (1.7B-4B) in bf16/fp16 on GPU with optional LoRA adapter."""

    def __init__(
        self,
        model_name: str = "qwen3-4b",
        lora_path: str | None = None,
        device: str = "auto",
    ) -> None:
        self.hf_id, self.disable_thinking = resolve_model_id(model_name)
        self.lora_path = lora_path
        self.device_arg = device
        self.tokenizer: Any = None
        self.model: Any = None
        self.load_time_sec: float = 0.0

    def load(self) -> None:
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.hf_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        use_cuda = torch.cuda.is_available() and self.device_arg != "cpu"
        dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else (
            torch.float16 if use_cuda else torch.float32
        )

        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.hf_id,
                dtype=dtype,
                device_map="auto" if use_cuda else None,
                use_kernels=False,
            )
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.hf_id,
                torch_dtype=dtype,
                device_map="auto" if use_cuda else None,
            )
        if not use_cuda:
            self.model.to("cpu")

        if self.lora_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, self.lora_path)

        self.model.eval()
        self.load_time_sec = time.perf_counter() - t0

    def _apply_chat_template(self, messages: list[dict[str, str]]) -> str:
        kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if self.disable_thinking:
            kwargs["enable_thinking"] = False
        try:
            return self.tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            return self.tokenizer.apply_chat_template(messages, **kwargs)

    def get_vram_mb(self) -> tuple[float, float]:
        if not torch.cuda.is_available():
            return 0.0, 0.0
        alloc = torch.cuda.memory_allocated() / (1024 * 1024)
        resv = torch.cuda.memory_reserved() / (1024 * 1024)
        return alloc, resv

    def get_runtime_info(self) -> dict[str, Any]:
        alloc, resv = self.get_vram_mb()
        return {
            "hf_id": self.hf_id,
            "lora_path": self.lora_path,
            "disable_thinking": self.disable_thinking,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "dtype": str(next(self.model.parameters()).dtype) if self.model is not None else "unloaded",
            "load_time_sec": round(self.load_time_sec, 2),
            "vram_allocated_mb": round(alloc, 1),
            "vram_reserved_mb": round(resv, 1),
        }

    @torch.inference_mode()
    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 120,
        temperature: float = 0.85,
        top_p: float = 0.92,
        repetition_penalty: float = 1.08,
        seed: int | None = None,
    ) -> GenerationResult:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model is not loaded. Call load() first.")

        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        prompt_str = self._apply_chat_template(messages)
        # Chat template already includes model-specific BOS/special tokens
        inputs = self.tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False)
        target_device = next(self.model.parameters()).device
        inputs = {k: v.to(target_device) for k, v in inputs.items()}
        prompt_tokens = int(inputs["input_ids"].shape[1])

        do_sample = temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "repetition_penalty": repetition_penalty,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        # Preserve model.generation_config.eos_token_id (e.g. Gemma 3 uses multiple EOS tokens)
        if getattr(self.model.generation_config, "eos_token_id", None) is None:
            gen_kwargs["eos_token_id"] = self.tokenizer.eos_token_id
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        t0 = time.perf_counter()
        output_ids = self.model.generate(**inputs, **gen_kwargs)
        latency = time.perf_counter() - t0

        new_ids = output_ids[0][prompt_tokens:]
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        alloc, resv = self.get_vram_mb()

        return GenerationResult(
            text=text,
            latency_sec=latency,
            prompt_tokens=prompt_tokens,
            generated_tokens=int(new_ids.shape[0]),
            vram_allocated_mb=alloc,
            vram_reserved_mb=resv,
        )
