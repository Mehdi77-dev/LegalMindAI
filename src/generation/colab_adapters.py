"""Optional Colab-only model adapters. Import this module only in Colab."""
from __future__ import annotations

import gc
import time
from typing import Any

import numpy as np


class BgeM3QueryEncoder:
    def __init__(self, model_id: str, revision: str, device: str = "cuda", release_after_encode: bool = True):
        from sentence_transformers import SentenceTransformer
        self.model_id, self.revision, self.dimension = model_id, revision, 1024
        self.device, self.release_after_encode = device, release_after_encode
        self.model = SentenceTransformer(model_id, revision=revision, device=device, trust_remote_code=True)

    def encode(self, question: str) -> np.ndarray:
        vector = self.model.encode([question], convert_to_numpy=True, normalize_embeddings=False, show_progress_bar=False)[0]
        vector = np.asarray(vector, dtype=np.float32)
        if self.release_after_encode:
            del self.model
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.model = None
        return vector


class QwenGenerator:
    def __init__(self, model_id: str, revision: str, device: str = "cuda", precision: str = "fp16", max_new_tokens: int = 256, system_prompt: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.model_id, self.revision = model_id, revision
        self.device, self.max_new_tokens = device, max_new_tokens
        self.system_prompt = system_prompt
        dtype = torch.float16 if precision == "fp16" and device.startswith("cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, torch_dtype=dtype, trust_remote_code=True).to(device)
        self.model.eval()

    def _messages(self, question: str, context: str) -> list[dict[str, str]]:
        system = self.system_prompt or ("Tu es un assistant d'information juridique sur le droit marocain. "
                  "Réponds seulement à partir du contexte fourni. Cite les numéros d'article "
                  "présents dans le contexte. Si le contexte est insuffisant, dis-le. "
                  "Ne présente pas cette réponse comme un avis juridique.")
        user = f"Question : {question}\n\nContexte documentaire :\n{context}"
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def count_input_tokens(self, question: str, context: str) -> int:
        ids = self.tokenizer.apply_chat_template(self._messages(question, context), tokenize=True, add_generation_prompt=True)
        return len(ids)

    def generate(self, question: str, context: str) -> dict[str, Any]:
        return self.generate_messages(self._messages(question, context), self.max_new_tokens)

    def generate_messages(self, messages: list[dict[str, str]], max_new_tokens: int | None = None) -> dict[str, Any]:
        import torch
        encoded = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        if "attention_mask" not in encoded:
            encoded["attention_mask"] = torch.ones_like(encoded["input_ids"])
        input_len = encoded["input_ids"].shape[1]
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        token_limit = int(max_new_tokens or self.max_new_tokens)
        if token_limit < 1:
            raise ValueError("max_new_tokens must be positive")
        with torch.inference_mode():
            output = self.model.generate(**encoded, max_new_tokens=token_limit, do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
        elapsed = (time.perf_counter() - start) * 1000
        tokens = output[0, input_len:]
        text = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        count = int(tokens.numel())
        return {"text": text, "output_tokens": count, "generation_ms": elapsed,
                "truncated": count >= token_limit,
                "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None}

    def close(self) -> None:
        import torch
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
