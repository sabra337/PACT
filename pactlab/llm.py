from __future__ import annotations

import hashlib
import os
import time


def resolve_revision(model_id: str, revision: str | None = None) -> str:
    from huggingface_hub import model_info

    return model_info(model_id, revision=revision, token=os.environ.get("HF_TOKEN")).sha


class LocalModel:
    def __init__(self, model_id: str, revision: str | None = None, tensor_parallel_size: int = 1,
                 max_model_len: int = 12288, dtype: str = "auto", gpu_memory_utilization: float = 0.90,
                 seed: int = 0, enforce_eager: bool = False):
        from vllm import LLM

        self.model_id = model_id
        self.revision = resolve_revision(model_id, revision)
        self.engine_args = dict(model=model_id, revision=self.revision, tensor_parallel_size=tensor_parallel_size,
                                max_model_len=max_model_len, dtype=dtype,
                                gpu_memory_utilization=gpu_memory_utilization, seed=seed,
                                enforce_eager=enforce_eager, trust_remote_code=False)
        self.llm = LLM(**self.engine_args)
        self.tokenizer = self.llm.get_tokenizer()

    def describe(self) -> dict:
        return {"model_id": self.model_id, "revision": self.revision, "engine_args": self.engine_args}

    def chat_prompt(self, user_text: str, add_generation_prompt: bool = True) -> str:
        return self.tokenizer.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False,
                                                  add_generation_prompt=add_generation_prompt)

    def generate(self, prompts: list[str], max_tokens: int, stop: list[str] | None = None,
                 temperature: float = 0.0) -> tuple[list[dict], float]:
        from vllm import SamplingParams

        params = SamplingParams(temperature=temperature, max_tokens=max_tokens, stop=stop or None)
        t0 = time.time()
        outs = self.llm.generate(prompts, params, use_tqdm=True)
        wall = time.time() - t0
        records = []
        for prompt, o in zip(prompts, outs):
            c = o.outputs[0]
            rec = {
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "prompt": prompt,
                "output": c.text,
                "finish_reason": c.finish_reason,
                "prompt_tokens": len(o.prompt_token_ids or []),
                "output_tokens": len(c.token_ids or []),
            }
            m = getattr(o, "metrics", None)
            if m is not None:
                for k in ("arrival_time", "first_token_time", "finished_time"):
                    v = getattr(m, k, None)
                    if v is not None:
                        rec[k] = v
            records.append(rec)
        return records, wall
