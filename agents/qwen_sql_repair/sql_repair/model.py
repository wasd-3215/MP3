from functools import lru_cache
import json
import os
from pathlib import Path
from time import perf_counter


@lru_cache(maxsize=1)
def load_model(checkpoint=None):
    return LocalModel(checkpoint)


class LocalModel:
    def __init__(self, checkpoint=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        config_path = Path(__file__).resolve().parents[1] / "model.json"
        if checkpoint is not None:
            config_path = Path(checkpoint)
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        if not 1 <= self.config["max_new_tokens"] <= 2048:
            raise ValueError("max_new_tokens must be between 1 and 2048")
        model_dir = Path(os.environ["MP3_BASE_MODEL"]).resolve(strict=True)
        torch.set_num_threads(self.config["cpu_threads"])
        torch.set_num_interop_threads(1)
        self.torch = torch
        options = {"local_files_only": True, "trust_remote_code": False}
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, **options)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, use_safetensors=True,
            torch_dtype=getattr(torch, self.config["dtype"]), **options,
        ).eval()
        count = sum(parameter.numel() for parameter in self.model.parameters())
        if count > 1_000_000_000:
            raise ValueError(f"Model exceeds the course parameter limit: {count}")
        if "parameters" in self.config and count != self.config["parameters"]:
            raise ValueError(f"Unexpected model parameter count: {count}")
        adapter_identity = None
        if self.config.get("adapter"):
            import hashlib
            from peft import PeftModel

            adapter_dir = Path(os.environ["MP3_ADAPTER_DIR"]).resolve(strict=True)
            weights = adapter_dir / "adapter_model.safetensors"
            adapter_identity = hashlib.sha256(weights.read_bytes()).hexdigest()
            self.model = PeftModel.from_pretrained(
                self.model, adapter_dir, is_trainable=False, local_files_only=True,
            ).eval()
            count = sum(parameter.numel() for parameter in self.model.parameters())
            if count > 1_000_000_000:
                raise ValueError(f"Model including adapter exceeds parameter limit: {count}")
        if self.config["quantization"] == "dynamic_int8_fbgemm":
            torch.backends.quantized.engine = "fbgemm"
            self.model = torch.ao.quantization.quantize_dynamic(
                self.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True,
            )
        self.identity = {
            "repository": self.config["repository"],
            "revision": self.config["revision"],
            "parameters": count,
            "adapter": adapter_identity,
            "dtype": self.config["dtype"],
            "quantization": self.config["quantization"],
        }
        self.log_path = Path(os.environ.get("MP3_MODEL_LOG", "model-generations.jsonl"))
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def generate(self, task_id, attempt, messages):
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_tokens = inputs["input_ids"].shape[-1]
        started = perf_counter()
        with self.torch.inference_mode():
            outputs = self.model.generate(
                **inputs, max_new_tokens=self.config["max_new_tokens"], do_sample=False,
                temperature=None, top_p=None, top_k=None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = outputs[0, input_tokens:]
        output = self.tokenizer.decode(generated, skip_special_tokens=True)
        record = {
            "task_id": task_id, "attempt": attempt, "model": self.identity,
            "prompt": prompt, "output": output, "input_tokens": input_tokens,
            "output_tokens": len(generated), "seconds": perf_counter() - started,
        }
        with self.log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
        return output
