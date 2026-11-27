"""Resident target and one DynamicCache per admitted HTTP request."""
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch

from src.cached_qwen import CachedQwen
from src.online8 import BackendOOM
from src.phase5_backend import use_backend


class OnlineCache(CachedQwen):
    def last_logits(self, ids):
        # Existing append() retains every position's vocabulary row for speculative
        # verification. An online prefill needs at most the final row of a chunk.
        return self._forward(ids, logits_to_keep=1)[-1]


class QwenBackend:
    def __init__(self, model, tokenizer, info):
        self.model, self.tokenizer, self.info = model, tokenizer, info
        self.vocab_size = min(len(tokenizer), model.config.vocab_size)
        eos = model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, (tuple, list)) else [eos])

    def encode(self, prompt):
        return self.tokenizer.encode(prompt, add_special_tokens=False)

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def new_cache(self):
        return OnlineCache(self.model)

    def cuda_allocator_stats(self):
        device = self.model.device
        if device.type != "cuda":
            return None
        stats = torch.cuda.memory_stats(device)
        return dict(device=str(device), allocated_bytes=stats["allocated_bytes.all.current"],
                    reserved_bytes=stats["reserved_bytes.all.current"],
                    peak_allocated_bytes=stats["allocated_bytes.all.peak"],
                    peak_reserved_bytes=stats["reserved_bytes.all.peak"])

    def reset_cuda_peaks(self):
        if self.model.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.model.device)

    @torch.inference_mode()
    def advance(self, cache, ids, emit_token):
        try:
            logits = cache.last_logits(ids)
            if emit_token:
                return int(logits.argmax().item())
            # A nonfinal chunk has no token readback. Finish it before selecting
            # the next turn so cancellation and measured step spans share a GPU boundary.
            if self.model.device.type == "cuda":
                torch.cuda.current_stream(self.model.device).synchronize()
            return None
        except RuntimeError as exc:
            message = str(exc).lower()
            if isinstance(exc, torch.OutOfMemoryError) or ("cuda" in message and "out of memory" in message):
                raise BackendOOM(str(exc)) from exc
            raise

    def release_after_oom(self):
        torch.cuda.empty_cache()


@contextmanager
def resident_target(path, backend, awq_split, max_context, library=None):
    from scripts.phase2 import CUDA, load_model, local_tokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("the target-only online service requires CUDA")
    tokenizer = local_tokenizer(path)
    model = load_model(path, CUDA, torch.float16)
    config = model.config
    if max_context > config.max_position_embeddings:
        raise ValueError(f"max_context exceeds the checkpoint limit of {config.max_position_embeddings}")
    selection = (nullcontext(dict(backend="autoawq", split_k_iters="installed"))
                 if awq_split == "installed" else use_backend(model, backend, library=library))
    with selection as info:
        torch.cuda.synchronize(CUDA)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(CUDA)
        info = dict(info, model=Path(path).name, model_class=type(model).__name__,
                    device=str(CUDA), gpu=torch.cuda.get_device_name(CUDA),
                    device_total_bytes=torch.cuda.get_device_properties(CUDA).total_memory,
                    weight_resident_allocated_bytes=torch.cuda.memory_allocated(CUDA),
                    kv_bytes_per_token=(2 * config.num_hidden_layers * config.num_key_value_heads
                                        * config.head_dim * model.dtype.itemsize),
                    cache="DynamicCache", generation="greedy", batch_size=1)
        yield QwenBackend(model, tokenizer, info)
