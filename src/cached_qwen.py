import torch
from transformers import DynamicCache


class CachedQwen:
    def __init__(self, model):
        self.model = model
        self.device = model.device
        self.cache = DynamicCache()

    @property
    def cache_length(self):
        return self.cache.get_seq_length()

    def prefill(self, ids):
        self.cache = DynamicCache()
        return self._forward(ids, logits_to_keep=1)[0]

    def append(self, ids):
        return self._forward(ids, logits_to_keep=0)

    def crop(self, length):
        self.cache.crop(length)

    def _forward(self, ids, *, logits_to_keep):
        start = self.cache_length
        end = start + len(ids)
        positions = torch.arange(start, end, device=self.device)
        output = self.model(
            input_ids=torch.tensor([ids], device=self.device),
            attention_mask=torch.ones((1, end), dtype=torch.long, device=self.device),
            position_ids=positions.unsqueeze(0),
            cache_position=positions,
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=logits_to_keep,
        )
        self.cache = output.past_key_values
        return output.logits[0]
