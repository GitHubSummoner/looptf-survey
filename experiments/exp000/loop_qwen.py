"""Loop wrapper around an unmodified Qwen3-4B stack.

Protocol geometry, zero-based and half-open:

    Prelude [0, 12) -> Loop [12, 24) repeated K times -> Coda [24, 36)

K is the number of times the whole middle block runs. K=1 visits each physical
layer once, in the original order, and does not copy weights, add gates, change
RoPE, or change the mask. K>1 reuses the same physical modules. Position ids are
the token positions, not the loop iteration.

KV slots are addressed by (physical_layer_id, loop_iteration). A later iteration
must not write into an earlier iteration's cache.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch
from torch import nn
from transformers.cache_utils import DynamicCache, DynamicLayer
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

PRELUDE = range(0, 12)
LOOP = range(12, 24)
CODA = range(24, 36)
N_PHYSICAL = 36


def execution_schedule(k: int) -> list[tuple[int, int]]:
    """Return (physical_layer_id, loop_iteration) in execution order."""
    if not isinstance(k, int) or k < 1:
        raise ValueError(f"K must be an integer >= 1, got {k!r}")
    schedule: list[tuple[int, int]] = [(i, 0) for i in PRELUDE]
    for iteration in range(k):
        schedule.extend((i, iteration) for i in LOOP)
    schedule.extend((i, 0) for i in CODA)
    return schedule


class LoopDynamicCache(DynamicCache):
    """Dynamic cache whose update() index is (physical layer, loop iteration).

    Attention modules pass their physical ``layer_idx``. The active iteration is
    ``loop_iteration``, which the wrapper sets before each layer call. Logical
    index ``physical + loop_iteration * num_physical_layers`` is unique across
    the two (or K) visits of one physical layer.

    ``Cache.reset`` on a DynamicLayer zeroes storage but keeps the old sequence
    axis, so a cleared request would append after a zero prefix. ``clear`` drops
    the stored tensors instead.
    """

    def __init__(self, num_physical_layers: int = N_PHYSICAL):
        super().__init__()
        if num_physical_layers < 1:
            raise ValueError(num_physical_layers)
        self.num_physical_layers = int(num_physical_layers)
        self.loop_iteration = 0

    def logical_index(self, physical_layer_idx: int) -> int:
        return int(physical_layer_idx) + self.loop_iteration * self.num_physical_layers

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        return super().update(
            key_states, value_states, self.logical_index(layer_idx), cache_kwargs
        )

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return super().get_seq_length(self.logical_index(layer_idx))

    def get_mask_sizes(self, cache_position, layer_idx: int):
        return super().get_mask_sizes(cache_position, self.logical_index(layer_idx))

    def slot(self, physical_layer_idx: int, loop_iteration: int):
        saved = self.loop_iteration
        try:
            self.loop_iteration = loop_iteration
            index = self.logical_index(physical_layer_idx)
        finally:
            self.loop_iteration = saved
        if index >= len(self.layers):
            raise KeyError((physical_layer_idx, loop_iteration))
        layer = self.layers[index]
        return layer.keys, layer.values

    def clear(self) -> None:
        self.loop_iteration = 0
        for layer in self.layers:
            layer.keys = None
            layer.values = None
            layer.is_initialized = False

    def export_slots(self) -> list[dict]:
        exported = []
        for index, layer in enumerate(self.layers):
            if not layer.is_initialized or layer.get_seq_length() == 0:
                continue
            exported.append(
                {
                    "logical_index": index,
                    "keys": layer.keys.detach().cpu().clone(),
                    "values": layer.values.detach().cpu().clone(),
                }
            )
        return exported

    def load_slots(self, slots: list[dict], device: torch.device) -> None:
        self.clear()
        if not slots:
            return
        last = max(slot["logical_index"] for slot in slots)
        while len(self.layers) <= last:
            self.layers.append(DynamicLayer())
        for slot in slots:
            layer = self.layers[slot["logical_index"]]
            layer.keys = slot["keys"].to(device)
            layer.values = slot["values"].to(device)
            layer.dtype = layer.keys.dtype
            layer.device = layer.keys.device
            layer.is_initialized = True


@dataclass
class LoopForwardOutput:
    logits: torch.Tensor
    loss: Optional[torch.Tensor]
    past_key_values: Optional[LoopDynamicCache]
    schedule: list[tuple[int, int]]
    module_ids: list[int]
    hidden_states: Optional[list[torch.Tensor]]


LayerFn = Callable[[int, int], nn.Module]


class LoopQwen3ForCausalLM(Qwen3ForCausalLM):
    """Qwen3 causal LM whose decoder stack can repeat the middle block."""

    def execution_schedule(self, k: int) -> list[tuple[int, int]]:
        if self.config.num_hidden_layers != N_PHYSICAL:
            raise RuntimeError(
                f"EXP-000 requires {N_PHYSICAL} physical layers, "
                f"config has {self.config.num_hidden_layers}"
            )
        return execution_schedule(k)

    def loop_forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[LoopDynamicCache] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        k: int = 1,
        capture_hidden: bool = False,
        layer_fn: Optional[LayerFn] = None,
    ) -> LoopForwardOutput:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be [batch, seq], got {tuple(input_ids.shape)}")
        schedule = self.execution_schedule(k)
        if layer_fn is None:
            layer_fn = lambda phys, it: self.model.layers[phys]  # noqa: E731

        if use_cache and past_key_values is None:
            past_key_values = LoopDynamicCache(num_physical_layers=N_PHYSICAL)
        if isinstance(past_key_values, LoopDynamicCache):
            # Mask length is read from slot (layer 0, iteration 0), the prelude.
            past_key_values.loop_iteration = 0

        inputs_embeds = self.model.embed_tokens(input_ids)
        if cache_position is None:
            if past_key_values is None:
                past_seen = 0
            else:
                past_seen = past_key_values.get_seq_length()
            cache_position = torch.arange(
                past_seen,
                past_seen + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        if not isinstance(attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "input_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {"full_attention": create_causal_mask(**mask_kwargs)}
            if self.model.has_sliding_layers:
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
        else:
            causal_mask_mapping = attention_mask

        hidden_states = inputs_embeds
        # One RoPE table for the token positions. Loop iterations reuse it.
        position_embeddings = self.model.rotary_emb(hidden_states, position_ids)

        module_ids: list[int] = []
        hidden_trace: Optional[list[torch.Tensor]] = [] if capture_hidden else None
        for physical_id, iteration in schedule:
            layer = layer_fn(physical_id, iteration)
            if isinstance(past_key_values, LoopDynamicCache):
                past_key_values.loop_iteration = iteration
            hidden_states = layer(
                hidden_states,
                attention_mask=causal_mask_mapping[layer.attention_type],
                position_ids=position_ids,
                past_key_values=past_key_values if use_cache else None,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )
            module_ids.append(id(layer))
            if hidden_trace is not None:
                hidden_trace.append(hidden_states)

        if isinstance(past_key_values, LoopDynamicCache):
            past_key_values.loop_iteration = 0

        hidden_states = self.model.norm(hidden_states)
        logits = self.lm_head(hidden_states)
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.vocab_size
            )
        return LoopForwardOutput(
            logits=logits,
            loss=loss,
            past_key_values=past_key_values if use_cache else None,
            schedule=schedule,
            module_ids=module_ids,
            hidden_states=hidden_trace,
        )


def original_forward(
    model: Qwen3ForCausalLM,
    input_ids: torch.LongTensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values=None,
    labels: Optional[torch.LongTensor] = None,
    use_cache: bool = False,
) -> CausalLMOutputWithPast:
    """Parent Qwen3 forward, with no loop schedule involved."""
    return model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        labels=labels,
        use_cache=use_cache,
    )
