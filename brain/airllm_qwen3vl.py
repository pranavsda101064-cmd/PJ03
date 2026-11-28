"""AirLLM streaming adapter for Qwen3-VL-8B.

AirLLM has no Qwen3-VL class, so this subclass points its layer streamer at the
nested language model and keeps the vision tower resident, similar to the
upstream Qwen3.8-27B adapter.
"""

from __future__ import annotations

from airllm.airllm_base import AirLLMBaseModel


class AirLLMQwen3VL(AirLLMBaseModel):
    """Stream Qwen3-VL's decoder while keeping the vision tower resident."""

    def set_layer_names_dict(self) -> None:
        self.layer_names_dict = {
            "embed": "model.language_model.embed_tokens",
            "layer_prefix": "model.language_model.layers",
            "norm": "model.language_model.norm",
            "lm_head": "lm_head",
            "resident": [
                "model.visual",
                "model.language_model.rotary_emb",
            ],
        }
