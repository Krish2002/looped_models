"""Configuration for an Inkling-2-Mini-style looped retrofit of Qwen2 decoders.

Layout (zero-based Python slices over the pretrained ``layers``):
    prelude  = layers[0:loop_prelude_end]                 run once
    middle   = loop_blocks, e.g. [[9, 18], [18, 27]]      shared, run ``loop_num_passes`` times
    final    = layers[loop_blocks[-1][1]:]                run once on the LAST pass output

Every pass starts from the same prelude output. Pass 1 is the native Qwen forward; passes >= 2
additionally read the per-block residual writes of the immediately preceding pass through learned
readers and rank-``loop_gate_rank`` keep/gain gates at the Q, K, V and MLP inputs of every middle layer.
"""
from __future__ import annotations

from huggingface_hub.dataclasses import strict
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config


@strict
class LoopedQwen2Config(Qwen2Config):
    model_type = "looped_qwen2"

    loop_prelude_end: int = 9
    loop_blocks: list | None = None          # [[start, end), ...] contiguous middle blocks; default [[9,18],[18,27]]
    loop_num_passes: int = 3                 # evaluation switch (default 3)
    loop_gate_rank: int = 64
    loop_gate_init_std: float = 0.02         # std of the random init of the gate down-projection P
    loop_force_identity_gates: bool = False  # evaluation switch: keep=1, gain=0 on every read site

    def __post_init__(self, **kwargs):
        if self.loop_blocks is None:
            self.loop_blocks = [[9, 18], [18, 27]]
        self.loop_blocks = [list(map(int, b)) for b in self.loop_blocks]
        super().__post_init__(**kwargs)

    def validate_architecture(self):
        super().validate_architecture()
        b = self.loop_blocks
        if self.loop_num_passes < 1:
            raise ValueError("loop_num_passes must be >= 1")
        if len(b) < 1 or b[0][0] != self.loop_prelude_end:
            raise ValueError(f"first loop block must start at loop_prelude_end={self.loop_prelude_end}: {b}")
        for (s0, e0), (s1, _) in zip(b[:-1], b[1:]):
            if e0 != s1:
                raise ValueError(f"loop blocks must be contiguous: {b}")
        for s, e in b:
            if not 0 < s < e <= self.num_hidden_layers:
                raise ValueError(f"bad loop block {[s, e]} for {self.num_hidden_layers} layers")

    # ---- derived helpers -------------------------------------------------------------------------
    @property
    def loop_middle_start(self) -> int:
        return self.loop_blocks[0][0]

    @property
    def loop_middle_end(self) -> int:
        return self.loop_blocks[-1][1]

    @property
    def num_loop_layers(self) -> int:
        return self.loop_middle_end - self.loop_middle_start

    def num_cache_layers(self, num_passes: int | None = None) -> int:
        """One KV cache per (layer, pass): 36 + (passes - 1) * 18 = 72 for the default layout."""
        n = self.loop_num_passes if num_passes is None else num_passes
        return self.num_hidden_layers + (n - 1) * self.num_loop_layers


__all__ = ["LoopedQwen2Config"]
