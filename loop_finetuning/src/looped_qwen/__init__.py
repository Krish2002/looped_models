from .configuration_looped_qwen2 import LoopedQwen2Config
from .modeling_looped_qwen2 import LoopedQwen2ForCausalLM, LoopedQwen2Model


def register_auto():
    from transformers import AutoConfig, AutoModelForCausalLM
    try:
        AutoConfig.register("looped_qwen2", LoopedQwen2Config)
        AutoModelForCausalLM.register(LoopedQwen2Config, LoopedQwen2ForCausalLM)
    except ValueError:
        pass  # already registered


__all__ = ["LoopedQwen2Config", "LoopedQwen2ForCausalLM", "LoopedQwen2Model", "register_auto"]
