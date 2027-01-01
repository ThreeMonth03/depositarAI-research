"""Load the text model from the file that the site runs, for a small card.

The training corrects what the rounded weights get wrong, and each kind of
rounding changes other answers. So the training has to see the same 4-bit
weights as the site. blocks.py computes with them. Three choices make the
model fit on a card with 11 GB:

- The table with an embedding for each layer has 2.9 GB. It stays in the
  memory of the host, and only the rows of the tokens go to the card.
- The layers keep their 4-bit blocks and calculate in FP32. This card has no
  BF16, and FP16 overflows in this model.
- The layers after `num_hidden_layers - num_kv_shared_layers` make no keys and
  values. So they only need the places that predict the answer.
"""

import torch
from gguf import MODEL_ARCH, GGUFReader, get_tensor_name_map
from torch import nn
from transformers import Gemma4Config, Gemma4ForCausalLM

from reader.blocks import KINDS, dense, layer
from reader.settings import LORA

TABLE = "model.embed_tokens_per_layer"


class HostTable(nn.Module):
    """Look up the embeddings of all layers in the memory of the host."""

    def __init__(self, table, scale):
        super().__init__()
        # Not a parameter. So no training, copy or cast finds it.
        self.table, self.scale = table, scale

    def forward(self, tokens):
        rows = dense(self.table, tokens.flatten().cpu().numpy())
        rows = rows.view(*tokens.shape, -1).to(tokens.device)
        return rows * self.scale


def text_config(folder):
    config = Gemma4Config.from_pretrained(folder).get_text_config()
    config._attn_implementation = "sdpa"
    config.use_cache = False
    return config


def load(folder, file, device="cuda"):
    """Return the frozen text model.

    :param folder: has the settings of the model.
    :param file: has its weights, in GGUF.
    """
    config = text_config(folder)
    with torch.device("meta"):
        model = Gemma4ForCausalLM(config)  # pyright: ignore
    known = get_tensor_name_map(MODEL_ARCH.GEMMA4, config.num_hidden_layers)
    held = {one.name: one for one in GGUFReader(file).tensors}
    for name in [*model.model.state_dict()]:
        path, _, kind = f"model.{name}".rpartition(".")
        stem = known.get_name(f"model.{name}", (".weight",)) or ""
        tensor = held.get(f"{stem.removesuffix('.weight')}.weight")
        if tensor is None:
            raise ValueError(f"the file has no {path}")
        parent, _, own = path.rpartition(".")
        if path == TABLE:
            scale = config.hidden_size_per_layer_input**0.5
            setattr(model.model, own, HostTable(tensor, scale))
        elif path.endswith("_proj") and tensor.tensor_type in KINDS:
            linear = layer(tensor).to(device)
            setattr(model.get_submodule(parent), own, linear)
        else:
            weight = dense(tensor).to(device)
            if kind == "weight":
                weight = nn.Parameter(weight, requires_grad=False)
            setattr(model.get_submodule(path), kind, weight)
    model.lm_head.weight = model.model.embed_tokens.weight
    rebuild_buffers(model, config, device)
    return model


def rebuild_buffers(model, config, device):
    """Compute what the file doesn't store."""
    text = model.model
    text.rotary_emb = type(text.rotary_emb)(config).to(device)
    text.embed_tokens.embed_scale = torch.tensor(
        config.hidden_size**0.5, device=device
    )


def with_lora(model):
    """Add the small matrices that the training changes."""
    from peft import LoraConfig, get_peft_model  # pyright: ignore

    config = LoraConfig(
        r=LORA["rank"],
        lora_alpha=LORA["alpha"],
        lora_dropout=LORA["dropout"],
        target_modules=LORA["targets"],
        task_type="CAUSAL_LM",
    )
    tuned = get_peft_model(model, config, autocast_adapter_dtype=False)
    for name, weight in tuned.named_parameters():
        if weight.requires_grad and weight.dtype != torch.float32:
            raise ValueError(f"{name} isn't in FP32")
    return tuned
