"""Construct the Ministral text adapter used for feasibility and training."""

PROJECTIONS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def load_text_model(snapshot, *, nf4):
    import torch
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        BitsAndBytesConfig,
    )

    config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
    options = {}
    if nf4:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float32,
        )
    model, loaded = AutoModelForCausalLM.from_pretrained(
        snapshot,
        config=config.text_config,
        key_mapping={r"^language_model\.": ""},
        dtype=torch.float32,
        device_map={"": 0},
        attn_implementation="eager",
        use_kernels=False,
        local_files_only=True,
        output_loading_info=True,
        **options,
    )
    if loaded["missing_keys"] or loaded["mismatched_keys"]:
        raise RuntimeError("the text backbone did not load all text weights")
    model.config.use_cache = False
    return model


def build_adapter(snapshot, *, nf4=True, alpha=32, dropout=0.0):
    """Load the text backbone and return a trainable, saveable PEFT model."""
    from peft import (
        get_peft_model,
        LoraConfig,
        prepare_model_for_kbit_training,
    )

    model = load_text_model(snapshot, nf4=nf4)
    checkpointing = {"use_reentrant": False}
    if nf4:
        model = prepare_model_for_kbit_training(
            model, gradient_checkpointing_kwargs=checkpointing
        )
    else:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=checkpointing
        )
    adapter = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=16,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=list(PROJECTIONS),
        ),
    )
    adapter.train()
    return adapter
