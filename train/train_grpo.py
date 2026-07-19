"""GRPO training: teach a small code model to write Python that passes tests.

    pip install -e '.[train]'          # on a CUDA GPU box
    python train/train_grpo.py --config configs/grpo_qwen_coder.yaml

How it works: for each problem the trainer samples `num_generations` attempts,
scores each with our reward functions (which run the code in the sandbox against
HIDDEN tests), computes each attempt's advantage relative to its group's mean,
and updates the QLoRA adapters toward the better-than-average attempts — with a
KL leash (`beta`) keeping it near the base model.

Watch `reward` in the logs: it should trend UP. A flat line means no learning
signal (base too weak, or reward mis-wired — run scripts/verify_dataset.py).
"""

from __future__ import annotations

import argparse
from functools import partial

import torch
import yaml
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import GRPOConfig, GRPOTrainer

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.load_mbpp import load_grpo_dataset  # noqa: E402
from rewards import code_reward, format_reward  # noqa: E402


def load_cfg(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_cfg(args.config)

    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # QLoRA: load the base in 4-bit; only the LoRA adapters will train.
    quant = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        if cfg["load_in_4bit"]
        else None
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"],
        quantization_config=quant,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    peft_config = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=cfg["lora_target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    dataset = load_grpo_dataset(split=cfg["train_split"], limit=cfg.get("train_limit"))

    # Bind sandbox settings into the correctness reward; GRPOTrainer forwards the
    # dataset's `tests` and `setup` columns as kwargs automatically.
    correctness = partial(
        code_reward,
        timeout_s=cfg["reward_timeout_s"],
        max_workers=cfg["reward_workers"],
    )
    correctness.__name__ = "code_reward"  # TRL uses __name__ for logging

    grpo_config = GRPOConfig(
        output_dir=cfg["output_dir"],
        num_generations=cfg["num_generations"],
        temperature=cfg["temperature"],
        max_prompt_length=cfg["max_prompt_length"],
        max_completion_length=cfg["max_completion_length"],
        beta=cfg["beta"],
        learning_rate=cfg["learning_rate"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        num_train_epochs=cfg["num_train_epochs"],
        max_steps=cfg["max_steps"],
        warmup_ratio=cfg["warmup_ratio"],
        bf16=cfg["bf16"],
        gradient_checkpointing=cfg["gradient_checkpointing"],
        use_vllm=cfg["use_vllm"],
        logging_steps=cfg["logging_steps"],
        save_steps=cfg["save_steps"],
        report_to=cfg["report_to"],
        run_name=cfg.get("run_name"),
        seed=cfg["seed"],
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[correctness, format_reward],
        args=grpo_config,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.save_model(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])
    print(f"[train] adapters saved to {cfg['output_dir']}")


if __name__ == "__main__":
    main()
