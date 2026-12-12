"""
QLoRA / LoRA Supervised Fine-Tuning script for compact energy-domain SLMs
(e.g., Qwen/Qwen2.5-3B-Instruct or meta-llama/Llama-3.2-3B-Instruct).
Intended for GPU / Colab / Cloud ML compute with optional `finetune` dependencies installed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.finetuning.prepare_dataset import build_sft_jsonl


def run_qlora(
    base_model: str = "Qwen/Qwen2.5-3B-Instruct",
    output_dir: str = "artifacts/energy-slm-lora",
    epochs: int = 3,
) -> None:
    dataset_path = build_sft_jsonl()
    from datasets import load_dataset  # type: ignore
    from peft import LoraConfig  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments  # type: ignore
    from trl import SFTTrainer  # type: ignore

    ds = load_dataset("json", data_files=str(dataset_path), split="train")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(base_model, device_map="auto")
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_train_epochs=epochs,
        learning_rate=2e-4,
        logging_steps=5,
        save_strategy="epoch",
        fp16=True,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        peft_config=lora_cfg,
        args=args,
    )
    trainer.train()
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--output-dir", default="artifacts/energy-slm-lora")
    parser.add_argument("--epochs", type=int, default=3)
    cli_args = parser.parse_args()
    run_qlora(cli_args.base_model, cli_args.output_dir, cli_args.epochs)
