"""Paso 5b: SFT. El modelo aprende a imitar las trazas del profesor.

Uso:  python train_sft.py --model Qwen/Qwen2.5-0.5B-Instruct --data data/sft.jsonl --out runs/sft-0.5b
Guarda solo el adaptador LoRA (unos pocos MB). La pérdida solo cuenta los tokens de la respuesta,
no los del enunciado (completion_only_loss).
"""
import argparse

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from common import LORA_KW, train_dtype

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
p.add_argument("--data", default="data/sft.jsonl")
p.add_argument("--out", default="runs/sft")
p.add_argument("--epochs", type=float, default=2)
p.add_argument("--max_steps", type=int, default=-1, help="solo para pruebas rápidas")
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--batch", type=int, default=4)
p.add_argument("--grad_acc", type=int, default=4)
p.add_argument("--max_length", type=int, default=2048)
p.add_argument("--report_to", default="none", help="'wandb' para ver las curvas en Weights & Biases")
a = p.parse_args()

dtype = train_dtype()
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype)
ds = load_dataset("json", data_files=a.data, split="train").select_columns(["prompt", "completion"])

cfg = SFTConfig(
    output_dir=a.out,
    num_train_epochs=a.epochs,
    max_steps=a.max_steps,
    learning_rate=a.lr,
    per_device_train_batch_size=a.batch,
    gradient_accumulation_steps=a.grad_acc,
    max_length=a.max_length,
    completion_only_loss=True,
    lr_scheduler_type="cosine",
    warmup_steps=0.05,  # fracción de los pasos totales
    logging_steps=10,
    save_strategy="no",
    bf16=dtype == torch.bfloat16,
    fp16=dtype == torch.float16,
    gradient_checkpointing=torch.cuda.is_available(),
    report_to=a.report_to,
    seed=42,
)
trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok,
                     peft_config=LoraConfig(**LORA_KW))
trainer.train()
trainer.save_model(a.out)
tok.save_pretrained(a.out)
print("Adaptador SFT guardado en", a.out)
