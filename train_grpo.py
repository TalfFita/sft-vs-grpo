"""Paso 6 (y 7): GRPO con recompensas verificables. Con --init_adapter entrena el modelo híbrido SFT -> GRPO.

Uso:
  GRPO:    python train_grpo.py --model Qwen/Qwen2.5-0.5B-Instruct --out runs/grpo-0.5b
  Híbrido: python train_grpo.py --model Qwen/Qwen2.5-0.5B-Instruct --init_adapter runs/sft-0.5b --out runs/hybrid-0.5b

En cada paso, para cada problema el modelo genera --num_generations respuestas; el corrector de
Reasoning Gym las puntúa (correctness_reward + format_reward) y GRPO refuerza las que superan la media del grupo.
"""
import argparse

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from common import LORA_KW, correctness_reward, format_reward, train_dtype

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
p.add_argument("--data", default="data/train.jsonl")
p.add_argument("--init_adapter", default=None, help="adaptador SFT del que partir (modelo híbrido)")
p.add_argument("--out", default="runs/grpo")
p.add_argument("--max_steps", type=int, default=300)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--num_generations", type=int, default=8)
p.add_argument("--prompts_per_step", type=int, default=4)
p.add_argument("--max_completion_length", type=int, default=768)
p.add_argument("--beta", type=float, default=0.0, help="peso del término KL frente al modelo de referencia")
p.add_argument("--use_vllm", action="store_true", help="generación mucho más rápida (recomendado en L4/A100)")
p.add_argument("--save_steps", type=int, default=50, help="cada cuántos pasos se guarda un punto de control en Drive")
p.add_argument("--report_to", default="none")
a = p.parse_args()

dtype = train_dtype()
tok = AutoTokenizer.from_pretrained(a.model)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype)
if a.init_adapter:
    model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
    peft_config = None  # seguimos entrenando el adaptador SFT
else:
    peft_config = LoraConfig(**LORA_KW)

ds = load_dataset("json", data_files=a.data, split="train").select_columns(["prompt", "task", "entry"])

cfg = GRPOConfig(
    output_dir=a.out,
    max_steps=a.max_steps,
    learning_rate=a.lr,
    lr_scheduler_type="constant_with_warmup",
    warmup_steps=0.03,
    num_generations=a.num_generations,
    per_device_train_batch_size=a.num_generations,
    gradient_accumulation_steps=a.prompts_per_step,
    max_completion_length=a.max_completion_length,
    temperature=1.0,
    beta=a.beta,
    reward_weights=[1.0, 1.0],
    logging_steps=5,
    log_completions=True,
    save_steps=a.save_steps,
    save_total_limit=2,
    bf16=dtype == torch.bfloat16,
    fp16=dtype == torch.float16,
    gradient_checkpointing=torch.cuda.is_available(),
    use_vllm=a.use_vllm,
    **({"vllm_mode": "colocate", "vllm_gpu_memory_utilization": 0.35} if a.use_vllm else {}),
    report_to=a.report_to,
    seed=42,
)
trainer = GRPOTrainer(model=model, reward_funcs=[correctness_reward, format_reward], args=cfg,
                      train_dataset=ds, processing_class=tok, peft_config=peft_config)
# Si Colab se desconectó a mitad, continuamos desde el último punto de control guardado
import glob, os
ckpts = sorted(glob.glob(os.path.join(a.out, "checkpoint-*")), key=lambda d: int(d.rsplit("-", 1)[1]))
if ckpts:
    print("Continuando desde", ckpts[-1])
trainer.train(resume_from_checkpoint=ckpts[-1] if ckpts else None)
trainer.save_model(a.out)
tok.save_pretrained(a.out)
print("Adaptador guardado en", a.out)
