"""Paso 4 y siguientes: evalúa un modelo (base o base + adaptador) en los cuatro conjuntos de test.

Uso:
  Base:  python evaluate.py --model Qwen/Qwen2.5-0.5B-Instruct --name base-0.5b
  LoRA:  python evaluate.py --model Qwen/Qwen2.5-0.5B-Instruct --adapter runs/grpo-0.5b --name grpo-0.5b

Para cada problema calcula:
  - respuesta con decodificación voraz (temperatura 0) -> precisión pass@1 "determinista"
  - --n respuestas muestreadas (temperatura 0.8) -> pass@k para k = 1, 4, 8, 16
  - longitud de la traza en tokens y si respeta el formato
Guarda results/<name>/detalle.jsonl (todas las respuestas, útil para el análisis cualitativo y la demo)
y results/<name>/resumen.json (las métricas agregadas).
"""
import argparse
import json
import os
from collections import defaultdict

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from common import LORA_KW, is_correct, is_well_formatted, pass_at_k, read_jsonl, write_jsonl

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
p.add_argument("--adapter", default=None)
p.add_argument("--name", required=True)
p.add_argument("--data_dir", default="data")
p.add_argument("--splits", default="test_id,test_hard,test_transfer")
p.add_argument("--n", type=int, default=16)
p.add_argument("--max_tokens", type=int, default=1024)
p.add_argument("--out", default="results")
p.add_argument("--gpu_mem", type=float, default=0.85, help="fracción de la VRAM para vLLM (0.7 en un portátil de 8 GB)")
a = p.parse_args()

llm = LLM(model=a.model, dtype="auto", max_model_len=2048, gpu_memory_utilization=a.gpu_mem,
          enable_lora=bool(a.adapter), max_lora_rank=LORA_KW["r"], seed=0)
lora = LoRARequest(a.name, 1, a.adapter) if a.adapter else None
greedy = SamplingParams(temperature=0.0, max_tokens=a.max_tokens)
sampled = SamplingParams(n=a.n, temperature=0.8, top_p=0.95, max_tokens=a.max_tokens, seed=0)
KS = [k for k in (1, 4, 8, 16) if k <= a.n]

detail, groups = [], defaultdict(list)
for split in a.splits.split(","):
    rows = read_jsonl(os.path.join(a.data_dir, f"{split}.jsonl"))
    prompts = [r["prompt"] for r in rows]
    g_out = llm.chat(prompts, greedy, lora_request=lora, use_tqdm=True)
    s_out = llm.chat(prompts, sampled, lora_request=lora, use_tqdm=True)
    for r, g, s in zip(rows, g_out, s_out):
        gt = g.outputs[0].text
        c = sum(is_correct(o.text, r["task"], r["entry"]) for o in s.outputs)
        rec = {
            "split": split, "task": r["task"], "question": r["question"], "answer": r["answer"],
            "greedy_text": gt,
            "greedy_correct": is_correct(gt, r["task"], r["entry"]),
            "greedy_format": is_well_formatted(gt),
            "greedy_tokens": len(g.outputs[0].token_ids),
            "n": len(s.outputs), "c": c,
            "mean_tokens": sum(len(o.token_ids) for o in s.outputs) / len(s.outputs),
        }
        detail.append(rec)
        groups[(split, r["task"])].append(rec)
        groups[(split, "todas")].append(rec)

summary = []
for (split, task), recs in sorted(groups.items()):
    m = len(recs)
    row = {
        "modelo": a.name, "split": split, "tarea": task, "problemas": m,
        "precision_voraz": sum(r["greedy_correct"] for r in recs) / m,
        "formato_correcto": sum(r["greedy_format"] for r in recs) / m,
        "tokens_medios": sum(r["mean_tokens"] for r in recs) / m,
    }
    for k in KS:
        row[f"pass@{k}"] = sum(pass_at_k(r["n"], r["c"], k) for r in recs) / m
    summary.append(row)

os.makedirs(os.path.join(a.out, a.name), exist_ok=True)
write_jsonl(os.path.join(a.out, a.name, "detalle.jsonl"), detail)
with open(os.path.join(a.out, a.name, "resumen.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)
for r in summary:
    if r["tarea"] == "todas":
        print(f"{r['split']:14s} voraz {r['precision_voraz']:.3f}  " +
              "  ".join(f"pass@{k} {r[f'pass@{k}']:.3f}" for k in KS) + f"  tokens {r['tokens_medios']:.0f}")
