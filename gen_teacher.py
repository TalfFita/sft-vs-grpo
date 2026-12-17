"""Paso 5a: genera las trazas de razonamiento para el SFT con un modelo profesor más grande.

Para cada problema de entrenamiento, el profesor genera varias respuestas y nos quedamos con
la primera que el corrector da por buena (rejection sampling). Los problemas que el profesor
no resuelve se descartan.

Uso:  python gen_teacher.py --data data/train.jsonl --out data/sft.jsonl --teacher Qwen/Qwen3-4B
Necesita GPU (usa vLLM). Qwen3-4B cabe en la T4 de Colab; con L4/A100 se puede usar Qwen/Qwen3-8B.
"""
import argparse
import re

from vllm import LLM, SamplingParams

from common import extract_answer, is_correct, make_prompt, read_jsonl, write_jsonl

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/train.jsonl")
p.add_argument("--out", default="data/sft.jsonl")
p.add_argument("--teacher", default="Qwen/Qwen3-4B")
p.add_argument("--n", type=int, default=2, help="intentos del profesor por problema")
p.add_argument("--limit", type=int, default=1200, help="problemas de train que se pasan al profesor (basta con ~1000 trazas)")
p.add_argument("--thinking", action="store_true", help="modo thinking de Qwen3: trazas mucho más largas y lentas")
p.add_argument("--max_tokens", type=int, default=1024)
p.add_argument("--max_think_chars", type=int, default=4000,
               help="descarta trazas más largas: un modelo de 0.5B no aprende bien de trazas enormes")
a = p.parse_args()

rows = read_jsonl(a.data)[: a.limit]
llm = LLM(model=a.teacher, dtype="auto", max_model_len=2048, gpu_memory_utilization=0.9)
sp = SamplingParams(n=a.n, temperature=0.7, top_p=0.95, max_tokens=a.max_tokens)
# Sin modo thinking, Qwen3 sigue el system prompt y razona dentro de <think>...</think> con trazas
# cortas (cientos de tokens). Es mucho más rápido y además más fácil de imitar para un modelo de 0.5B.
outs = llm.chat([r["prompt"] for r in rows], sp, use_tqdm=True,
               chat_template_kwargs={"enable_thinking": a.thinking})


def normalize(text):
    """Convierte la salida del profesor a nuestro formato <think>...</think><answer>...</answer>."""
    if "</think>" in text:
        think, after = text.split("</think>", 1)
        think = think.replace("<think>", "").strip()
    else:
        think, after = "", text
    ans = extract_answer(after)
    if ans is None:  # el profesor no usó la etiqueta: tomamos la última línea no vacía
        lines = [l for l in after.strip().splitlines() if l.strip()]
        ans = re.sub(r"^\**(respuesta( final)?|final answer)\**\s*:?\s*", "", lines[-1], flags=re.I).strip() if lines else ""
    if not think:
        think = after.split("<answer>")[0].strip()
    return f"<think>\n{think}\n</think>\n<answer>{ans}</answer>", think


kept = []
for r, o in zip(rows, outs):
    for c in o.outputs:
        target, think = normalize(c.text)
        if think and len(think) <= a.max_think_chars and is_correct(target, r["task"], r["entry"]):
            kept.append({
                "prompt": r["prompt"],
                "completion": [{"role": "assistant", "content": target}],
                "task": r["task"], "entry": r["entry"],
            })
            break

write_jsonl(a.out, kept)
print(f"Trazas válidas: {len(kept)} de {len(rows)} problemas ({100*len(kept)/len(rows):.1f} %)")
