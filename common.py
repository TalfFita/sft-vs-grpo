"""Piezas compartidas por todos los scripts: tareas, prompt, extracción de respuesta y recompensas.

Todas las recompensas son verificables: las calcula el corrector de Reasoning Gym,
no un modelo. Así el GRPO entrena con RLVR (Reinforcement Learning with Verifiable Rewards).
"""
import json
import math
import re

import reasoning_gym as rg

# ---------------------------------------------------------------------------
# Tareas y niveles de dificultad
# ---------------------------------------------------------------------------
# "id"       = misma distribución que el entrenamiento
# "hard"     = misma tarea, más difícil (generalización en dificultad)
# "transfer" = tarea que el modelo no ha visto (generalización a otra tarea)
TASKS = {
    "countdown": {
        "id": dict(min_numbers=4, max_numbers=4, min_target=100, max_target=500),
        "hard": dict(min_numbers=5, max_numbers=6, min_target=300, max_target=999),
    },
    "knights_knaves": {
        "id": dict(n_people=2, depth_constraint=2, width_constraint=2),
        "hard": dict(n_people=4, depth_constraint=2, width_constraint=2),
    },
}
TRANSFER_TASK = ("zebra_puzzles", dict(num_people=3, num_characteristics=3))

SYSTEM_PROMPT = (
    "Eres un asistente que resuelve problemas de razonamiento. "
    "Primero piensa paso a paso dentro de <think> ... </think>. "
    "Después escribe solo la respuesta final dentro de <answer> ... </answer>."
)


def make_prompt(question: str):
    """Prompt en formato conversacional (lista de mensajes), como lo esperan TRL y vLLM."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def generate(task: str, level_cfg: dict, size: int, seed: int):
    """Genera problemas con Reasoning Gym. Cada fila guarda la entrada completa para poder corregirla."""
    # Pedimos el doble y saltamos los problemas que Reasoning Gym no consigue generar
    # (en Countdown difícil a veces no encuentra una expresión válida y lanza ValueError).
    ds = rg.create_dataset(task, size=2 * size, seed=seed, **level_cfg)
    rows = []
    for i in range(2 * size):
        if len(rows) == size:
            break
        try:
            x = ds[i]
        except ValueError:
            continue
        rows.append({
            "task": task,
            "question": x["question"],
            "answer": x["answer"],
            "entry": json.dumps(x, default=str),  # el corrector necesita la entrada original
            "prompt": make_prompt(x["question"]),
        })
    return rows


# ---------------------------------------------------------------------------
# Extracción de la respuesta y corrección
# ---------------------------------------------------------------------------
THINK_ANSWER_RE = re.compile(r"^\s*<think>.*?</think>\s*<answer>.*?</answer>\s*$", re.S)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S)


def completion_text(c):
    """TRL pasa las respuestas como texto o como lista de mensajes; devolvemos siempre texto."""
    if isinstance(c, list):
        return c[-1]["content"] if c else ""
    return c


def extract_answer(text: str):
    m = ANSWER_RE.findall(text)
    return m[-1].strip() if m else None


def is_well_formatted(text: str) -> bool:
    return bool(THINK_ANSWER_RE.match(text))


def is_correct(text: str, task: str, entry_json: str) -> bool:
    """Correcto solo si el corrector de Reasoning Gym da la puntuación máxima (1.0)."""
    ans = extract_answer(text)
    if ans is None:
        return False
    entry = json.loads(entry_json)
    try:
        return rg.get_score_answer_fn(task)(ans, entry) >= 1.0
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Funciones de recompensa para GRPOTrainer
# Firma de TRL: f(completions, **kwargs) -> list[float]; las columnas del dataset
# (task, entry...) llegan en kwargs como listas paralelas a completions.
# ---------------------------------------------------------------------------
def correctness_reward(completions, task, entry, **kwargs):
    """+1 si la respuesta final es correcta, 0 si no."""
    return [1.0 if is_correct(completion_text(c), t, e) else 0.0
            for c, t, e in zip(completions, task, entry)]


def format_reward(completions, **kwargs):
    """+0.2 si respeta el formato <think>...</think><answer>...</answer>."""
    return [0.2 if is_well_formatted(completion_text(c)) else 0.0 for c in completions]


# ---------------------------------------------------------------------------
# Métrica pass@k (estimador sin sesgo de Chen et al., 2021)
# ---------------------------------------------------------------------------
def pass_at_k(n: int, c: int, k: int) -> float:
    """Probabilidad de que al menos 1 de k muestras sea correcta, dadas n muestras con c correctas."""
    if n - c < k:
        return 1.0
    return 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# Configuración LoRA común a SFT, GRPO e híbrido (misma configuración = comparación justa)
LORA_KW = dict(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")


def train_dtype():
    """bf16 en GPUs que lo soportan (L4, A100); fp16 en la T4 de Colab gratuito."""
    import torch
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16 if torch.cuda.is_available() else torch.float32
