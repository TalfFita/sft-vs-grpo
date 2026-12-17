"""Paso 3 del plan: genera todos los conjuntos de datos con semillas fijas.

Uso:  python make_data.py --out data --train_per_task 2000 --test_per_task 200
Salida (JSONL): train.jsonl, test_id.jsonl, test_hard.jsonl, test_transfer.jsonl
Las semillas de train y test son distintas, así que los problemas de test no se han visto al entrenar.
"""
import argparse
import os
import random

from common import TASKS, TRANSFER_TASK, generate, write_jsonl

p = argparse.ArgumentParser()
p.add_argument("--out", default="data")
p.add_argument("--train_per_task", type=int, default=2000)
p.add_argument("--test_per_task", type=int, default=200)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

train, test_id, test_hard = [], [], []
for i, (task, lv) in enumerate(TASKS.items()):
    train += generate(task, lv["id"], a.train_per_task, seed=1_000_000 + 100_000 * i)
    test_id += generate(task, lv["id"], a.test_per_task, seed=2_000_000 + 100_000 * i)
    test_hard += generate(task, lv["hard"], a.test_per_task, seed=3_000_000 + 100_000 * i)
test_transfer = generate(TRANSFER_TASK[0], TRANSFER_TASK[1], a.test_per_task, seed=4_000_000)

# Reasoning Gym usa la semilla seed + índice para cada problema, así que las semillas
# de cada conjunto están muy separadas para que no se solapen. Por si acaso, quitamos duplicados.
seen = {r["question"] for r in train}
test_id = [r for r in test_id if r["question"] not in seen]
test_hard = [r for r in test_hard if r["question"] not in seen]

random.Random(0).shuffle(train)
for name, rows in [("train", train), ("test_id", test_id), ("test_hard", test_hard), ("test_transfer", test_transfer)]:
    write_jsonl(os.path.join(a.out, f"{name}.jsonl"), rows)
    print(f"{name}: {len(rows)} problemas")
