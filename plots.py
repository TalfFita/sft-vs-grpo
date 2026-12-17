"""Paso 8: junta los resúmenes de todos los modelos en una tabla y dibuja las gráficas del trabajo.

Uso:  python plots.py --results results --out figuras
Espera nombres de modelo del tipo <método>-<tamaño>, p. ej. base-0.5b, sft-1.5b, grpo-0.5b, hybrid-1.5b.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--results", default="results")
p.add_argument("--out", default="figuras")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

rows = []
for f in glob.glob(os.path.join(a.results, "*", "resumen.json")):
    rows += json.load(open(f, encoding="utf-8"))
df = pd.DataFrame(rows)
df[["metodo", "tamano"]] = df["modelo"].str.rsplit("-", n=1, expand=True)
df.to_csv(os.path.join(a.out, "resultados.csv"), index=False)

ORDER = [m for m in ["base", "sft", "grpo", "hybrid"] if m in set(df["metodo"])]
LABEL = {"base": "Base", "sft": "SFT", "grpo": "GRPO", "hybrid": "SFT→GRPO"}
SPLIT = {"test_id": "Misma distribución", "test_hard": "Más difícil", "test_transfer": "Otra tarea"}
COL = {"base": "#9aa5ab", "sft": "#2e6f8e", "grpo": "#e3120b", "hybrid": "#7a3e9d"}
tot = df[df["tarea"] == "todas"]

# 1) Precisión por escenario, método y tamaño
sizes = sorted(tot["tamano"].unique())
fig, axes = plt.subplots(1, len(sizes), figsize=(6 * len(sizes), 4), sharey=True, squeeze=False)
for ax, size in zip(axes[0], sizes):
    d = tot[tot["tamano"] == size]
    splits = [s for s in SPLIT if s in set(d["split"])]
    w = 0.8 / len(ORDER)
    for i, m in enumerate(ORDER):
        vals = [d[(d["metodo"] == m) & (d["split"] == s)]["precision_voraz"].mean() for s in splits]
        ax.bar([j + i * w for j in range(len(splits))], vals, w, label=LABEL[m], color=COL[m])
    ax.set_xticks([j + w * (len(ORDER) - 1) / 2 for j in range(len(splits))], [SPLIT[s] for s in splits])
    ax.set_title(f"Qwen2.5-{size.upper()}")
    ax.set_ylim(0, 1)
axes[0][0].set_ylabel("Precisión (decodificación voraz)")
axes[0][-1].legend()
fig.tight_layout(); fig.savefig(os.path.join(a.out, "precision.png"), dpi=200)

# 2) Curvas pass@k (hipótesis de Yue et al.: ¿alcanza el base al GRPO con k grande?)
ks = sorted(int(c.split("@")[1]) for c in df.columns if c.startswith("pass@"))
fig, axes = plt.subplots(1, len(sizes), figsize=(6 * len(sizes), 4), sharey=True, squeeze=False)
for ax, size in zip(axes[0], sizes):
    d = tot[(tot["tamano"] == size) & (tot["split"] == "test_id")]
    for m in ORDER:
        r = d[d["metodo"] == m]
        if len(r):
            ax.plot(ks, [r[f"pass@{k}"].iloc[0] for k in ks], "o-", label=LABEL[m], color=COL[m])
    ax.set_xscale("log", base=2); ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_xlabel("k"); ax.set_title(f"pass@k, misma distribución, {size.upper()}"); ax.set_ylim(0, 1)
axes[0][0].set_ylabel("pass@k"); axes[0][-1].legend()
fig.tight_layout(); fig.savefig(os.path.join(a.out, "pass_at_k.png"), dpi=200)

# 3) Longitud media de las trazas
fig, ax = plt.subplots(figsize=(6, 4))
d = tot[tot["split"] == "test_id"].pivot_table(index="tamano", columns="metodo", values="tokens_medios")
d[[m for m in ORDER if m in d.columns]].rename(columns=LABEL).plot.bar(ax=ax, color=[COL[m] for m in ORDER if m in d.columns])
ax.set_ylabel("Tokens por respuesta"); ax.set_xlabel("Tamaño del modelo"); ax.set_title("Longitud de las trazas")
fig.tight_layout(); fig.savefig(os.path.join(a.out, "longitud.png"), dpi=200)

print(tot.pivot_table(index=["tamano", "metodo"], columns="split", values="precision_voraz").round(3))
print("Figuras guardadas en", a.out)
