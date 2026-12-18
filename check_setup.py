"""Comprueba que todo está listo antes de entrenar: GPU, librerías, código, datos, trazas del profesor y adaptador SFT.

Uso (desde la carpeta del proyecto, con el entorno activado):
    python check_setup.py            # comprueba la ronda de 0.5B
    python check_setup.py --size 1.5b
Cada línea sale con OK, AVISO o ERROR. Si al final no hay ningún ERROR, puedes lanzar el entrenamiento.
"""
import argparse
import importlib
import json
import os
import sys

p = argparse.ArgumentParser()
p.add_argument("--size", default="0.5b")
p.add_argument("--data_dir", default="data")
a = p.parse_args()

errores = 0


def ok(msg):
    print(f"  OK     {msg}")


def aviso(msg):
    print(f"  AVISO  {msg}")


def error(msg):
    global errores
    errores += 1
    print(f"  ERROR  {msg}")


# ---------------------------------------------------------------------------
print("\n1. Carpeta")
if not os.path.exists("common.py"):
    error(f"No estás en la carpeta del proyecto (estás en {os.getcwd()}). Haz: cd ~/sft-vs-grpo")
    sys.exit(1)
ok(os.getcwd())

# ---------------------------------------------------------------------------
print("\n2. Librerías")
ESPERADAS = {"trl": "1.20.0", "peft": "0.22.0", "reasoning_gym": None, "torch": None,
             "transformers": None, "datasets": None, "accelerate": None, "vllm": None}
for mod, version in ESPERADAS.items():
    try:
        m = importlib.import_module(mod)
        v = getattr(m, "__version__", "?")
        if version and v != version:
            error(f"{mod} {v} (debe ser {version}): pip install {mod}=={version}")
        else:
            ok(f"{mod} {v}")
    except Exception as e:  # noqa: BLE001
        error(f"{mod} no se puede importar ({type(e).__name__}: {str(e)[:80]})")

# ---------------------------------------------------------------------------
print("\n3. GPU")
try:
    import torch
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        cap = torch.cuda.get_device_capability(0)
        ok(f"{props.name}, {props.total_memory / 2**30:.1f} GB, capability {cap[0]}.{cap[1]}")
        if cap[0] >= 8:
            ok("bf16 disponible (entrenará en bf16)")
        else:
            aviso("sin bf16: entrenará en float32, más lento")
    else:
        error("PyTorch no ve la GPU. Prueba nvidia-smi; si funciona, reinstala torch con CUDA (pip install vllm lo trae)")
except Exception as e:  # noqa: BLE001
    error(f"no se pudo comprobar la GPU: {e}")

# ---------------------------------------------------------------------------
print("\n4. Código (versión con los últimos arreglos)")
try:
    from common import extract_answer, is_correct, read_jsonl, TASKS, TRANSFER_TASK, generate
    if extract_answer("el razonamiento...\n42") == "42":
        ok("common.py: corrige respuestas sin etiquetas <answer>")
    else:
        error("common.py es la versión antigua (recompensa siempre 0 en el GRPO). Haz git pull")
except Exception as e:  # noqa: BLE001
    error(f"common.py no carga: {e}")
    sys.exit(1)
if "resume_from_checkpoint" in open("train_grpo.py", encoding="utf-8").read():
    ok("train_grpo.py: reanuda desde el último punto guardado")
else:
    error("train_grpo.py es la versión antigua (no reanuda). Haz git pull")

# ---------------------------------------------------------------------------
print("\n5. Datos de Reasoning Gym")
d = a.data_dir
ESPERADOS = {"train": 4000, "test_id": 400, "test_hard": 400, "test_transfer": 200}
datos = {}
for name, n in ESPERADOS.items():
    path = os.path.join(d, f"{name}.jsonl")
    if not os.path.exists(path):
        error(f"falta {path}")
        continue
    datos[name] = read_jsonl(path)
    got = len(datos[name])
    (ok if got >= n * 0.95 else error)(f"{name}.jsonl: {got} problemas (esperados unos {n})")

if "train" in datos:
    train_q = {r["question"] for r in datos["train"]}
    for name in ("test_id", "test_hard"):
        if name in datos:
            rep = sum(r["question"] in train_q for r in datos[name])
            (ok if rep == 0 else error)(f"{name}: {rep} problemas repetidos con train")

# Los datos se generan con semillas fijas: si regenero el primer problema de test_transfer
# y coincide, los datos son los de la versión buena (semillas separadas).
if "test_transfer" in datos:
    ref = generate(TRANSFER_TASK[0], TRANSFER_TASK[1], 1, seed=4_000_000)[0]["question"]
    if datos["test_transfer"][0]["question"] == ref:
        ok("semillas correctas (datos generados con la versión buena de make_data.py)")
    else:
        error("los datos son de la versión antigua (semillas solapadas). Usa la carpeta data de Drive")

# ---------------------------------------------------------------------------
print("\n6. Trazas del profesor (data/sft.jsonl)")
path = os.path.join(d, "sft.jsonl")
if not os.path.exists(path):
    error(f"falta {path}: sin él no se puede entrenar el SFT (cópialo de Drive)")
else:
    sft = read_jsonl(path)
    (ok if len(sft) >= 500 else aviso)(f"{len(sft)} trazas")
    campos = {"prompt", "completion", "task", "entry"}
    malos = [i for i, r in enumerate(sft) if not campos <= r.keys()]
    (ok if not malos else error)(f"campos prompt/completion/task/entry {'en todas' if not malos else f'faltan en {len(malos)}'}")
    correctas = sum(is_correct(r["completion"][-1]["content"], r["task"], r["entry"]) for r in sft)
    (ok if correctas == len(sft) else error)(f"{correctas}/{len(sft)} trazas con respuesta correcta (el corrector las revisa de nuevo)")
    if "train" in datos:
        fuera = sum(r["prompt"][-1]["content"] not in train_q for r in sft)
        (ok if fuera == 0 else error)(f"{'todas las trazas' if fuera == 0 else f'{fuera} trazas no'} salen de train.jsonl")
    if "test_id" in datos:
        test_q = {r["question"] for k in ("test_id", "test_hard", "test_transfer") for r in datos.get(k, [])}
        fuga = sum(r["prompt"][-1]["content"] in test_q for r in sft)
        (ok if fuga == 0 else error)(f"{fuga} trazas con problemas de test (debe ser 0)")
    por_tarea = {}
    for r in sft:
        por_tarea[r["task"]] = por_tarea.get(r["task"], 0) + 1
    ok(f"reparto por tarea: {por_tarea}")
    print("\n  Ejemplo de traza (la primera):")
    print("  " + sft[0]["completion"][-1]["content"][:500].replace("\n", "\n  "))

# ---------------------------------------------------------------------------
print(f"\n7. Adaptador SFT (runs/sft-{a.size})")
run = os.path.join("runs", f"sft-{a.size}")
if not os.path.isdir(run):
    error(f"falta la carpeta {run} (cópiala de Drive)")
else:
    for f in ("adapter_config.json", "adapter_model.safetensors"):
        (ok if os.path.exists(os.path.join(run, f)) else error)(f"{f}")
    cfg_path = os.path.join(run, "adapter_config.json")
    if os.path.exists(cfg_path):
        base = json.load(open(cfg_path))["base_model_name_or_path"]
        (ok if a.size.lower() in base.lower() else error)(f"modelo base del adaptador: {base}")

# ---------------------------------------------------------------------------
print("\n" + ("TODO LISTO: puedes entrenar." if errores == 0 else f"{errores} ERROR(ES): arréglalos antes de entrenar."))
