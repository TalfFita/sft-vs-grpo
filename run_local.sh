#!/usr/bin/env bash
# Ronda completa en el portátil: evalúa el modelo base, entrena GRPO e híbrido y evalúa los tres modelos entrenados.
# Uso (desde ~/sft-vs-grpo, con el entorno activado y dentro de tmux):   bash run_local.sh
# Opcional: bash run_local.sh 1.5b   (por defecto 0.5b)
# Si se corta, vuelve a lanzarlo: lo que ya está hecho se salta y el GRPO continúa desde su último punto guardado.
set -euo pipefail
SIZE="${1:-0.5b}"
case "$SIZE" in
  0.5b) MODEL="Qwen/Qwen2.5-0.5B-Instruct" ;;
  1.5b) MODEL="Qwen/Qwen2.5-1.5B-Instruct" ;;
  *) echo "Tamaño desconocido: $SIZE"; exit 1 ;;
esac
GPU_MEM=0.7                    # parte de la VRAM para vLLM; Windows usa algo de la GPU para la pantalla
GRPO_EXTRA=""                  # si sale "CUDA out of memory": GRPO_EXTRA="--num_generations 4 --max_completion_length 512"
mkdir -p logs

evalua () {   # $1 = nombre, $2 = adaptador (vacío para el base)
  if [ -f "results/$1/resumen.json" ]; then echo ">> $1 ya evaluado, lo salto"; return; fi
  echo ">> Evaluando $1  ($(date +%H:%M))"
  python evaluate.py --model "$MODEL" ${2:+--adapter "$2"} --name "$1" --gpu_mem $GPU_MEM 2>&1 | tee "logs/eval-$1.log"
}
entrena () {  # $1 = carpeta de salida, $2 = adaptador inicial (vacío para GRPO puro)
  if [ -f "$1/adapter_model.safetensors" ]; then echo ">> $1 ya entrenado, lo salto"; return; fi
  echo ">> Entrenando $1  ($(date +%H:%M))"
  python train_grpo.py --model "$MODEL" ${2:+--init_adapter "$2"} --out "$1" $GRPO_EXTRA 2>&1 | tee -a "logs/$(basename "$1").log"
}

evalua "base-$SIZE"
entrena "runs/grpo-$SIZE"
entrena "runs/hybrid-$SIZE" "runs/sft-$SIZE"
for m in sft grpo hybrid; do evalua "$m-$SIZE" "runs/$m-$SIZE"; done
echo ">> TERMINADO $(date +%H:%M). Resultados en results/, modelos en runs/"
