# SFT frente a GRPO para razonamiento lógico: código del experimento

Comparamos cuatro variantes de un mismo modelo (Qwen2.5-0.5B y 1.5B Instruct):
**base** (sin entrenar), **SFT** (imita trazas de un profesor), **GRPO** (refuerzo con recompensas
verificables) e **híbrido** (SFT y después GRPO). Las tareas son Countdown y caballeros y escuderos
de Reasoning Gym. Se evalúan en tres escenarios: misma dificultad, más difícil y otra tarea (zebra puzzles).

## Cómo ejecutarlo

1. Sube `codigo.zip` a tu Google Drive, en la carpeta `MyDrive/sft-vs-grpo`.
2. Abre `experimento.ipynb` en Google Colab (Archivo → Subir cuaderno) y activa la GPU.
3. Ejecuta las celdas en orden. Cada sección explica qué hace y cuánto tarda.
4. Repite las secciones 3 a 7 con `SIZE = '1.5b'`.

## Archivos

| Archivo | Paso del plan | Qué hace |
|---|---|---|
| `common.py` | — | Tareas, prompt, corrector, recompensas, pass@k y configuración LoRA compartida |
| `make_data.py` | 3 | Genera los puzzles de entrenamiento y test con semillas fijas |
| `gen_teacher.py` | 5 | El modelo profesor escribe trazas; se guardan solo las correctas |
| `train_sft.py` | 5 | Entrena el adaptador LoRA por imitación |
| `train_grpo.py` | 6 y 7 | Entrena con GRPO; con `--init_adapter` entrena el híbrido |
| `evaluate.py` | 4 y 8 | Precisión, pass@k, longitud y formato en los tres escenarios |
| `plots.py` | 8 | Tabla `resultados.csv` y las tres gráficas del trabajo |

## Qué está probado y qué no

- Probado: generación de datos, corrector y recompensas, pass@k, y los entrenamientos SFT, GRPO e
  híbrido de principio a fin con un modelo diminuto en CPU (TRL 1.20, PEFT 0.22, transformers 5.27).
- La lógica de `evaluate.py` y `plots.py` está probada con un generador simulado. La parte de vLLM
  (`gen_teacher.py`, `evaluate.py` y la opción `--use_vllm`) solo se puede probar con GPU: se ejecuta
  por primera vez en Colab.
- Si Colab instala versiones distintas y algo falla, copiad el error: suele ser un parámetro que ha
  cambiado de nombre entre versiones.

## Decisiones de diseño (para la memoria)

- **Misma configuración LoRA** (r = 16, α = 32, todas las capas lineales) en los tres métodos.
- **Recompensa binaria verificable** (+1 si es correcta) más +0,2 por formato. En una simulación previa
  con un modelo de juguete, las recompensas parciales («casi llega») hacían que el modelo se atascara.
- **pass@k** con el estimador sin sesgo de Chen et al. (2021), para contrastar la tesis de Yue et al. (2025).
- **Trazas del profesor filtradas** por el corrector (*rejection sampling*) y limitadas a 4.000 caracteres
  de razonamiento, porque un modelo de 0.5B aprende mal de trazas muy largas.
