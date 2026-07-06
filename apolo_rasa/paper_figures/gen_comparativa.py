"""Genera la figura de comparativa de metricas (accuracy/F1) entre iteraciones de
evaluacion del modelo NLU. Datos reales tomados de EVALUACION.md (no simulados).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Datos reales documentados en EVALUACION.md
labels = [
    "Original\n(cross-val)",
    "Holdout v1\n(sin semilla)",
    "Holdout v2\n(regex fix)",
    "Holdout v3\n(cierre Fase 2)",
]
accuracy = [0.8045, 0.7317, 0.7674, 0.7907]
f1_macro = [0.8213, 0.7255, 0.7639, 0.7938]

x = range(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(8, 5))
bars1 = ax.bar([i - width/2 for i in x], accuracy, width, label="Accuracy", color="#3B82F6")
bars2 = ax.bar([i + width/2 for i in x], f1_macro, width, label="F1 macro", color="#10B981")

ax.set_ylabel("Puntuacion")
ax.set_title("Evolucion de metricas del clasificador de intents (NLU)")
ax.set_xticks(list(x))
ax.set_xticklabels(labels)
ax.set_ylim(0, 1.0)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)

for bars in (bars1, bars2):
    for b in bars:
        h = b.get_height()
        ax.annotate(f"{h:.2f}", xy=(b.get_x() + b.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)

fig.tight_layout()
fig.savefig("comparativa_metricas.png", dpi=200)
print("OK: comparativa_metricas.png")
