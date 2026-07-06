"""Genera la figura de tasas de acierto (precision/recall/F1) por intent.
Datos reales tomados de results_holdout/intent_report.json (holdout final, Fase 2).
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("../results_holdout/intent_report.json", encoding="utf-8") as f:
    data = json.load(f)

exclude = {"accuracy", "macro avg", "weighted avg", "micro avg"}
intents = sorted(k for k in data if k not in exclude)

precision = [data[i]["precision"] for i in intents]
recall = [data[i]["recall"] for i in intents]
f1 = [data[i]["f1-score"] for i in intents]

y = range(len(intents))
height = 0.25

fig, ax = plt.subplots(figsize=(9, 7))
ax.barh([i + height for i in y], precision, height, label="Precision", color="#3B82F6")
ax.barh([i for i in y], recall, height, label="Recall", color="#F59E0B")
ax.barh([i - height for i in y], f1, height, label="F1-score", color="#10B981")

ax.set_yticks(list(y))
ax.set_yticklabels(intents, fontsize=8)
ax.set_xlabel("Puntuacion")
ax.set_xlim(0, 1.05)
ax.set_title("Tasas de acierto por intent (holdout real, n=86)")
ax.legend(loc="lower right")
ax.grid(axis="x", linestyle="--", alpha=0.4)
ax.invert_yaxis()

fig.tight_layout()
fig.savefig("tasas_por_intent.png", dpi=200)
print("OK: tasas_por_intent.png")
