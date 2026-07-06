"""Extrae las curvas de entrenamiento por epoca (loss e intent-accuracy) desde los
logs reales de TensorBoard generados por DIETClassifier (.tensorboard_logs/diet/)
y las grafica train vs. validation. Tambien exporta los datos crudos a CSV.
"""
import csv
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator

BASE = ".tensorboard_logs/diet"


def load_tag(run_dir: str, tag: str):
    ea = event_accumulator.EventAccumulator(run_dir, size_guidance={"tensors": 0})
    ea.Reload()
    events = ea.Tensors(tag)
    steps = [e.step for e in events]
    values = [tf.make_ndarray(e.tensor_proto).item() for e in events]
    return steps, values


def main():
    metrics = {
        "epoch_t_loss": ("Perdida total (t_loss)", "loss"),
        "epoch_i_acc": ("Precision de intent (i_acc)", "accuracy"),
    }

    csv_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, (tag, (title, _)) in zip(axes, metrics.items()):
        train_steps, train_vals = load_tag(f"{BASE}/train", tag)
        val_steps, val_vals = load_tag(f"{BASE}/validation", tag)

        ax.plot(train_steps, train_vals, marker="o", label="Entrenamiento", color="#3B82F6")
        ax.plot(val_steps, val_vals, marker="s", label="Validacion", color="#EF4444")
        ax.set_xlabel("Epoca")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(linestyle="--", alpha=0.4)
        ax.legend()

        if tag == "epoch_t_loss":
            for s, v in zip(train_steps, train_vals):
                csv_rows.append({"epoch": s, "train_loss": v})
            val_map = dict(zip(val_steps, val_vals))
            for row in csv_rows:
                row["val_loss"] = val_map.get(row["epoch"])
        else:
            train_map = dict(zip(train_steps, train_vals))
            val_map = dict(zip(val_steps, val_vals))
            for row in csv_rows:
                row["train_i_acc"] = train_map.get(row["epoch"])
                row["val_i_acc"] = val_map.get(row["epoch"])

    fig.suptitle("Evolucion del entrenamiento del clasificador de intents (DIETClassifier) por epoca")
    fig.tight_layout()
    fig.savefig("curvas_entrenamiento_epoca.png", dpi=200)
    print("OK: curvas_entrenamiento_epoca.png")

    with open("curvas_entrenamiento_epoca.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "train_i_acc", "val_i_acc"])
        writer.writeheader()
        for row in csv_rows:
            writer.writerow(row)
    print("OK: curvas_entrenamiento_epoca.csv")
    print(f"Total puntos de epoca registrados: {len(csv_rows)}")


if __name__ == "__main__":
    main()
