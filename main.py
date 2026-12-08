import csv
import math
import random

from core import Tensor
from nn import MLP, BCELoss
from optim import SGD
from viz import draw_graph


def load_iris_csv(path, train_ratio=0.8):
    with open(path) as f:
        reader = csv.reader(f)
        next(reader)
        rows = [[float(v) for v in row] for row in reader]

    random.shuffle(rows)
    split = int(len(rows) * train_ratio)
    train_rows, val_rows = rows[:split], rows[split:]

    n_features = len(rows[0]) - 1
    means = [sum(r[i] for r in train_rows) / len(train_rows) for i in range(n_features)]
    stds = [
        math.sqrt(sum((r[i] - means[i]) ** 2 for r in train_rows) / len(train_rows))
        or 1.0
        for i in range(n_features)
    ]

    def to_tensors(split_rows):
        xs = [
            [Tensor((r[i] - means[i]) / stds[i]) for i in range(n_features)]
            for r in split_rows
        ]
        ys = [r[-1] for r in split_rows]
        return xs, ys

    return to_tensors(train_rows), to_tensors(val_rows)


def accuracy(preds, targets):
    correct = sum((p.data >= 0.5) == bool(y) for p, y in zip(preds, targets))
    return 100.0 * correct / len(targets)


if __name__ == "__main__":
    random.seed(42)

    (train_xs, train_ys), (val_xs, val_ys) = load_iris_csv("data/iris_binary.csv")

    model = MLP(4, [6, 3, 1], activation="tanh", out_activation="sigmoid")
    draw_graph(model, train_xs[0], "graph_before.html")

    loss_fn = BCELoss()
    optimizer = SGD(model.parameters(), lr=0.2)

    for epoch in range(1, 501):
        preds = [model(x) for x in train_xs]
        loss = loss_fn(preds, train_ys)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 25 == 0:
            val_preds = [model(x) for x in val_xs]
            train_acc = accuracy(preds, train_ys)
            val_acc = accuracy(val_preds, val_ys)
            print(
                f"Epoch {epoch:3d} | Loss: {loss.data:.4f} | "
                f"Train Acc: {train_acc:5.1f}% | Val Acc: {val_acc:5.1f}%"
            )

    model.save("model.json")

    # Inference test
    print()
    loaded_model = MLP(4, [6, 3, 1], activation="tanh", out_activation="sigmoid")
    loaded_model.load("model.json")
    final_preds = [loaded_model(x) for x in val_xs]
    print(f"Reloaded model.json -> Val Acc: {accuracy(final_preds, val_ys):.1f}%")
    print("First 5 unseen validation predictions:")
    for i in range(5):
        prob = final_preds[i].data
        pred = 1 if prob >= 0.5 else 0
        true = int(val_ys[i])
        print(f"  Sample {i + 1}: prob={prob:.4f} | pred={pred} | true={true}")

    draw_graph(loaded_model, val_xs[0], "graph_after.html")
    print("\nSaved graph_before.html and graph_after.html")
