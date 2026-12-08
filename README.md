<p align="center">
  <img src="assets/banner.png" alt="khudrograd banner" width="100%" />
</p>

**khudrograd** (*khudro* = tiny in Bengali) is a PyTorch-style autograd engine and neural network library written in pure Python with zero dependencies. Every gradient, computation graph and weight update is exposed in plain sight - built to demystify how deep learning actually works under the hood.

### Minimal Example (XOR)

```python
from core import Tensor
from nn import MLP, BCELoss
from optim import SGD
from viz import draw_graph  # optional

xs = [[Tensor(0), Tensor(0)], [Tensor(0), Tensor(1)], [Tensor(1), Tensor(0)], [Tensor(1), Tensor(1)]]
ys = [0.0, 1.0, 1.0, 0.0]

model = MLP(2, [4, 1], activation="tanh", out_activation="sigmoid")
draw_graph(model, xs[0], "graph_before.html")  # optional: graph before training

loss_fn = BCELoss()
optimizer = SGD(model.parameters(), lr=0.8)

for _ in range(400):
    loss = loss_fn([model(x) for x in xs], ys)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print([round(model(x).data, 2) for x in xs])  # [0.0, 0.99, 0.99, 0.01]
draw_graph(model, xs[0], "graph_after.html")  # optional: graph after training
```

To run the full Iris binary classifier demo (train, validate, save/reload weights & export before/after graphs):

```bash
uv run main.py          # full training + graph_before.html & graph_after.html
uv run main.py --graph  # export graph_before.html only (skip training)
```

<p align="center">
  <img src="assets/graph_preview.png" alt="khudrograd computation graph" width="100%" />
</p>
