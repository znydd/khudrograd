import json
import sys
import webbrowser
from pathlib import Path
from typing import Any

from core import Tensor

BOX_W = 148
BOX_H = 58
OP_R = 16
OP_GAP = 22
SLOT_W = OP_R * 2 + OP_GAP + BOX_W
COL_GAP = 64
ROW_GAP = 22
GROUP_PAD_X = 22
GROUP_PAD_TOP = 34
GROUP_PAD_BOT = 18
NEURON_GAP_Y = 36

OP_SYMBOL = {
    "Add": "+",
    "Sub": "−",
    "Neg": "−",
    "Mul": "×",
    "Div": "÷",
    "Pow": "^",
    "Tanh": "tanh",
    "Sigmoid": "σ",
    "ReLU": "relu",
    "Log": "log",
}


OP_DEFAULT_LABEL = {
    "Add": "sum",
    "Sub": "diff",
    "Neg": "negate",
    "Div": "average",
    "Log": "log",
    "Tanh": "tanh",
    "Sigmoid": "sigmoid",
    "ReLU": "relu",
    "Pow": "power",
}


def _trace_topo(root):
    topo = []
    visited = set()

    def dfs(node):
        if node not in visited:
            visited.add(node)
            for inp in node.inputs:
                dfs(inp)
            topo.append(node)

    dfs(root)
    return topo


def _assign_groups(topo, consumers, model):
    """Map every Tensor to a readable semantic group (Inputs, Layer i · Neuron j, Loss) and role."""
    in_graph = set(topo)
    group_of: dict[Any, str] = {}
    group_titles: dict[str, str] = {}
    role_labels: dict[Any, str] = {}
    param_set: set[Any] = set()
    input_set: set[Any] = set()

    if model is None or not hasattr(model, "layers"):
        return group_of, group_titles, role_labels, param_set, input_set

    input_tensors = None

    for li, layer in enumerate(model.layers, start=1):
        n_neurons = len(layer.neurons)
        is_last = li == len(model.layers)

        for ni, neuron in enumerate(layer.neurons, start=1):
            if neuron.bias not in in_graph:
                continue

            gid = f"L{li}_N{ni}"
            if is_last and n_neurons == 1:
                title = f"Layer {li} · Output Neuron"
            else:
                title = f"Layer {li} · Neuron {ni}"
            group_titles[gid] = title

            group_of[neuron.bias] = gid
            role_labels[neuron.bias] = "Bias"
            param_set.add(neuron.bias)

            cur = neuron.bias
            found_inputs = []
            for wi, w in enumerate(neuron.weights, start=1):
                if w not in in_graph:
                    continue
                group_of[w] = gid
                role_labels[w] = f"Weight {wi}"
                param_set.add(w)

                mul_nodes = [c for c in consumers.get(w, []) if c.op == "Mul"]
                matched_add = None
                matched_mul = None
                for add_c in consumers.get(cur, []):
                    if add_c.op == "Add":
                        for m in mul_nodes:
                            if m in add_c.inputs:
                                matched_add = add_c
                                matched_mul = m
                                break
                    if matched_add is not None:
                        break
                if matched_mul is not None:
                    group_of[matched_mul] = gid
                    other = [inp for inp in matched_mul.inputs if inp is not w]
                    found_inputs.append(other[0] if other else w)
                if matched_add is not None:
                    group_of[matched_add] = gid
                    role_labels[matched_add] = (
                        "weighted sum" if wi == len(neuron.weights) else "partial sum"
                    )
                    cur = matched_add

            if li == 1 and input_tensors is None and found_inputs:
                input_tensors = found_inputs

            act = getattr(neuron, "activation", None)
            if act:
                act_matches = [
                    c for c in consumers.get(cur, []) if c.op.lower() == act.lower()
                ]
                if act_matches:
                    out_node = act_matches[0]
                    group_of[out_node] = gid
                    role_labels[out_node] = (
                        "Prediction (ŷ)"
                        if (is_last and n_neurons == 1)
                        else f"Neuron {ni} out"
                    )

    if input_tensors:
        group_titles["inputs"] = "Inputs"
        for idx, t in enumerate(input_tensors, start=1):
            group_of[t] = "inputs"
            role_labels[t] = f"Input x{idx}"
            input_set.add(t)

    # Remaining nodes downstream (e.g. Loss computation)
    loss_nodes = [n for n in topo if n not in group_of]
    if loss_nodes:
        group_titles["loss"] = "Loss"
        for n in loss_nodes:
            group_of[n] = "loss"

    return group_of, group_titles, role_labels, param_set, input_set


def _build_readable_label(node, custom_labels, role_labels, label_of, is_root, kind):
    if id(node) in custom_labels:
        return custom_labels[id(node)]
    if node in role_labels:
        return role_labels[node]
    if is_root:
        return "Loss" if node.op in ("Div", "Neg", "Add") else "Output"
    if kind == "const":
        if node.data == int(node.data):
            return f"const ({int(node.data)})"
        return f"const ({node.data:.2f})"
    if not node.inputs:
        return "Input"

    op = node.op
    ins = list(node.inputs)
    if op == "Mul" and len(ins) == 2:
        a, b = ins[0], ins[1]
        la, lb = label_of.get(a, "a"), label_of.get(b, "b")

        def short_operand(s):
            if s.startswith("Input "):
                return s.replace("Input ", "")
            if s.startswith("Neuron ") and s.endswith(" out"):
                return f"N{s.split()[1]}"
            return s

        if la.startswith("Weight"):
            return f"w{la.split()[-1]} × {short_operand(lb)}"
        if lb.startswith("Weight"):
            return f"w{lb.split()[-1]} × {short_operand(la)}"
        return "product"
    return OP_DEFAULT_LABEL.get(op, op.lower() if op else "tensor")


def _layout_graph(root, model=None, labels=None):
    topo = _trace_topo(root)
    consumers = {node: [] for node in topo}
    for node in topo:
        for inp in node.inputs:
            consumers[inp].append(node)

    custom_labels = {id(t): name for t, name in (labels or {}).items()}
    group_of, group_titles, role_labels, param_set, input_set = _assign_groups(
        topo, consumers, model
    )

    # Pass 1: longest-path column depth
    col_of: dict[Any, int] = {}
    for node in topo:
        if not node.inputs:
            col_of[node] = 0
        else:
            col_of[node] = max(col_of[inp] for inp in node.inputs) + 1

    # Pass 2: place every leaf (weights, biases, constants) 1 column left of its first consumer
    for node in topo:
        if not node.inputs and consumers[node]:
            col_of[node] = max(0, min(col_of[c] for c in consumers[node]) - 1)

    # Keep true Inputs anchored at column 0
    for t in input_set:
        col_of[t] = 0

    # Assign clean readable labels in topological order
    id_map = {node: f"n{i}" for i, node in enumerate(topo)}
    kind_of: dict[Any, str] = {}
    label_of: dict[Any, str] = {}
    unnamed_input_idx = 1

    for node in topo:
        is_root = node is root
        is_param = node in param_set
        is_leaf = not node.inputs

        if is_root:
            kind = "root"
        elif is_param:
            kind = "param"
        elif node in input_set or (
            is_leaf and (id(node) in custom_labels or (not group_of and col_of[node] == 0))
        ):
            kind = "input"
        elif is_leaf:
            kind = "const"
        else:
            kind = "op"
        kind_of[node] = kind

        lbl = _build_readable_label(
            node, custom_labels, role_labels, label_of, is_root, kind
        )
        if lbl == "Input":
            lbl = f"Input x{unnamed_input_idx}"
            unnamed_input_idx += 1
        label_of[node] = lbl

    # Coordinates: if we have model neuron groups, stack each layer's neurons in non-overlapping Y bands!
    coords: dict[Any, tuple[float, float]] = {}
    group_boxes: list[dict[str, Any]] = []

    if group_of and model is not None and hasattr(model, "layers"):
        # Partition groups by "stage": inputs | layer 1 neurons | layer 2 neurons | ... | loss
        stages: list[list[str]] = []
        if "inputs" in group_titles:
            stages.append(["inputs"])
        for li, layer in enumerate(model.layers, start=1):
            layer_gids = [
                f"L{li}_N{ni}"
                for ni in range(1, len(layer.neurons) + 1)
                if f"L{li}_N{ni}" in group_titles
            ]
            if layer_gids:
                stages.append(layer_gids)
        if "loss" in group_titles:
            stages.append(["loss"])

        nodes_in_group: dict[str, list[Any]] = {gid: [] for gid in group_titles}
        for node in topo:
            gid = group_of.get(node)
            if gid in nodes_in_group:
                nodes_in_group[gid].append(node)

        # Lay out each stage in its own strictly non-overlapping horizontal X band
        stage_x = 0.0
        stage_gap_x = 76.0

        for stage_gids in stages:
            local_layouts: list[tuple[str, dict[Any, tuple[int, float]], float]] = []
            stage_min_c = min(
                col_of[n]
                for gid in stage_gids
                for n in nodes_in_group[gid]
            )
            stage_max_c = max(
                col_of[n]
                for gid in stage_gids
                for n in nodes_in_group[gid]
            )

            for gid in stage_gids:
                gnodes = nodes_in_group[gid]
                if not gnodes:
                    continue
                by_col: dict[int, list[Any]] = {}
                for n in gnodes:
                    by_col.setdefault(col_of[n], []).append(n)

                def row_sort_key(n):
                    lbl = label_of[n]
                    if lbl.startswith(("Input", "Weight")):
                        return (0, lbl)
                    if lbl == "Bias":
                        return (2, lbl)
                    return (1, lbl)

                for c_nodes in by_col.values():
                    c_nodes.sort(key=row_sort_key)

                max_col_h = max(
                    len(cn) * BOX_H + max(0, len(cn) - 1) * ROW_GAP
                    for cn in by_col.values()
                )
                local_pos: dict[Any, tuple[int, float]] = {}
                for c_idx, cn in by_col.items():
                    ch = len(cn) * BOX_H + max(0, len(cn) - 1) * ROW_GAP
                    y0 = (max_col_h - ch) / 2.0
                    for idx, n in enumerate(cn):
                        local_pos[n] = (c_idx - stage_min_c, y0 + idx * (BOX_H + ROW_GAP))

                box_h = max_col_h + GROUP_PAD_TOP + GROUP_PAD_BOT
                local_layouts.append((gid, local_pos, box_h))

            n_stage_cols = stage_max_c - stage_min_c + 1
            col_has_op = [False] * n_stage_cols
            for gid in stage_gids:
                for n in nodes_in_group[gid]:
                    if n.op:
                        col_has_op[col_of[n] - stage_min_c] = True

            local_col_x: list[float] = []
            cur_x = stage_x + GROUP_PAD_X
            for lc in range(n_stage_cols):
                if col_has_op[lc]:
                    cur_x += OP_R * 2 + OP_GAP
                local_col_x.append(cur_x)
                cur_x += BOX_W + COL_GAP
            stage_right_x = cur_x - COL_GAP + GROUP_PAD_X

            total_stage_h = (
                sum(item[2] for item in local_layouts)
                + max(0, len(local_layouts) - 1) * NEURON_GAP_Y
            )
            cur_y = -total_stage_h / 2.0

            for gid, local_pos, box_h in local_layouts:
                content_top = cur_y + GROUP_PAD_TOP
                for n, (lc, ly) in local_pos.items():
                    coords[n] = (local_col_x[lc], content_top + ly)

                group_boxes.append(
                    {
                        "title": group_titles[gid],
                        "x": stage_x,
                        "y": cur_y,
                        "w": stage_right_x - stage_x,
                        "h": box_h,
                        "kind": (
                            "inputs"
                            if gid == "inputs"
                            else ("loss" if gid == "loss" else "neuron")
                        ),
                    }
                )
                cur_y += box_h + NEURON_GAP_Y

            stage_x = stage_right_x + stage_gap_x
    else:
        # Generic graph (no MLP model passed): clean layered barycenter layout
        max_col = max(col_of.values(), default=0)
        columns = [[] for _ in range(max_col + 1)]
        for node in topo:
            columns[col_of[node]].append(node)

        row_index = {n: i for col in columns for i, n in enumerate(col)}
        for _ in range(3):
            for col in columns[1:]:
                col.sort(
                    key=lambda n: (
                        sum(row_index[inp] for inp in n.inputs) / len(n.inputs)
                        if n.inputs
                        else row_index[n]
                    )
                )
                for i, n in enumerate(col):
                    row_index[n] = i
            for col in reversed(columns[:-1]):
                col.sort(
                    key=lambda n: (
                        sum(row_index[c] for c in consumers[n]) / len(consumers[n])
                        if consumers[n]
                        else row_index[n]
                    )
                )
                for i, n in enumerate(col):
                    row_index[n] = i

        for c_idx, col in enumerate(columns):
            x = c_idx * (SLOT_W + COL_GAP)
            ch = len(col) * BOX_H + max(0, len(col) - 1) * ROW_GAP
            start_y = -ch / 2.0
            for r_idx, n in enumerate(col):
                coords[n] = (x, start_y + r_idx * (BOX_H + ROW_GAP))

    nodes_data = []
    edges_data = []
    for node in topo:
        nid = id_map[node]
        bx, by = coords[node]
        has_op = bool(node.op)
        op_cx = bx - OP_GAP - OP_R if has_op else None
        op_cy = by + BOX_H / 2.0 if has_op else None

        ordered_inputs = sorted(node.inputs, key=lambda t: coords[t][1])
        nodes_data.append(
            {
                "id": nid,
                "label": label_of[node],
                "group": group_titles.get(group_of.get(node, ""), ""),
                "op": node.op,
                "op_sym": OP_SYMBOL.get(node.op, node.op),
                "data": node.data,
                "grad": node.grad,
                "kind": kind_of[node],
                "x": bx,
                "y": by,
                "w": BOX_W,
                "h": BOX_H,
                "op_cx": op_cx,
                "op_cy": op_cy,
                "op_r": OP_R,
                "inputs": [
                    {"label": label_of[inp], "data": inp.data}
                    for inp in ordered_inputs
                ],
            }
        )
        for inp in ordered_inputs:
            edges_data.append({"from": id_map[inp], "to": nid})

    backprop_order = [id_map[node] for node in reversed(topo)]
    return {
        "groups": group_boxes,
        "nodes": nodes_data,
        "edges": edges_data,
        "backprop_order": backprop_order,
    }


def draw_graph(
    target,
    sample_x=None,
    path="graph.html",
    *,
    model=None,
    labels=None,
    open_browser=False,
):
    if isinstance(sample_x, (str, Path)):
        path = str(sample_x)
        sample_x = None

    if not isinstance(target, Tensor):
        model = target
        if sample_x is None:
            in_features = len(model.layers[0].neurons[0].weights)
            inputs = [Tensor(1.0) for _ in range(in_features)]
        else:
            inputs = [
                Tensor(x.data) if isinstance(x, Tensor) else Tensor(x)
                for x in sample_x
            ]

        saved_grads = [p.grad for p in model.parameters()]
        model.zero_grad()
        root = model(inputs)
        if isinstance(root, list):
            root = sum(root)
        root.backward()
        graph_data = _layout_graph(root, model=model, labels=labels)
        for p, g in zip(model.parameters(), saved_grads):
            p.grad = g
    else:
        graph_data = _layout_graph(target, model=model, labels=labels)

    html = _HTML_TEMPLATE.replace("__GRAPH_JSON__", json.dumps(graph_data))
    out_path = Path(path)
    out_path.write_text(html, encoding="utf-8")

    if open_browser:
        webbrowser.open(out_path.resolve().as_uri())
    if "--graph" in sys.argv:
        print(f"Saved {out_path}")
        sys.exit(0)
    return str(out_path)


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>khudrograd — Autograd Computation Graph</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%;
    height: 100%;
    background: #000000;
    color: #f3f5f7;
    font-family: "Geist Mono", "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
    overflow: hidden;
    user-select: none;
  }
  canvas {
    display: block;
    width: 100vw;
    height: 100vh;
    cursor: grab;
  }
  canvas.dragging { cursor: grabbing; }
  canvas.pointer { cursor: pointer; }

  .toolbar {
    position: fixed;
    top: 14px;
    left: 16px;
    right: 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 10px 16px;
    background: #000000;
    border: 1px solid #262626;
    border-radius: 12px;
    z-index: 10;
    font-size: 12px;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    font-size: 14px;
    letter-spacing: -0.02em;
  }
  .brand-stats {
    color: #7d8590;
    font-weight: 400;
    font-size: 12px;
  }
  .controls {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }
  .divider {
    width: 1px;
    height: 20px;
    background: #262626;
    margin: 0 4px;
  }
  button {
    background: #0a0a0a;
    color: #d0d5dc;
    border: 1px solid #2a2a2a;
    border-radius: 8px;
    padding: 6px 11px;
    font-family: inherit;
    font-size: 12px;
    cursor: pointer;
  }
  button:hover { border-color: #4a4a4a; color: #ffffff; }
  button.active-fwd { background: #0c1a14; border-color: #0d9460; color: #ffffff; }
  button.active-bwd { background: #1c1009; border-color: #e06319; color: #ffffff; }
  .step-label {
    color: #9da6b2;
    font-size: 12px;
    min-width: 98px;
    text-align: center;
  }

  .bottom-bar {
    position: fixed;
    bottom: 14px;
    left: 16px;
    right: 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    pointer-events: none;
    z-index: 10;
  }
  .panel {
    pointer-events: auto;
    background: #000000;
    border: 1px solid #262626;
    border-radius: 10px;
    padding: 9px 14px;
    font-size: 12px;
    display: flex;
    align-items: center;
    gap: 14px;
  }
  .legend-item {
    display: flex;
    align-items: center;
    gap: 6px;
    color: #9da6b2;
    white-space: nowrap;
  }
  .swatch { width: 10px; height: 10px; border-radius: 3px; }
  .swatch-circle { width: 10px; height: 10px; border-radius: 50%; }
  .inspector {
    display: block;
    color: #d0d5dc;
    min-height: 18px;
    max-width: 68vw;
    line-height: 1.4;
  }
  .inspector .dim { color: #7d8590; }
  .inspector .em { color: #0d9460; font-weight: 600; }
  .inspector .gold { color: #f2a93b; font-weight: 600; }
  .inspector .org { color: #e06319; font-weight: 600; }
  .inspector strong { color: #ffffff; }
</style>
</head>
<body>
<canvas id="canvas"></canvas>

<div class="toolbar">
  <div class="brand">
    <svg width="32" height="14" viewBox="0 0 64 28" fill="none">
      <rect width="64" height="28" rx="14" fill="#0d9460"/>
      <rect x="9" y="6" width="28" height="16" rx="8" fill="#f2a93b"/>
      <rect x="15" y="10" width="16" height="8" rx="4" fill="#e06319"/>
      <circle cx="23" cy="14" r="2.5" fill="#9da6b2"/>
    </svg>
    <span>khudrograd</span>
    <span class="brand-stats" id="stats"></span>
  </div>

  <div class="controls">
    <button id="btnFwd" class="active-fwd">Forward →</button>
    <button id="btnBwd">← Backward</button>
    <div class="divider"></div>
    <button id="btnPrev" title="Previous backprop step (Left Arrow)">◀</button>
    <button id="btnPlay" title="Play/Pause backprop (Space)">Play</button>
    <button id="btnNext" title="Next backprop step (Right Arrow)">▶</button>
    <button id="btnReset" title="Reset stepper">Reset</button>
    <span class="step-label" id="stepLabel">Step 0 / 0</span>
  </div>

  <div class="controls">
    <button id="btnZoomOut">−</button>
    <button id="btnZoomIn">+</button>
    <button id="btnFit" title="Fit to screen (F)">Fit</button>
  </div>
</div>

<div class="bottom-bar">
  <div class="panel">
    <div class="legend-item"><div class="swatch" style="background:#0d9460"></div>Input</div>
    <div class="legend-item"><div class="swatch" style="background:#f2a93b"></div>Weight / Bias</div>
    <div class="legend-item"><div class="swatch-circle" style="background:#e06319"></div>Op</div>
    <div class="legend-item"><div class="swatch" style="background:#525866"></div>Const</div>
    <div class="legend-item"><div class="swatch" style="background:#9da6b2"></div>Loss / Out</div>
  </div>
  <div class="panel inspector" id="inspector"></div>
</div>

<script>
const GRAPH = __GRAPH_JSON__;

const COLORS = {
  bg: "#000000",
  dot: "#171717",
  cardBg: "#0a0a0a",
  cardBorder: "#2b3038",
  groupBg: "#050505",
  groupBorder: "#242830",
  input: "#0d9460",
  param: "#f2a93b",
  op: "#e06319",
  const: "#525866",
  root: "#9da6b2",
  edgeFwd: "#0d9460",
  edgeBwd: "#e06319",
  edgeIdle: "#46505c",
  edgeIdleBwd: "#744021",
  text: "#f3f5f7",
  muted: "#848d97",
  gold: "#f2a93b",
  orange: "#e06319",
};

const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const nodeMap = new Map();
const incomingEdges = new Map();
const outgoingEdges = new Map();
for (const n of GRAPH.nodes) {
  nodeMap.set(n.id, n);
  incomingEdges.set(n.id, []);
  outgoingEdges.set(n.id, []);
}
for (const e of GRAPH.edges) {
  outgoingEdges.get(e.from).push(e);
  incomingEdges.get(e.to).push(e);
}

// Distribute port anchors on both outgoing and incoming sides so arrowheads never stack
for (const n of GRAPH.nodes) {
  const outs = outgoingEdges.get(n.id);
  outs.sort((a, b) => nodeMap.get(a.to).y - nodeMap.get(b.to).y);
  outs.forEach((e, i) => { e.outPort = (i + 1) / (outs.length + 1); });

  const ins = incomingEdges.get(n.id);
  ins.sort((a, b) => nodeMap.get(a.from).y - nodeMap.get(b.from).y);
  ins.forEach((e, i) => {
    e.inIdx = i;
    e.inCount = ins.length;
  });
}

document.getElementById("stats").textContent =
  `${GRAPH.nodes.length} tensors · ${GRAPH.edges.length} links`;

let camX = 0, camY = 0, scale = 1;
let isDragging = false, dragStartX = 0, dragStartY = 0;
let hoveredId = null, selectedId = null;
let mode = "forward";
let backpropStep = 0;
let playing = false, playTimer = null;

function resize() {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.floor(window.innerWidth * dpr);
  canvas.height = Math.floor(window.innerHeight * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  render();
}

function fitToScreen() {
  if (!GRAPH.nodes.length) return;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const n of GRAPH.nodes) {
    const left = n.op_cx !== null ? n.op_cx - n.op_r : n.x;
    minX = Math.min(minX, left);
    maxX = Math.max(maxX, n.x + n.w);
    minY = Math.min(minY, n.y);
    maxY = Math.max(maxY, n.y + n.h);
  }
  for (const g of GRAPH.groups) {
    minX = Math.min(minX, g.x);
    maxX = Math.max(maxX, g.x + g.w);
    minY = Math.min(minY, g.y);
    maxY = Math.max(maxY, g.y + g.h);
  }
  const padX = 56, padY = 96;
  const availW = Math.max(200, window.innerWidth - padX * 2);
  const availH = Math.max(200, window.innerHeight - padY * 2);
  scale = Math.min(1.15, Math.min(availW / Math.max(1, maxX - minX), availH / Math.max(1, maxY - minY)));
  camX = window.innerWidth / 2 - ((minX + maxX) / 2) * scale;
  camY = window.innerHeight / 2 - ((minY + maxY) / 2) * scale;
  render();
}

function screenToWorld(sx, sy) {
  return { x: (sx - camX) / scale, y: (sy - camY) / scale };
}

function hitTest(wx, wy) {
  for (let i = GRAPH.nodes.length - 1; i >= 0; i--) {
    const n = GRAPH.nodes[i];
    if (wx >= n.x && wx <= n.x + n.w && wy >= n.y && wy <= n.y + n.h) return n.id;
    if (n.op_cx !== null) {
      const dx = wx - n.op_cx, dy = wy - n.op_cy;
      if (dx * dx + dy * dy <= (n.op_r + 3) * (n.op_r + 3)) return n.id;
    }
  }
  return null;
}

function getPathSets(rootId) {
  const upstream = new Set([rootId]);
  const up = [rootId];
  while (up.length) {
    const cur = up.pop();
    for (const e of incomingEdges.get(cur)) {
      if (!upstream.has(e.from)) { upstream.add(e.from); up.push(e.from); }
    }
  }
  const downstream = new Set([rootId]);
  const down = [rootId];
  while (down.length) {
    const cur = down.pop();
    for (const e of outgoingEdges.get(cur)) {
      if (!downstream.has(e.to)) { downstream.add(e.to); down.push(e.to); }
    }
  }
  return { upstream, downstream, related: new Set([...upstream, ...downstream]) };
}

function drawRoundedRect(x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function drawArrowHead(x, y, angle, size, color) {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(x - size * Math.cos(angle - Math.PI / 6), y - size * Math.sin(angle - Math.PI / 6));
  ctx.lineTo(x - size * Math.cos(angle + Math.PI / 6), y - size * Math.sin(angle + Math.PI / 6));
  ctx.closePath();
  ctx.fill();
}

function drawDotGrid() {
  const step = 28 * scale;
  if (step < 10) return;
  const offX = ((camX % step) + step) % step;
  const offY = ((camY % step) + step) % step;
  ctx.fillStyle = COLORS.dot;
  for (let x = offX; x < window.innerWidth; x += step) {
    for (let y = offY; y < window.innerHeight; y += step) {
      ctx.fillRect(x, y, 1.5, 1.5);
    }
  }
}

function accentFor(kind) {
  if (kind === "input") return COLORS.input;
  if (kind === "param") return COLORS.param;
  if (kind === "const") return COLORS.const;
  if (kind === "root") return COLORS.root;
  return COLORS.op;
}

function fmt(v, d = 3) {
  if (Math.abs(v) < 1e-4 && v !== 0) return v.toExponential(1);
  return v.toFixed(d);
}

function fmtSigned(v, d = 3) {
  const s = fmt(v, d);
  return v >= 0 ? "+" + s : s;
}

function describeNode(n, isBwd) {
  const grp = n.group ? `<span class="dim">[${n.group}]</span> ` : "";
  if (!n.op || !n.inputs.length) {
    return (
      `${grp}<strong>${n.label}</strong> · ` +
      `<span class="dim">val</span>=<strong>${fmtSigned(n.data, 4)}</strong> · ` +
      `<span class="dim">grad</span>=<span class="gold">${fmtSigned(n.grad, 4)}</span>`
    );
  }
  const ins = n.inputs;
  if (!isBwd) {
    if (ins.length === 2) {
      return (
        `${grp}<strong>${n.label}</strong>: ` +
        `${ins[0].label}(${fmtSigned(ins[0].data, 2)}) <span class="org">${n.op_sym}</span> ` +
        `${ins[1].label}(${fmtSigned(ins[1].data, 2)}) = <span class="em">${fmtSigned(n.data, 4)}</span>`
      );
    }
    return (
      `${grp}<strong>${n.label}</strong>: ` +
      `<span class="org">${n.op}</span>(${ins[0].label}=${fmtSigned(ins[0].data, 3)}) = ` +
      `<span class="em">${fmtSigned(n.data, 4)}</span>`
    );
  } else {
    // Plain-English local backprop chain rule!
    const gOut = fmtSigned(n.grad, 3);
    if (n.op === "Add" && ins.length === 2) {
      return `${grp}<strong>${n.label} (+)</strong> backprop: passes incoming grad <span class="gold">${gOut}</span> straight to both ${ins[0].label} &amp; ${ins[1].label}`;
    }
    if (n.op === "Sub" && ins.length === 2) {
      return `${grp}<strong>${n.label} (−)</strong> backprop: passes <span class="gold">${gOut}</span> to left input and <span class="gold">${fmtSigned(-n.grad, 3)}</span> to right input`;
    }
    if (n.op === "Mul" && ins.length === 2) {
      const g0 = fmtSigned(n.grad * ins[1].data, 3);
      const g1 = fmtSigned(n.grad * ins[0].data, 3);
      return `${grp}<strong>${n.label} (×)</strong> backprop: grad(${gOut}) × other input → ${ins[0].label} += <span class="gold">${g0}</span>, ${ins[1].label} += <span class="gold">${g1}</span>`;
    }
    if (n.op === "Tanh") {
      const local = 1 - n.data * n.data;
      return `${grp}<strong>${n.label} (tanh)</strong> backprop: (1 − ${fmt(n.data, 2)}²) × ${gOut} = ${fmt(local, 2)} × ${gOut} → input += <span class="gold">${fmtSigned(local * n.grad, 3)}</span>`;
    }
    if (n.op === "Sigmoid") {
      const local = n.data * (1 - n.data);
      return `${grp}<strong>${n.label} (σ)</strong> backprop: s(1−s) × ${gOut} = ${fmt(local, 3)} × ${gOut} → input += <span class="gold">${fmtSigned(local * n.grad, 3)}</span>`;
    }
    if (n.op === "Log") {
      const x = Math.max(1e-7, ins[0].data);
      return `${grp}<strong>${n.label} (log)</strong> backprop: ${gOut} / ${fmt(x, 3)} → ${ins[0].label} += <span class="gold">${fmtSigned(n.grad / x, 3)}</span>`;
    }
    if (n.op === "Neg") {
      return `${grp}<strong>${n.label} (−)</strong> backprop: flips sign → ${ins[0].label} += <span class="gold">${fmtSigned(-n.grad, 3)}</span>`;
    }
    return `${grp}<strong>${n.label} (${n.op})</strong> · val=<strong>${fmtSigned(n.data, 4)}</strong> · grad=<span class="gold">${gOut}</span>`;
  }
}

function render() {
  ctx.fillStyle = COLORS.bg;
  ctx.fillRect(0, 0, window.innerWidth, window.innerHeight);
  drawDotGrid();

  ctx.save();
  ctx.translate(camX, camY);
  ctx.scale(scale, scale);

  const focusId = selectedId || hoveredId;
  const pathSets = focusId ? getPathSets(focusId) : null;
  const isBwd = mode === "backward" || backpropStep > 0;

  const visitedBwd = new Set();
  let activeBwdId = null;
  if (backpropStep > 0) {
    for (let i = 0; i < backpropStep; i++) visitedBwd.add(GRAPH.backprop_order[i]);
    activeBwdId = GRAPH.backprop_order[backpropStep - 1];
  }

  // 1. Draw Neuron / Inputs / Loss group frames in the background
  for (const g of GRAPH.groups) {
    ctx.globalAlpha = focusId ? 0.55 : 1.0;
    drawRoundedRect(g.x, g.y, g.w, g.h, 14);
    ctx.fillStyle = COLORS.groupBg;
    ctx.fill();
    ctx.save();
    ctx.setLineDash([6, 5]);
    ctx.strokeStyle = g.kind === "inputs" ? "#163d2d" : (g.kind === "loss" ? "#2e343d" : COLORS.groupBorder);
    ctx.lineWidth = 1.4;
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = g.kind === "inputs" ? COLORS.input : (g.kind === "loss" ? COLORS.root : "#9da6b2");
    ctx.font = '700 12px "Geist Mono", "JetBrains Mono", monospace';
    ctx.textBaseline = "middle";
    ctx.fillText(g.title, g.x + 14, g.y + 17);
  }

  // 2. Draw edges (input Tensor -> target's circular Op node)
  for (const e of GRAPH.edges) {
    const a = nodeMap.get(e.from);
    const b = nodeMap.get(e.to);

    const x1 = a.x + a.w;
    const y1 = a.y + a.h * (0.25 + 0.5 * e.outPort);

    let x2, y2;
    if (b.op_cx !== null) {
      const spread = e.inCount <= 1 ? 0 : -0.34 + 0.68 * (e.inIdx / (e.inCount - 1));
      x2 = b.op_cx - Math.cos(spread) * b.op_r;
      y2 = b.op_cy + Math.sin(spread) * b.op_r;
    } else {
      x2 = b.x;
      y2 = b.y + b.h / 2;
    }

    const isFocusedEdge = pathSets && pathSets.related.has(e.from) && pathSets.related.has(e.to);
    const isActiveStepEdge = activeBwdId && e.to === activeBwdId;
    const isVisitedBwdEdge = backpropStep > 0 && visitedBwd.has(e.to);

    let alpha = 1.0;
    if (pathSets && !isFocusedEdge) alpha = 0.1;
    else if (backpropStep > 0 && !isVisitedBwdEdge && !pathSets) alpha = 0.18;

    let stroke = isBwd ? COLORS.edgeIdleBwd : COLORS.edgeIdle;
    let width = 1.6;
    if (isActiveStepEdge) {
      stroke = COLORS.edgeBwd;
      width = 2.8;
    } else if (isFocusedEdge) {
      stroke = isBwd ? COLORS.edgeBwd : COLORS.edgeFwd;
      width = 2.4;
    } else if (isVisitedBwdEdge) {
      stroke = COLORS.edgeBwd;
      width = 1.9;
    }

    const arrowLen = 7.5;
    const sx = isBwd ? x1 + arrowLen : x1;
    const ex = isBwd ? x2 : x2 - arrowLen;
    const dx = Math.max(24, Math.abs(ex - sx) * 0.45);

    ctx.globalAlpha = alpha;
    ctx.strokeStyle = stroke;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(sx, y1);
    ctx.bezierCurveTo(sx + dx, y1, ex - dx, y2, ex, y2);
    ctx.stroke();

    if (isBwd) {
      drawArrowHead(x1 + 1, y1, Math.PI, arrowLen, stroke);
    } else {
      drawArrowHead(x2 - 1, y2, 0, arrowLen, stroke);
    }
  }

  // 3. Draw every Tensor box + its circular Op node
  for (const n of GRAPH.nodes) {
    const accent = accentFor(n.kind);
    const isFocused = focusId === n.id;
    const isInPath = pathSets && pathSets.related.has(n.id);
    const isActiveBwd = activeBwdId === n.id;
    const isVisitedBwd = visitedBwd.has(n.id);

    let alpha = n.kind === "const" ? 0.65 : 1.0;
    if (pathSets && !isInPath) alpha = 0.12;
    else if (pathSets && isInPath) alpha = 1.0;
    else if (backpropStep > 0 && !isVisitedBwd) alpha = 0.24;

    ctx.globalAlpha = alpha;

    // Circular Op node + short connector into Tensor box
    if (n.op_cx !== null) {
      const connStroke = isActiveBwd
        ? COLORS.edgeBwd
        : (isInPath ? (isBwd ? COLORS.edgeBwd : COLORS.edgeFwd) : (isVisitedBwd ? COLORS.edgeBwd : (isBwd ? COLORS.edgeIdleBwd : COLORS.edgeIdle)));
      const ox1 = n.op_cx + n.op_r;
      const ox2 = n.x;
      const oy = n.op_cy;
      const cArrow = 6.5;

      ctx.strokeStyle = connStroke;
      ctx.lineWidth = isActiveBwd ? 2.6 : 1.8;
      ctx.beginPath();
      ctx.moveTo(isBwd ? ox1 + cArrow : ox1, oy);
      ctx.lineTo(isBwd ? ox2 : ox2 - cArrow, oy);
      ctx.stroke();

      if (isBwd) {
        drawArrowHead(ox1 + 1, oy, Math.PI, cArrow, connStroke);
      } else {
        drawArrowHead(ox2 - 1, oy, 0, cArrow, connStroke);
      }

      // Circle
      ctx.beginPath();
      ctx.arc(n.op_cx, n.op_cy, n.op_r, 0, Math.PI * 2);
      ctx.fillStyle = isActiveBwd ? "#2b1407" : "#140d07";
      ctx.fill();
      ctx.strokeStyle = isActiveBwd ? "#ffffff" : COLORS.op;
      ctx.lineWidth = isActiveBwd ? 2.2 : 1.5;
      ctx.stroke();

      ctx.fillStyle = COLORS.gold;
      const sym = n.op_sym;
      ctx.font = sym.length > 2
        ? '700 9.5px "Geist Mono", "JetBrains Mono", monospace'
        : '700 15px "Geist Mono", "JetBrains Mono", monospace';
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(sym, n.op_cx, n.op_cy + 0.5);
      ctx.textAlign = "left";
    }

    // Tensor box
    let borderColor = COLORS.cardBorder;
    let borderWidth = 1.5;
    if (isActiveBwd) { borderColor = COLORS.orange; borderWidth = 2.6; }
    else if (isFocused) { borderColor = "#ffffff"; borderWidth = 2.2; }
    else if (isInPath) { borderColor = isBwd ? COLORS.orange : accent; borderWidth = 2.0; }
    else if (isVisitedBwd) { borderColor = COLORS.gold; borderWidth = 1.8; }

    drawRoundedRect(n.x, n.y, n.w, n.h, 9);
    ctx.fillStyle = COLORS.cardBg;
    ctx.fill();
    ctx.strokeStyle = borderColor;
    ctx.lineWidth = borderWidth;
    ctx.stroke();

    // Left color bar
    drawRoundedRect(n.x + 1, n.y + 7, 3.5, n.h - 14, 2);
    ctx.fillStyle = accent;
    ctx.fill();

    // Human-readable label
    ctx.fillStyle = n.kind === "const" ? COLORS.muted : COLORS.text;
    ctx.font = '600 11.5px "Geist Mono", "JetBrains Mono", monospace';
    ctx.textBaseline = "middle";
    const maxLbl = n.label.length > 16 ? n.label.slice(0, 15) + "…" : n.label;
    ctx.fillText(maxLbl, n.x + 11, n.y + 15);

    // Subtle divider
    ctx.strokeStyle = "#191919";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(n.x + 9, n.y + 27);
    ctx.lineTo(n.x + n.w - 9, n.y + 27);
    ctx.stroke();

    // Clear "val" and "grad" rows
    ctx.font = '400 10.5px "Geist Mono", "JetBrains Mono", monospace';
    ctx.fillStyle = COLORS.muted;
    ctx.fillText("val", n.x + 11, n.y + 42);
    ctx.fillStyle = COLORS.text;
    ctx.fillText(fmt(n.data, 2), n.x + 36, n.y + 42);

    const showGrad = backpropStep === 0 || isVisitedBwd;
    ctx.fillStyle = COLORS.muted;
    ctx.fillText("grad", n.x + 76, n.y + 42);
    if (showGrad) {
      ctx.fillStyle = n.grad !== 0 ? COLORS.gold : COLORS.muted;
      ctx.fillText(fmt(n.grad, 2), n.x + 108, n.y + 42);
    } else {
      ctx.fillStyle = "#3a3a3a";
      ctx.fillText("····", n.x + 108, n.y + 42);
    }
  }

  ctx.restore();
  ctx.globalAlpha = 1.0;
  updateUI();
}

function updateUI() {
  const total = GRAPH.backprop_order.length;
  document.getElementById("stepLabel").textContent = `Step ${backpropStep} / ${total}`;
  document.getElementById("btnPlay").textContent = playing ? "Pause" : "Play";
  document.getElementById("btnFwd").className = mode === "forward" ? "active-fwd" : "";
  document.getElementById("btnBwd").className = mode === "backward" ? "active-bwd" : "";

  const insp = document.getElementById("inspector");
  const isBwd = mode === "backward" || backpropStep > 0;
  const activeId = selectedId || hoveredId || (backpropStep > 0 ? GRAPH.backprop_order[backpropStep - 1] : null);
  if (activeId) {
    insp.innerHTML = describeNode(nodeMap.get(activeId), isBwd);
  } else {
    insp.innerHTML = `<span class="dim">Hover any tensor or op to see its exact formula &amp; backprop rule · Space to step backprop</span>`;
  }
}

function stopPlay() {
  playing = false;
  if (playTimer) { clearInterval(playTimer); playTimer = null; }
}

function stepForward() {
  selectedId = null;
  mode = "backward";
  if (backpropStep < GRAPH.backprop_order.length) backpropStep++;
  else stopPlay();
  render();
}

function stepBack() {
  selectedId = null;
  stopPlay();
  if (backpropStep > 0) backpropStep--;
  render();
}

function togglePlay() {
  selectedId = null;
  if (playing) { stopPlay(); render(); return; }
  mode = "backward";
  if (backpropStep >= GRAPH.backprop_order.length) backpropStep = 0;
  playing = true;
  stepForward();
  playTimer = setInterval(() => {
    if (backpropStep >= GRAPH.backprop_order.length) { stopPlay(); render(); }
    else stepForward();
  }, 450);
}

document.getElementById("btnFwd").onclick = () => { stopPlay(); backpropStep = 0; mode = "forward"; render(); };
document.getElementById("btnBwd").onclick = () => { stopPlay(); mode = "backward"; render(); };
document.getElementById("btnNext").onclick = () => { stopPlay(); stepForward(); };
document.getElementById("btnPrev").onclick = stepBack;
document.getElementById("btnPlay").onclick = togglePlay;
document.getElementById("btnReset").onclick = () => { stopPlay(); backpropStep = 0; selectedId = null; render(); };
document.getElementById("btnFit").onclick = fitToScreen;
document.getElementById("btnZoomIn").onclick = () => zoomAt(window.innerWidth / 2, window.innerHeight / 2, 1.2);
document.getElementById("btnZoomOut").onclick = () => zoomAt(window.innerWidth / 2, window.innerHeight / 2, 1 / 1.2);

function zoomAt(sx, sy, factor) {
  const newScale = Math.max(0.15, Math.min(3.0, scale * factor));
  const wx = (sx - camX) / scale;
  const wy = (sy - camY) / scale;
  scale = newScale;
  camX = sx - wx * scale;
  camY = sy - wy * scale;
  render();
}

let movedDuringDrag = false;
canvas.addEventListener("mousedown", (e) => {
  isDragging = true;
  movedDuringDrag = false;
  dragStartX = e.clientX - camX;
  dragStartY = e.clientY - camY;
  canvas.classList.add("dragging");
});

window.addEventListener("mousemove", (e) => {
  if (isDragging) {
    movedDuringDrag = true;
    camX = e.clientX - dragStartX;
    camY = e.clientY - dragStartY;
    render();
    return;
  }
  const w = screenToWorld(e.clientX, e.clientY);
  const hit = hitTest(w.x, w.y);
  if (hit !== hoveredId) {
    hoveredId = hit;
    canvas.classList.toggle("pointer", Boolean(hit));
    render();
  }
});

window.addEventListener("mouseup", (e) => {
  if (!isDragging) return;
  isDragging = false;
  canvas.classList.remove("dragging");
  if (!movedDuringDrag) {
    const w = screenToWorld(e.clientX, e.clientY);
    const hit = hitTest(w.x, w.y);
    selectedId = hit === selectedId ? null : hit;
    render();
  }
});

canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
  zoomAt(e.clientX, e.clientY, factor);
}, { passive: false });

window.addEventListener("keydown", (e) => {
  if (e.code === "Space") { e.preventDefault(); togglePlay(); }
  else if (e.code === "ArrowRight") { stopPlay(); stepForward(); }
  else if (e.code === "ArrowLeft") { stepBack(); }
  else if (e.key === "f" || e.key === "F") { fitToScreen(); }
});

window.addEventListener("resize", resize);
resize();
fitToScreen();
</script>
</body>
</html>
"""
