"""
Two-task catastrophic-forgetting experiment for FwLR.

Protocol
--------
Task A: MNIST digit classification (10 classes).
Task B: FashionMNIST clothing classification (10 classes).
The same MLP with a single shared 10-output head is trained on A first, then
on B. Because the head's output units are reused for different semantics in
task B, task-A knowledge is actively overwritten — classic catastrophic
forgetting, measured as acc_A(after B) vs acc_A(after A).

Trained variants (one representative per FwLR mode, same kappa=10 dial)
-----------------------------------------------------------------------
* SGD+momentum        — plain backprop baseline (lr 0.1, mu 0.9)
* Adam                — adaptive baseline (lr 1e-3)
* FwLR snapshot       — strongest protection, needs task boundaries
* FwLR live           — boundary-free, relative norm (melts: honest baseline)
* FwLR live+absolute  — boundary-free, non-relative norm
* FwLR live+abs fade  — boundary-free, stale importance fades (decay=0.99986)
* FwLR on Adam        — the same protection with base="adam" (2 runs)

The live variants are boundary-free: `mark_task_boundary()` is NEVER called
for them, so they need no task labels and no boundary detection.

Every run uses the same seed, so all methods see identical init and identical
batch order. Speed metrics (ms/step, steps to 95% on task A, wall time) are
recorded alongside accuracy metrics.

Usage
-----
python run_experiment.py [--smoke] [--epochs N] [--configs name1,name2]
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from fwlr import FwLR

DATA_DIR = os.environ.get("FWLR_DATA_DIR",
                          os.path.join(os.path.dirname(os.path.abspath(__file__)), ".data"))
PKG_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PKG_DIR, "results")

BS = 128
EVAL_SUBSET = 2000
EVAL_EVERY = 50


# --------------------------------------------------------------------- #
# data                                                                  #
# --------------------------------------------------------------------- #
def load_datasets():
    from torchvision import datasets

    out = {}
    for name, cls in [("mnist", datasets.MNIST), ("fashion", datasets.FashionMNIST)]:
        tr = cls(DATA_DIR, train=True, download=True)
        te = cls(DATA_DIR, train=False, download=True)
        out[name] = (
            tr.data.view(-1, 784), tr.targets.long(),
            te.data.view(-1, 784), te.targets.long(),
        )
    return out


# --------------------------------------------------------------------- #
# model / eval                                                          #
# --------------------------------------------------------------------- #
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def evaluate(model, x, y, bs=2000):
    model.eval()
    correct = 0
    for i in range(0, x.shape[0], bs):
        xb = x[i:i + bs].float() / 255.0
        correct += (model(xb).argmax(1) == y[i:i + bs]).sum().item()
    model.train()
    return correct / x.shape[0]


# --------------------------------------------------------------------- #
# training of one phase (task)                                          #
# --------------------------------------------------------------------- #
def train_task(model, opt, xtr, ytr, epochs, seed, eval_sets):
    """Train one phase; record curves of (step, loss, accA, accB) and speed."""
    gen = torch.Generator().manual_seed(seed)
    n = xtr.shape[0]
    curves = []
    step_times = []
    step = 0
    loss_sum = 0.0
    since_eval = 0.0
    for _ep in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n - BS + 1, BS):
            idx = perm[i:i + BS]
            xb = xtr[idx].float() / 255.0
            yb = ytr[idx]
            t0 = time.perf_counter()
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            step_times.append(time.perf_counter() - t0)
            step += 1
            loss_sum += loss.item()
            since_eval += 1
            if step % EVAL_EVERY == 0:
                accA = evaluate(model, eval_sets[0][0], eval_sets[0][1])
                accB = evaluate(model, eval_sets[1][0], eval_sets[1][1])
                curves.append([step, loss_sum / since_eval, accA, accB])
                loss_sum, since_eval = 0.0, 0.0
    speed = dict(
        train_wall_s=round(sum(step_times), 3),
        ms_per_step=round(1000 * float(np.mean(step_times)), 3),
        steps=len(step_times),
    )
    return curves, speed


def steps_to_target(curves, col, target):
    for row in curves:
        if row[col] >= target:
            return row[0]
    return None


# --------------------------------------------------------------------- #
# one full run: task A then task B                                      #
# --------------------------------------------------------------------- #
def run_config(cfg, data, epochs, results_path):
    name = cfg["name"]
    seed = cfg.get("seed", 0)
    torch.manual_seed(seed)
    model = MLP()

    if cfg["opt"] == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    elif cfg["opt"] == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    else:
        base = cfg.get("base", "sgd")
        opt = FwLR(model.parameters(),
                   lr=1e-3 if base == "adam" else 0.1,
                   momentum=0.9, beta=0.99,
                   kappa=cfg["kappa"], mode=cfg["mode"], norm=cfg["norm"],
                   importance_scale=cfg.get("importance_scale", 1.0),
                   decay=cfg.get("decay", 1.0), base=base)

    xm, ym, xmet, ymet = data["mnist"]
    xf, yf, xfet, yfet = data["fashion"]
    if cfg.get("smoke"):
        xm, ym, xf, yf = xm[:8000], ym[:8000], xf[:8000], yf[:8000]
    evalA = (xmet[:EVAL_SUBSET], ymet[:EVAL_SUBSET])
    evalB = (xfet[:EVAL_SUBSET], yfet[:EVAL_SUBSET])

    entry = {"config": {k: v for k, v in cfg.items()}, "evals": {}}

    # ---- phase A: MNIST ---- #
    curves_A, speed_A = train_task(model, opt, xm, ym, epochs, seed + 1,
                                   eval_sets=(evalA, evalB))
    entry["phase_A"] = {"curves": curves_A, **speed_A}
    entry["evals"]["A_after_A"] = evaluate(model, xmet, ymet)
    entry["evals"]["B_before_B"] = evaluate(model, xfet, yfet)

    # ---- bank the firing history learned on task A ---- #
    # live variants skip this entirely: no task-boundary signal at all
    if isinstance(opt, FwLR) and not cfg.get("boundary_free"):
        opt.mark_task_boundary()

    # ---- phase B: FashionMNIST (forgetting happens here) ---- #
    curves_B, speed_B = train_task(model, opt, xf, yf, epochs, seed + 2,
                                   eval_sets=(evalA, evalB))
    entry["phase_B"] = {"curves": curves_B, **speed_B}
    entry["evals"]["A_after_B"] = evaluate(model, xmet, ymet)
    entry["evals"]["B_after_B"] = evaluate(model, xfet, yfet)

    entry["speed_summary"] = dict(
        ms_per_step_A=speed_A["ms_per_step"], ms_per_step_B=speed_B["ms_per_step"],
        steps_to_95_A=steps_to_target(curves_A, 2, 0.95),
        train_wall_total_s=round(speed_A["train_wall_s"] + speed_B["train_wall_s"], 3),
    )

    # incremental atomic save so partial progress survives
    with open(results_path) as f:
        all_metrics = json.load(f)
    all_metrics[name] = entry
    tmp = results_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(all_metrics, f, indent=1)
    os.replace(tmp, results_path)

    e = entry["evals"]
    print(f"[{name}] A:{e['A_after_A']:.4f} -> A after B:{e['A_after_B']:.4f} "
          f"(retention {e['A_after_B']/max(e['A_after_A'],1e-9):.3f}) | "
          f"B:{e['B_after_B']:.4f} | ms/step A:{speed_A['ms_per_step']:.2f} "
          f"B:{speed_B['ms_per_step']:.2f}", flush=True)


# --------------------------------------------------------------------- #
CONFIGS = [
    dict(name="sgd", opt="sgd"),
    dict(name="adam", opt="adam"),
    # --- the four modes, one dial (kappa=10) everywhere --- #
    dict(name="fwlr_snap_k10", opt="fwlr", kappa=10.0, mode="snapshot",
         norm="layer_mean"),
    dict(name="fwlr_snap_k30", opt="fwlr", kappa=30.0, mode="snapshot",
         norm="layer_mean"),
    dict(name="fwlr_live_k10", opt="fwlr", kappa=10.0, mode="live",
         norm="layer_mean", boundary_free=True),
    dict(name="fwlr_live_abs_k10_s1", opt="fwlr", kappa=10.0, mode="live",
         norm="absolute", importance_scale=1.0, boundary_free=True),
    dict(name="fwlr_live_abs_fade_k10_s1", opt="fwlr", kappa=10.0, mode="live",
         norm="absolute", importance_scale=1.0, decay=0.99986,
         boundary_free=True),
    # --- the same protection on Adam (base="adam") --- #
    dict(name="fwlr_adam_snap_k10", opt="fwlr", kappa=10.0, mode="snapshot",
         norm="layer_mean", base="adam"),
    dict(name="fwlr_adam_live_abs_k10_s1", opt="fwlr", kappa=10.0, mode="live",
         norm="absolute", importance_scale=1.0, base="adam", boundary_free=True),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--configs", type=str, default=None)
    ap.add_argument("--results", type=str,
                    default=os.path.join(RESULTS_DIR, "metrics.json"))
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    cfgs = CONFIGS
    if args.configs:
        want = set(args.configs.split(","))
        cfgs = [c for c in CONFIGS if c["name"] in want]
    if args.smoke:
        for c in cfgs:
            c["smoke"] = True

    if not os.path.exists(args.results):
        with open(args.results, "w") as f:
            json.dump({}, f)

    print(f"torch {torch.__version__} | threads {torch.get_num_threads()} | "
          f"epochs/task {args.epochs} | smoke {args.smoke}", flush=True)
    t0 = time.perf_counter()
    data = load_datasets()
    print(f"datasets ready in {time.perf_counter()-t0:.1f}s", flush=True)

    for cfg in cfgs:
        run_config(cfg, data, args.epochs, args.results)
    print("ALL RUNS DONE", flush=True)


if __name__ == "__main__":
    main()
