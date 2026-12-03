<div align="center">

<img src="results/figures/banner.png" width="100%" alt="FwLR — every weight sets its own learning rate from how much it has fired"/>

# FwLR — Firing-weighted Learning Rate

**Every weight sets its own learning rate from how much it has fired.
Catastrophic forgetting stops. Backpropagation stays untouched.**

[![License: MIT](https://img.shields.io/badge/license-MIT-3fb950?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%2B-3776ab?style=flat-square)](#run-it)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.0-ee4c2c?style=flat-square)](#run-it)
[![CPU](https://img.shields.io/badge/9%20runs%20~4%20min%20on%202%20cores-d29922?style=flat-square)](#results)

</div>

---

Train MNIST, then FashionMNIST, on the same network with one shared 10-output
head — task B actively overwrites task A, and plain optimizers keep only a
quarter of the first task. FwLR watches how hard each weight *fires* during
ordinary backpropagation, banks that into a per-weight **importance memory**,
and turns it into a protection factor `p = 1/(1 + κ·Î)` that scales only the
step size. Weights that carried task A learn slowly and keep it; everything
else learns at full speed.

<img src="results/figures/formula.png" width="640" alt="FwLR in four equations: firing momentum m = EMA of |g|; importance bank I = λI + m; protection p = 1/(1 + kappa*I-hat); update = plain SGD + momentum with per-weight step size eta*p"/>

<img src="results/figures/mechanism.png" width="100%" alt="One FwLR step: backprop gradient → firing momentum → importance bank → normalize → protect → step size"/>

Before the first task boundary FwLR is **bit-identical** to SGD+momentum —
and to Adam with `base="adam"` (max trajectory difference 0.0, verified by
`python fwlr.py`).

## Results

MNIST → FashionMNIST, shared head, identical seed / init / batch order for
every method, 3 epochs per task on CPU:

<img src="results/figures/fig_forgetting.png" width="720" alt="MNIST accuracy while training on FashionMNIST: SGD crashes to 25 percent, Adam to 33, FwLR stays above 90"/>

| run | MNIST acc after FashionMNIST | retention | FashionMNIST acc |
|---|---|---|---|
| SGD + momentum | 24.8% | 25.5% | 85.6% |
| Adam | 32.5% | 33.4% | 86.9% |
| **snapshot κ=30** | **90.8%** | **93.5%** | 85.8% |
| snapshot κ=10 | 89.5% | 92.2% | 86.0% |
| **Adam + snapshot κ=10** | **82.6%** | **85.0%** | 86.7% |
| **live + absolute κ=10** | **79.2%** | **81.9%** | 85.5% |
| live + absolute, fade λ=0.99986 | 75.8% | 78.4% | 85.6% |
| Adam + live-abs κ=10 | 66.3% | 69.4% | 84.6% |
| live κ=10 (relative, melts) | 52.8% | 55.7% | 86.1% |

<img src="results/figures/fig_retention.png" width="720" alt="Retention bars: snapshot 93.5, live+absolute 81.9, fade 78.4, plain live 55.7, baselines 25-33"/>

## The four modes

| mode | task boundaries needed | retention |
|---|---|---|
| **snapshot** | yes — one `mark_task_boundary()` call | **93.5%** |
| **live + absolute** | **none** | **81.9%** |
| **live + absolute, fade** | **none** | 78.4% |
| live (relative) | none | 55.7% — melts, kept as the honest baseline |

- **snapshot** — importance frozen at the task boundary; strongest, needs
  task edges.
- **live** — protection recomputed every step with the relative norm: as
  task-B weights climb, task-A weights slide down the ranking and lose
  protection exactly when they need it most.
- **live + absolute** — each weight is judged only against a fixed scale
  `s` of its own firing: monotone in its own importance, nothing can melt,
  fully boundary-free.
- **fade** — the bank `I ← λ·I + m` lets stale importance decay (time
  constant `1/(1−λ)` steps, ceiling `I* = m̄/(1−λ)`): a little retention
  traded for long-horizon plasticity.

**Notation.** `κ` — protection strength (`κ = 0` is exactly SGD+momentum,
or exactly Adam); `Î` — normalized importance (relative: `I/layer-mean`;
absolute: `min(I/s, 10)`, capped); `s` — the absolute scale;
`λ` (`decay`) — bank decay; `base="adam"` — `p` scales the step Adam
produces (scaling the gradient instead would be absorbed by Adam's
scale-invariant normalization).

## Run it

```bash
pip install -r requirements.txt     # torch CPU wheels are sufficient
python fwlr.py                      # 4 self-tests, ~1 min
python run_experiment.py            # 9 runs, ~4 min on 2 CPU cores
python make_report.py               # summary.csv + all figures
```

The self-tests verify, with real optimizer runs: bit-identical SGD start ·
bit-identical Adam start · absolute protection is monotone in its own
importance · the fade bank converges to its plasticity ceiling
`I* = m̄/(1−λ)`.

## Scope

- MLP (784→256→256→10) at 2-task scale, single seed — trajectories are
  seed-deterministic and every identity check is exact, not statistical.
- Boundary-free costs ~12 retention points vs snapshot and one dial (`s`).
- The monotone bank never forgives; on much longer streams the free pool
  shrinks — that is what `decay` is for, at its measured cost.

## Citing FwLR

[CITATION.cff](CITATION.cff) · MIT license · built by **Konstantin Surmin**
