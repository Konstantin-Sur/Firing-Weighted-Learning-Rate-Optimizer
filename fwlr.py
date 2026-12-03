"""
FwLR — Firing-weighted Learning Rate
=====================================

A drop-in PyTorch optimizer that fights catastrophic forgetting by scaling
every weight's learning rate individually according to how much that weight
has "fired" (been used) in the past. Backpropagation is untouched; the only
addition is a per-weight state that tracks firing and modulates the step size.

The idea
--------
1. Firing signal       backprop already gives per-weight gradients g_i.
2. Firing momentum     m_i = EMA of |g_i| — how hard weight i fires,
                       smoothed over minibatches.
3. Importance memory   I_i = running sum of m_i (optionally faded:
                       I_i = decay * I_i + m_i) — fired-a-lot weights carry
                       important information.
4. Protection factor   p_i = 1 / (1 + kappa * hatI_i), where hatI_i is the
                       weight's normalized importance; effective per-weight
                       learning rate: eta_i = eta * p_i.
                       Fired a lot -> small p -> small steps -> the important
                       information is preserved. Rarely-fired weights keep
                       the full learning rate and stay plastic.
5. Update rule         the base optimizer decides the step; protection scales
                       it (backprop unchanged):
                       SGD+momentum:  v_i <- mu * v_i + p_i * g_i
                                      w_i <- w_i - eta * v_i
                       Adam:          Adam keeps its own m/v moments on the
                                      RAW gradients, then
                                      w_i <- w_i - eta * p_i * mhat_i / (sqrt(vhat_i) + eps)
                                      Scaling p*g before the moments would be
                                      absorbed by Adam's scale-invariant
                                      normalization — so p scales the step
                                      Adam produces, not its input.

Modes
-----
* mode="snapshot": p_i is computed from the importance accumulated over
  PREVIOUS tasks; call `optimizer.mark_task_boundary()` when a task ends.
  Before the first boundary p_i == 1 for every weight, so training on the
  first task is bit-identical to the plain base optimizer.
* mode="live": p_i is recomputed every step from the running importance.
  No task-boundary knowledge is needed at all.  With the relative
  (layer-mean) norm, live protection melts away: hatI is RELATIVE (each
  weight is compared against the others), so when new-task weights climb,
  old weights slide down the ranking and lose protection.  norm="absolute"
  fixes that boundary-free: hatI_i = min(I_i / importance_scale, 10) — each
  weight is judged only against the fixed scale s (its own accumulated
  firing), never against the other weights.  decay < 1 fades stale
  importance instead of banking it forever.

Self-test: run `python fwlr.py` — verifies the bit-identical starting
trajectories (SGD and Adam), the monotonicity of absolute protection, and
the fade bank's plasticity ceiling.
"""

import math

import torch
from torch.optim import Optimizer

# hatI is clipped to [0, IMPORTANCE_CAP] so the strongest-protected weight
# still moves at lr / (1 + kappa * IMPORTANCE_CAP) instead of freezing fully.
IMPORTANCE_CAP = 10.0


class FwLR(Optimizer):
    """Firing-weighted Learning Rate optimizer.

    Args:
        params:     iterable of parameters (a single param group is assumed).
        lr:         base learning rate eta.
        momentum:   SGD momentum mu for the weight update (base="sgd").
        beta:       decay of the firing momentum m (EMA of |grad|).
        kappa:      protection strength. 0 disables protection (pure base
                    optimizer).
        mode:       "snapshot" (protect from importance frozen at task
                    boundaries) or "live" (protect from running importance).
        norm:       "layer_mean" (normalize importance within each parameter
                    tensor) or "absolute" (no cross-weight comparison:
                    hatI = min(I / importance_scale, IMPORTANCE_CAP)).
        importance_scale:  scale s for norm="absolute": an importance of s
                    maps to hatI = 1, the cap of 10 is reached at I = 10*s.
        decay:      leaky bank: I <- decay*I + m each step.  1.0 (default)
                    keeps the bank monotone — importance is stored once and
                    never fades ("once important, always important").  A
                    decay < 1 makes stale importance fade with time constant
                    1/(1 - decay) steps and caps what a hard-firing weight
                    can bank at I* = mbar / (1 - decay): a little protection
                    strength is traded for long-horizon plasticity.
        base:       "sgd" (default) or "adam" — the optimizer underneath.
                    With "adam", Adam computes its usual per-weight step from
                    the raw gradients and p scales that step; the protection
                    factor, modes, norms and decay behave exactly as in the
                    SGD case.
        adam_betas: Adam's (beta1, beta2), torch defaults (0.9, 0.999);
                    default eps 1e-8 (adam_eps) — so with the same lr,
                    FwLR(base="adam") before the first boundary is
                    bit-identical to torch.optim.Adam(lr=...).
    """

    def __init__(self, params, lr=1e-2, momentum=0.9, beta=0.99, kappa=3.0,
                 mode="snapshot", norm="layer_mean", eps=1e-12,
                 importance_scale=1.0, decay=1.0,
                 base="sgd", adam_betas=(0.9, 0.999), adam_eps=1e-8):
        if mode not in ("snapshot", "live"):
            raise ValueError(f"unknown mode: {mode}")
        if norm not in ("layer_mean", "absolute"):
            raise ValueError(f"unknown norm: {norm}")
        if importance_scale <= 0:
            raise ValueError("importance_scale must be > 0")
        if not (0.0 < decay <= 1.0):
            raise ValueError("decay must be in (0, 1]; 1.0 = never fades")
        if base not in ("sgd", "adam"):
            raise ValueError(f"unknown base: {base}")
        defaults = dict(lr=lr, momentum=momentum, beta=beta, kappa=kappa,
                        mode=mode, norm=norm, eps=eps,
                        importance_scale=importance_scale, decay=decay,
                        base=base, adam_betas=adam_betas, adam_eps=adam_eps)
        super().__init__(params, defaults)

    # ------------------------------------------------------------------ #
    # state                                                              #
    # ------------------------------------------------------------------ #
    def _init_state(self, p):
        st = self.state[p]
        base = self.param_groups[0]["base"]
        st["m"] = torch.zeros_like(p)        # firing momentum (EMA of |g|)
        st["I"] = torch.zeros_like(p)        # importance memory (banked m)
        st["p"] = torch.ones_like(p)         # per-weight protection factor
        st["gabs"] = torch.empty_like(p)     # reusable |g| buffer (no allocs)
        st["I_snap"] = None                  # importance snapshot at boundary
        if base == "adam":
            st["adam_m"] = torch.zeros_like(p)   # Adam first-moment buffer
            st["adam_v"] = torch.zeros_like(p)   # Adam second-moment buffer
            st["adam_u"] = torch.empty_like(p)   # reusable denominator buffer
            st["t"] = 0                          # Adam step counter
        else:
            st["v"] = torch.zeros_like(p)    # SGD momentum buffer

    # ------------------------------------------------------------------ #
    # protection factor  p = 1 / (1 + kappa * hatI)                      #
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _refresh_protection(self, live: bool):
        key = "I" if live else "I_snap"
        g0 = self.param_groups[0]
        kappa, norm, eps = g0["kappa"], g0["norm"], g0["eps"]
        scale = g0["importance_scale"]

        I_map = {}
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p, {})
                if st.get(key) is not None:
                    I_map[id(p)] = st[key]

        if norm == "absolute":
            # Non-relative importance: every weight is judged only against
            # its own accumulated firing I and the fixed scale s, never
            # against the other weights.  Monotone in I, so protection
            # cannot melt away when OTHER weights become important.
            for pid, I in I_map.items():
                hatI = (I / scale).clamp(max=IMPORTANCE_CAP)
                ps = 1.0 / (1.0 + kappa * hatI)
                self._assign_p(pid, ps)
        else:  # layer_mean: normalize within each parameter tensor
            for pid, I in I_map.items():
                hatI = (I / (I.mean() + eps)).clamp(max=IMPORTANCE_CAP)
                ps = 1.0 / (1.0 + kappa * hatI)
                self._assign_p(pid, ps)

    def _assign_p(self, pid, ps):
        for group in self.param_groups:
            for p in group["params"]:
                if id(p) == pid:
                    self.state[p]["p"].copy_(ps)
                    return

    @torch.no_grad()
    def mark_task_boundary(self):
        """Freeze the importance accumulated so far as the protection source.

        In snapshot mode this recomputes p from the frozen importance; in
        live mode it only records the snapshot (for analysis/export) —
        protection keeps using the running importance.
        """
        live = self.param_groups[0]["mode"] == "live"
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p, {})
                if "m" not in st:
                    self._init_state(p)
                st["I_snap"] = st["I"].clone()
        if not live:
            self._refresh_protection(live=False)

    # ------------------------------------------------------------------ #
    # the update                                                         #
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            beta, mu = group["beta"], group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "m" not in st:
                    self._init_state(p)
                g = p.grad

                # 1) firing momentum: m <- beta*m + (1-beta)*|g|
                torch.abs(g, out=st["gabs"])
                st["m"].mul_(beta).add_(st["gabs"], alpha=1.0 - beta)
                # 2) bank the firing into the importance memory:
                #    I <- decay*I + m  (decay=1.0 keeps the bank monotone)
                if group["decay"] != 1.0:
                    st["I"].mul_(group["decay"])
                st["I"].add_(st["m"])
                # 3) protection factor (live mode: every step from running I)
                if group["mode"] == "live":
                    self._refresh_protection(live=True)
                # 4) weight update with per-weight LR eta * p
                if group["base"] == "adam":
                    # Adam decides the per-weight step from the raw gradients;
                    # p scales that step.  (Putting p*g into the moments
                    # instead would be absorbed by Adam's scale-invariant
                    # normalization and protection would vanish.)  p enters
                    # via the denominator — w -= eta*mhat/(denom/p) — so the
                    # final op is exactly torch's addcdiv and the p==1 path
                    # stays bit-identical to torch.optim.Adam.
                    b1, b2 = group["adam_betas"]
                    aeps = group["adam_eps"]
                    st["adam_m"].lerp_(g, 1.0 - b1)
                    st["adam_v"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    st["t"] += 1
                    bc1 = 1.0 - b1 ** st["t"]
                    bc2 = 1.0 - b2 ** st["t"]
                    denom = (st["adam_v"].sqrt() / math.sqrt(bc2)).add_(aeps)
                    torch.div(denom, st["p"], out=st["adam_u"])
                    p.addcdiv_(st["adam_m"], st["adam_u"],
                               value=-group["lr"] / bc1)
                else:
                    st["v"].mul_(mu).addcmul_(g, st["p"], value=1.0)
                    p.add_(st["v"], alpha=-group["lr"])
        return loss

    # ------------------------------------------------------------------ #
    # export helpers                                                     #
    # ------------------------------------------------------------------ #
    def importance(self, snap=True):
        """List of (param, importance tensor) — snapshot if available."""
        key = "I_snap" if snap else "I"
        out = []
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p, {})
                I = st.get(key)
                if I is None:
                    I = st.get("I")
                if I is not None:
                    out.append((p, I.clone()))
        return out


# ---------------------------------------------------------------------- #
# self-tests                                                              #
# ---------------------------------------------------------------------- #
if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(256, 20)
    y = torch.randint(0, 3, (256,))

    def make_model():
        torch.manual_seed(42)
        return torch.nn.Sequential(
            torch.nn.Linear(20, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3))

    def train(opt_cls, **kw):
        torch.manual_seed(0)
        model = make_model()
        opt = opt_cls(model.parameters(), **kw)
        gen = torch.Generator().manual_seed(7)
        for _ in range(50):
            idx = torch.randint(0, 256, (32,), generator=gen)
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
        return model

    def max_param_diff(m_a, m_b):
        return max(
            (a - b).abs().max().item()
            for a, b in zip(m_a.parameters(), m_b.parameters())
        )

    # ---- self-test 1: before the first boundary, FwLR == SGD+momentum --- #
    m_sgd = train(torch.optim.SGD, lr=0.05, momentum=0.9)
    m_fwlr = train(FwLR, lr=0.05, momentum=0.9, beta=0.99, kappa=5.0)
    max_diff = max_param_diff(m_sgd, m_fwlr)
    assert max_diff == 0.0, f"trajectories differ by {max_diff}"
    print(f"self-test 1 OK: before the first boundary, FwLR is bit-identical "
          f"to SGD+momentum (max weight diff = {max_diff})")

    # ---- self-test 2: base="adam" — bit-identical to torch.optim.Adam ---- #
    m_adam = train(torch.optim.Adam, lr=1e-3)
    m_fwlr_adam = train(FwLR, lr=1e-3, base="adam", beta=0.99, kappa=5.0)
    max_diff = max_param_diff(m_adam, m_fwlr_adam)
    assert max_diff == 0.0, f"Adam trajectories differ by {max_diff}"
    print(f"self-test 2 OK: before the first boundary, FwLR(base='adam') is "
          f"bit-identical to torch.optim.Adam (max weight diff = {max_diff})")

    # ---- self-test 3: live+absolute — protection is monotone in own I ---- #
    torch.manual_seed(2)
    w = torch.nn.Parameter(torch.randn(8, 4))
    opt = FwLR([w], lr=0.05, momentum=0.9, beta=0.9, kappa=5.0, mode="live",
               norm="absolute", importance_scale=2.0)
    ps = []
    for _ in range(60):
        w.grad = torch.full_like(w, 1.0)
        opt.step()
        ps.append(float(opt.state[w]["p"].min()))
    w.grad = None
    assert ps[0] < 1.0, "absolute mode must protect weights as soon as they fire"
    assert all(b <= a + 1e-12 for a, b in zip(ps, ps[1:])), \
        "absolute protection must be monotone non-increasing"
    assert ps[-1] < 0.1, \
        "absolute mode must keep contrast: heavy firers get locked hard"
    print(f"self-test 3 OK: live+absolute protection is monotone in the "
          f"weight's own I (p {ps[0]:.3f} -> {ps[-1]:.4f}), boundary-free "
          f"and non-relative")

    # ---- self-test 4: the fade bank converges to a plasticity ceiling ---- #
    # With decay = lambda, a steady firing rate mbar banks at most
    # I* = mbar / (1 - lambda): stale importance fades instead of growing
    # forever.  The monotone bank (decay = 1.0) never stops growing.
    torch.manual_seed(3)
    w_f = torch.nn.Parameter(torch.randn(8, 4))
    opt_f = FwLR([w_f], lr=0.01, beta=0.9, kappa=5.0, mode="live",
                 norm="absolute", importance_scale=2.0, decay=0.9)
    w_m = torch.nn.Parameter(torch.randn(8, 4))
    opt_m = FwLR([w_m], lr=0.01, beta=0.9, kappa=5.0, mode="live",
                 norm="absolute", importance_scale=2.0, decay=1.0)
    for _ in range(400):
        w_f.grad = torch.full_like(w_f, 1.0)
        w_m.grad = torch.full_like(w_m, 1.0)
        opt_f.step()
        opt_m.step()
    w_f.grad = w_m.grad = None
    I_fade = float(opt_f.state[w_f]["I"].mean())
    I_mono = float(opt_m.state[w_m]["I"].mean())
    p_fade = float(opt_f.state[w_f]["p"].mean())
    assert abs(I_fade - 10.0) / 10.0 < 0.05, \
        f"fade bank must converge to I* = mbar/(1-decay) = 10, got {I_fade:.2f}"
    assert I_mono > 50.0, \
        f"monotone bank must keep growing unbounded, got {I_mono:.2f}"
    print(f"self-test 4 OK: with decay=0.9 the bank converges to its "
          f"ceiling I* = mbar/(1-decay) (I = {I_fade:.2f}, p stabilizes at "
          f"{p_fade:.4f}); the monotone bank is already at I = {I_mono:.1f} "
          f"and never stops growing")
