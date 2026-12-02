"""
C1: non-tabular benchmark — MNIST, genuine FedAvg, Integrated Gradients.

Addresses the "two small tabular datasets / not really federated / one explainer
family" objections at once:

  * Data      : MNIST (70k images, real benchmark), binary task 0-4 vs 5-9.
  * Clients   : K clients via a Dirichlet(alpha) partition over labels -> genuine
                non-IID, the standard federated benchmark protocol.
  * Model f   : a 784-64-1 MLP trained by ACTUAL FedAvg (local SGD epochs on each
                client, server averages weights by n_k, T rounds). Implemented in
                numpy so gradients are exact and available for IG.
  * Explainer : Integrated Gradients with RANDOM baselines drawn from the data
                ("expected gradients"). This is a third explainer family
                (gradient-based), and the random baseline is what makes it
                stochastic -- i.e. it genuinely has the explainer-noise term xi
                that Definition 1 posits. Reseeding = new baseline draws.
  * Units     : attributions are pooled 4x4 -> 49 superpixels, so the per-feature
                meta-analysis is over interpretable image regions.
  * Ground truth: a covariate shift (added intensity) is injected into ONE
                superpixel region for half the clients, making those regions
                genuinely heterogeneous by construction.

Everything else is the unmodified FedHetX protocol (R reseeds, B bootstraps,
REML per region, Q-test, Benjamini-Hochberg).
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np
from sklearn.datasets import fetch_openml
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimators as E
from calibration import calibrated_flags

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
SHIFT_REGION = 18          # superpixel index (7x7 grid) that receives the shift
SHIFT_AMOUNT = 0.45        # additive intensity on that patch


# ---------------------------------------------------------------- data
def load_mnist(n_sub=14000, seed=0):
    rng = np.random.default_rng(seed)
    d = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
    X = d.data.astype(np.float32) / 255.0
    y = (d.target.astype(int) >= 5).astype(np.float32)   # binary: 0-4 vs 5-9
    idx = rng.choice(len(X), size=n_sub, replace=False)
    return X[idx], y[idx], d.target.astype(int)[idx]


def dirichlet_split(labels10, K, alpha, rng):
    """Standard non-IID federated partition: Dirichlet over the 10 digit classes."""
    idx_by_class = [np.where(labels10 == c)[0] for c in range(10)]
    for a in idx_by_class:
        rng.shuffle(a)
    client_idx = [[] for _ in range(K)]
    for c in range(10):
        p = rng.dirichlet(np.repeat(alpha, K))
        cuts = (np.cumsum(p) * len(idx_by_class[c])).astype(int)[:-1]
        for k, part in enumerate(np.split(idx_by_class[c], cuts)):
            client_idx[k].extend(part.tolist())
    return [np.array(sorted(ci)) for ci in client_idx]


# ---------------------------------------------------------------- model
def init_params(d_in=784, h=64, seed=0):
    rng = np.random.default_rng(seed)
    return dict(W1=(rng.standard_normal((d_in, h)) * np.sqrt(2.0 / d_in)).astype(np.float32),
                b1=np.zeros(h, np.float32),
                W2=(rng.standard_normal((h, 1)) * np.sqrt(2.0 / h)).astype(np.float32),
                b2=np.zeros(1, np.float32))


def forward(P, X):
    z1 = X @ P["W1"] + P["b1"]
    a1 = np.maximum(z1, 0.0)
    z2 = (a1 @ P["W2"] + P["b2"]).ravel()
    return z1, a1, z2


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def local_sgd(P, X, y, epochs, lr, batch, rng):
    P = {k: v.copy() for k, v in P.items()}
    n = len(X)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, batch):
            b = perm[s:s + batch]
            Xb, yb = X[b], y[b]
            z1, a1, z2 = forward(P, Xb)
            p = sigmoid(z2)
            dz2 = ((p - yb) / len(b)).astype(np.float32)[:, None]      # (B,1)
            gW2 = a1.T @ dz2
            gb2 = dz2.sum(0)
            da1 = dz2 @ P["W2"].T
            dz1 = da1 * (z1 > 0)
            gW1 = Xb.T @ dz1
            gb1 = dz1.sum(0)
            P["W1"] -= lr * gW1; P["b1"] -= lr * gb1
            P["W2"] -= lr * gW2; P["b2"] -= lr * gb2
    return P


def fedavg(clients_X, clients_y, T=25, epochs=1, lr=0.1, batch=64, seed=0):
    rng = np.random.default_rng(seed)
    P = init_params(seed=seed)
    ns = np.array([len(y) for y in clients_y], dtype=np.float64)
    for t in range(T):
        locals_ = [local_sgd(P, Xc, yc, epochs, lr, batch, rng)
                   for Xc, yc in zip(clients_X, clients_y)]
        P = {k: np.average(np.stack([lp[k] for lp in locals_]), axis=0,
                           weights=ns).astype(np.float32) for k in P}
    return P


def accuracy(P, X, y):
    _, _, z2 = forward(P, X)
    return float(((sigmoid(z2) > 0.5).astype(np.float32) == y).mean())


# ---------------------------------------------------------------- explainer
def input_grad(P, X):
    """d(logit)/dX for the 784-64-1 MLP (exact, manual backprop)."""
    z1, a1, z2 = forward(P, X)
    da1 = np.broadcast_to(P["W2"].T, (len(X), P["W2"].shape[0]))   # (n,h)
    dz1 = da1 * (z1 > 0)
    return dz1 @ P["W1"].T                                          # (n,784)


def integrated_gradients(P, X, baselines, steps=16):
    """
    IG with a per-example random baseline (expected-gradients style).
    Randomness in the baseline draw is the explainer-noise source.
    """
    total = np.zeros_like(X)
    for s in range(steps):
        alpha = (s + 0.5) / steps
        pts = baselines + alpha * (X - baselines)
        total += input_grad(P, pts)
    return (X - baselines) * total / steps


def region_attr(ig):
    """Pool |IG| 28x28 -> 7x7 superpixels (4x4 mean)."""
    a = np.abs(ig).reshape(-1, 28, 28)
    a = a.reshape(-1, 7, 4, 7, 4).mean(axis=(2, 4))
    return a.reshape(-1, 49).mean(axis=0)          # mean over images -> (49,)


def phi_stat(P, X, pool, steps, seed):
    rng = np.random.default_rng(seed)
    bl = pool[rng.integers(0, len(pool), size=len(X))]      # random baselines
    return region_attr(integrated_gradients(P, X, bl, steps))


# ---------------------------------------------------------------- experiment
def shift_images(X, region, amount):
    """Add intensity to one 4x4 superpixel region (a genuine covariate shift)."""
    r, c = divmod(region, 7)
    img = X.reshape(-1, 28, 28).copy()
    img[:, r*4:(r+1)*4, c*4:(c+1)*4] = np.clip(
        img[:, r*4:(r+1)*4, c*4:(c+1)*4] + amount, 0, 1)
    return img.reshape(-1, 784)


def run(K=10, alpha=0.5, per_client=48, R=3, B=6, steps=16, T=25,
        shift_frac=0.5, seed=0):
    rng = np.random.default_rng(seed)
    X, y, lab10 = load_mnist(seed=seed)
    parts = dirichlet_split(lab10, K, alpha, rng)
    parts = [p for p in parts if len(p) >= 120][:K]
    K = len(parts)
    shift_clients = set(rng.choice(K, size=int(K * shift_frac), replace=False).tolist())

    # apply the client's covariate shift to its OWN data before training too,
    # so the shift is a real property of that client's environment
    cX, cy = [], []
    for k, p in enumerate(parts):
        Xk = X[p]
        if k in shift_clients:
            Xk = shift_images(Xk, SHIFT_REGION, SHIFT_AMOUNT)
        cX.append(Xk); cy.append(y[p])

    t0 = time.time()
    P = fedavg(cX, cy, T=T, seed=seed)
    allX = np.concatenate(cX); ally = np.concatenate(cy)
    acc = accuracy(P, allX, ally)
    print(f"  FedAvg done: K={K} rounds={T} acc={acc:.3f} ({time.time()-t0:.1f}s)", flush=True)

    pool = allX[rng.choice(len(allX), size=64, replace=False)]   # baseline pool
    d = 49
    Y = np.zeros((K, d)); Vh = np.zeros((K, d))
    Sig = np.zeros((K, d)); Om = np.zeros((K, d))
    for k in range(K):
        base = cX[k]
        take = min(per_client, len(base))
        sel = base[rng.choice(len(base), take, replace=False)]
        rs = np.array([phi_stat(P, sel, pool, steps, 1000*k+r) for r in range(R)])
        phibar = rs.mean(0); om = rs.var(0, ddof=1) if R > 1 else np.zeros(d)
        bt = np.array([phi_stat(P, base[rng.choice(len(base), take, replace=True)],
                                pool, steps, 7000*k+b) for b in range(B)])
        tot = bt.var(0, ddof=1) if B > 1 else np.zeros(d)
        Vh[k] = np.maximum(np.maximum(0, tot - om) + om/R, 1e-12); Y[k] = phibar
        Sig[k] = np.maximum(0, tot - om); Om[k] = om
        print(f"  client {k+1}/{K} n={len(base)} shift={k in shift_clients} "
              f"({time.time()-t0:.1f}s)", flush=True)

    # Magnitude scale: attributions differ by orders of magnitude across regions
    # (background pixels are ~0). I^2 and Q are SCALE-FREE, so they will happily
    # declare significant heterogeneity in regions whose attribution is
    # practically zero. We therefore record the attribution magnitude and mark
    # regions that are negligible relative to the strongest region; these flags
    # are statistically real but not actionable (cf. Ruecker et al. on reading
    # I^2 without tau^2).
    mag = np.array([float(np.mean(Y[:, j])) for j in range(d)])
    mag_max = float(mag.max()) if mag.max() > 0 else 1.0
    NEG = 0.05          # region is "negligible" below 5% of the strongest region

    feats, pv = [], []
    for j in range(d):
        t2 = E.reml_tau2(Y[:, j], Vh[:, j]); vb = float(np.mean(Vh[:, j]))
        denom = t2 + vb
        # guard the 0/0 case: dead regions have both components ~0 -> I^2 undefined
        I2 = (t2/denom) if denom > 1e-18 else 0.0
        _, _, pQ = E.cochran_Q(Y[:, j], Vh[:, j]) if vb > 1e-18 else (0.0, K-1, 1.0)
        feats.append(dict(region=j, I2=I2, tau2=float(t2),
                          magnitude=float(mag[j]), rel_magnitude=float(mag[j]/mag_max),
                          negligible=bool(mag[j] < NEG*mag_max),
                          naive=float(np.std(Y[:, j], ddof=1)),
                          pQ=pQ, injected=(j == SHIFT_REGION))); pv.append(pQ)
    p = np.array(pv); m = p.size; o = np.argsort(p)
    adj = np.empty(m); adj[o] = np.clip(np.minimum.accumulate(
        (p[o]*m/np.arange(1, m+1))[::-1])[::-1], 0, 1)
    for f_, pa in zip(feats, adj):
        f_["p_adj"] = float(pa); f_["flag"] = bool(pa <= 0.05)
    cal = calibrated_flags(Y, Sig, Om, R, B, alpha=0.05, seed=0)
    for j, f_ in enumerate(feats):
        f_["p_cal"] = float(cal["p_cal"][j])
        f_["p_adj_cal"] = float(cal["p_adj_cal"][j])
        f_["flag_cal"] = bool(cal["flag_cal"][j])
    return dict(config=dict(dataset="mnist", model="FedAvg-MLP(784-64-1)",
                            explainer="IntegratedGradients(random baselines)",
                            K=K, alpha=alpha, rounds=T, acc=acc, R=R, B=B,
                            steps=steps, shift_region=SHIFT_REGION,
                            shift_clients=sorted(shift_clients)),
                features=feats, runtime_s=time.time()-t0,
                Y=Y.tolist(), Vhat=Vh.tolist(),
                Sigma=Sig.tolist(), Omega=Om.tolist())


if __name__ == "__main__":
    r = run()
    json.dump(r, open(os.path.join(RES, "mnist_fedavg_ig.json"), "w"), indent=2)
    F = r["features"]
    fl = [f for f in F if f["flag"]]
    fl_mat = [f for f in fl if not f["negligible"]]
    inj = [f for f in F if f["injected"]][0]
    print(f"\nFedAvg-MLP acc={r['config']['acc']:.3f}  runtime={r['runtime_s']:.0f}s")
    print(f"INJECTED region {SHIFT_REGION}: I2={inj['I2']:.3f} p_adj={inj['p_adj']:.2e} "
          f"flag={inj['flag']}  rel_magnitude={inj['rel_magnitude']:.2f}  "
          f"naive_rank={1+sorted([-f['naive'] for f in F]).index(-inj['naive'])}/49")
    print(f"\nregions flagged (raw)                    : {len(fl)}/49")
    print(f"  of which NEGLIGIBLE magnitude (<5% max): {len(fl)-len(fl_mat)}"
          f"   <- statistically real, not actionable")
    print(f"  flagged AND materially large            : {len(fl_mat)}/49")
    print(f"\ntop-6 by I2 (region, I2, rel_mag, flag, negligible):")
    for f in sorted(F, key=lambda f: -f["I2"])[:6]:
        print(f"   {f['region']:>2}  I2={f['I2']:.2f}  rel_mag={f['rel_magnitude']:.3f}  "
              f"flag={str(f['flag']):>5}  negligible={f['negligible']}")
    print(f"\ntop-6 by MAGNITUDE (what an analyst would actually look at):")
    for f in sorted(F, key=lambda f: -f["magnitude"])[:6]:
        print(f"   {f['region']:>2}  rel_mag={f['rel_magnitude']:.2f}  I2={f['I2']:.2f}  "
              f"p_adj={f['p_adj']:.1e}  flag={f['flag']}"
              f"{'   <- INJECTED' if f['injected'] else ''}")
