"""
Genuinely-trained FedAvg model (addresses "f is centrally trained, relabelled").

We run real FedAvg: occupation clients each do local SGD on their own non-IID
data; the server averages client weights by n_k over T rounds. The resulting
GLOBAL model f is then audited exactly as before (per-client KernelSHAP +
FedHetX). This replaces the centrally-trained HistGB with an actual federated
optimisation, so the explanation setting matches the paper's premise.
"""
from __future__ import annotations
import os, json, time, sys
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
import shap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimators as E
from calibration import calibrated_flags

FEATS = ["age", "education-num", "hours-per-week", "capital-gain",
         "capital-loss", "workclass", "marital-status", "sex"]
CAT = ["workclass", "marital-status", "sex"]
SHIFT = ["hours-per-week", "education-num"]


def load():
    d = fetch_openml("adult", version=2, as_frame=True, parser="auto")
    X = d.data[FEATS].copy()
    occ = d.data["occupation"].astype(str)
    y = d.target.astype(str).str.contains(">50K").astype(int).values
    mask = (~X.isna().any(axis=1)).values & (occ != "?").values
    X, y, occ = X[mask], y[mask], occ[mask]
    enc = OrdinalEncoder()
    X[CAT] = enc.fit_transform(X[CAT].astype(str))
    return X.astype(float).reset_index(drop=True), y, occ.reset_index(drop=True)


def sigmoid(z): return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fedavg(clients_X, clients_y, T=40, E_local=5, lr=0.1, l2=1e-3, seed=0):
    """Real FedAvg for logistic regression. Returns global weights (d+1,)."""
    rng = np.random.default_rng(seed)
    d = clients_X[0].shape[1]
    w = np.zeros(d + 1)
    ns = np.array([len(y) for y in clients_y]); Ntot = ns.sum()
    for t in range(T):
        client_w = []
        for Xc, yc in zip(clients_X, clients_y):
            wl = w.copy()
            Xb = np.hstack([Xc, np.ones((len(Xc), 1))])
            for _ in range(E_local):
                p = sigmoid(Xb @ wl)
                grad = Xb.T @ (p - yc) / len(yc) + l2 * wl
                wl = wl - lr * grad
            client_w.append(wl)
        w = np.average(np.array(client_w), axis=0, weights=ns)  # FedAvg averaging
    return w


def run(K_max=10, per_client=25, background=30, m=100, R=3, B=6,
        shift_scale=1.8, shift_frac=0.5, seed=0, plant_seed=None):
    # plant_seed fixes WHICH clients are shifted; None draws them from `seed`.
    rng = np.random.default_rng(seed)
    X, y, occ = load()
    scaler = StandardScaler().fit(X.values)
    Xs = scaler.transform(X.values)
    counts = occ.value_counts()
    clients = list(counts.index[:K_max])
    cidx = {c: np.where(occ.values == c)[0] for c in clients}
    clients_X = [Xs[cidx[c]] for c in clients]
    clients_y = [y[cidx[c]] for c in clients]

    w = fedavg(clients_X, clients_y, seed=seed)
    Xb_all = np.hstack([Xs, np.ones((len(Xs), 1))])
    acc = float(((sigmoid(Xb_all @ w) > 0.5).astype(int) == y).mean())

    f = lambda A: sigmoid(np.hstack([A, np.ones((len(A), 1))]) @ w)
    bg = shap.kmeans(Xs, background)
    explainer = shap.KernelExplainer(f, bg)

    shift_clients = set(rng.choice(clients, size=int(len(clients) * shift_frac), replace=False))
    if plant_seed is not None:
        shift_clients = set(np.random.default_rng(plant_seed).choice(
            clients, size=int(len(clients) * shift_frac), replace=False))
    shift_cols = [FEATS.index(s) for s in SHIFT]

    def mabs(A, seed_):
        np.random.seed(seed_)
        sv = explainer.shap_values(A, nsamples=m, silent=True)
        sv = np.asarray(sv[1] if isinstance(sv, list) else sv)
        if sv.ndim == 3: sv = sv[:, :, -1]
        return np.abs(sv).mean(axis=0)

    d = len(FEATS)
    Y = np.zeros((len(clients), d)); Vh = np.zeros((len(clients), d))
    Sig = np.zeros((len(clients), d)); Om = np.zeros((len(clients), d))
    t0 = time.time()
    for ci, c in enumerate(clients):
        base = Xs[cidx[c]]
        def sh(A):
            A = A.copy()
            if c in shift_clients:
                for col in shift_cols: A[:, col] = A[:, col] + shift_scale
            return A
        take = min(per_client, len(base))
        Xe = sh(base[rng.choice(len(base), take, replace=False)])
        rs = np.array([mabs(Xe, 1000 * ci + r) for r in range(R)])
        phibar = rs.mean(0); om = rs.var(0, ddof=1) if R > 1 else np.zeros(d)
        bt = np.array([mabs(sh(base[rng.choice(len(base), take, replace=True)]), 7000 * ci + b)
                       for b in range(B)])
        tot = bt.var(0, ddof=1) if B > 1 else np.zeros(d)
        Vh[ci] = np.maximum(np.maximum(0, tot - om) + om / R, 1e-10); Y[ci] = phibar
        Sig[ci] = np.maximum(0, tot - om); Om[ci] = om
        print(f"  client {ci+1}/{len(clients)} {c} shift={c in shift_clients} ({time.time()-t0:.1f}s)", flush=True)

    feats, pv = [], []
    for j in range(d):
        t2 = E.reml_tau2(Y[:, j], Vh[:, j]); vb = float(np.mean(Vh[:, j]))
        I2 = t2 / (t2 + vb) if t2 + vb > 0 else 0.0
        _, _, pQ = E.cochran_Q(Y[:, j], Vh[:, j])
        feats.append(dict(feature=FEATS[j], I2=I2, naive=float(np.std(Y[:, j], ddof=1)),
                          pQ=pQ, injected=FEATS[j] in SHIFT)); pv.append(pQ)
    p = np.array(pv); mm = p.size; o = np.argsort(p)
    adj = np.empty(mm); adj[o] = np.clip(np.minimum.accumulate((p[o] * mm / np.arange(1, mm + 1))[::-1])[::-1], 0, 1)
    for f_, pa in zip(feats, adj): f_["p_adj"] = float(pa); f_["flag"] = bool(pa <= 0.05)
    cal = calibrated_flags(Y, Sig, Om, R, B, alpha=0.05, seed=0)
    for j, f_ in enumerate(feats):
        f_["p_cal"] = float(cal["p_cal"][j])
        f_["p_adj_cal"] = float(cal["p_adj_cal"][j])
        f_["flag_cal"] = bool(cal["flag_cal"][j])
    return dict(config=dict(model="FedAvg-LogReg", rounds=40, acc=acc, K=len(clients),
                            R=R, B=B, shift_clients=sorted(shift_clients)),
                features=feats, runtime_s=time.time() - t0,
                Y=Y.tolist(), Vhat=Vh.tolist(),
                Sigma=Sig.tolist(), Omega=Om.tolist())


if __name__ == "__main__":
    r = run()
    json.dump(r, open(os.path.join(os.path.dirname(__file__), "..", "results", "fedavg.json"), "w"), indent=2)
    print(f"\nFedAvg global model acc={r['config']['acc']:.3f}")
    for f in r["features"]:
        tag = "INJ" if f["injected"] else "   "
        print(f"  {f['feature']:16s} {tag} I2={f['I2']:.3f} naive={f['naive']:.4f} p_adj={f['p_adj']:.4f} flag={f['flag']}")
