#!/usr/bin/env python3
"""
build.py - regenerate the FedHetX dashboard from the released run files.

Reads results/*.json, extracts exactly the fields each panel needs, and injects
them into template.html to produce a single self-contained index.html that runs
locally (just open it in a browser - no server, no internet).

Usage (from anywhere):
    python build.py
    python build.py --results /path/to/results --out index.html

Every number the dashboard shows is pulled straight from these files, so the
figures stay in lockstep with the experiments: rerun the experiments, rerun
build.py, reload the page.
"""
from __future__ import annotations
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def find_results(explicit: str | None) -> str:
    """Locate the results/ directory."""
    candidates = []
    if explicit:
        candidates.append(explicit)
    candidates += [
        os.path.join(HERE, "..", "results"),   # dashboard/ lives next to results/
        os.path.join(HERE, "results"),
        os.path.join(os.getcwd(), "results"),
    ]
    for c in candidates:
        if os.path.isdir(c) and os.path.exists(os.path.join(c, "q1.json")):
            return os.path.abspath(c)
    sys.exit("ERROR: could not find results/ (looked for q1.json). "
             "Pass --results <dir>.")


def extract(RES: str) -> dict:
    def L(name):
        with open(os.path.join(RES, name), encoding="utf-8") as fh:
            return json.load(fh)

    out: dict = {}

    # ---- Q1 recovery table (+ Bayesian comparator) ----
    q1 = L("q1.json"); rows = q1["rows"]
    def row(name, d):
        return dict(method=name, bias=d["bias"], bias_sd=d.get("bias_sd"),
                    rmse=d["rmse"], rmse_sd=d.get("rmse_sd"),
                    auroc=d["auroc"], auroc_sd=d.get("auroc_sd"))
    order = ["Naive dispersion", "Size regression", "FedHetX-DL", "FedHetX-REML"]
    q1rows = [row(n, rows[n]) for n in order if n in rows]
    try:
        bay = L("q1_bayes.json")["rows"]["Bayes (post. mean)"]
        q1rows.append(row("Bayesian RE", bay))
    except Exception:
        pass
    if "Oracle v_k" in rows:
        q1rows.append(row("Oracle v_k", rows["Oracle v_k"]))
    out["q1"] = dict(config=q1["config"], rows=q1rows)

    # ---- Q2 small-K ----
    q2 = L("q2.json")
    out["q2"] = dict(Ks=q2["config"]["Ks"], trunc=q2["trunc"], cover=q2["cover"],
                     mu_cover_kh=q2["mu_cover_kh"], mu_cover_wald=q2["mu_cover_wald"],
                     config=q2["config"])

    # ---- (R,B) replication budget ----
    rb = L("rb.json")
    out["rb"] = dict(rows=[{k: r[k] for k in ("R", "B", "min_rb", "abs_bias", "rmse")}
                           for r in rb["rows"]])

    # ---- Q3 Adult: FedHetX I2 vs the high-budget reference signal fraction ----
    oi = L("oracle_i2_adult.json")
    out["q3_adult"] = dict(
        tracking=oi["multiseed"],
        features=[dict(feature=f["feature"], oracle_I2=f["oracle_I2"],
                       I2_hat=f["I2_hat"], naive=f["naive"], tau2_hat=f["tau2_hat"])
                  for f in oi["features"]])

    # ---- Forest plot: Adult injected-shift audit, per-feature I2 with 95% CI ----
    ar = L("adult_real.json")
    out["forest"] = dict(
        shift_features=ar["config"].get("shift_features", []),
        acc=ar["config"].get("acc_heldout"),
        features=[dict(feature=f["feature"], I2=f["I2"], lo=f["I2lo"], hi=f["I2hi"],
                       injected=f["injected"], flag=f.get("flag_fedhetx"),
                       p_adj=f.get("p_adj"), naive_norm=f.get("naive_norm"))
                  for f in ar["features"]])

    # ---- Cross-dataset target dependence (the honest scope panel) ----
    def opt(name):
        """Load an optional results file; return {} if it isn't there yet."""
        p = os.path.join(RES, name)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                return json.load(fh)
        return {}

    an = L("adult_natural.json"); hn = L("heart_natural.json"); bk = L("bank.json")
    ak = opt("adult_kruskal.json")      # Adult input-space (Kruskal-Wallis H)
    ob = opt("oracle_i2_bank.json")     # Bank signal-fraction (fair oracle I2)
    oh = opt("oracle_i2_heart.json")    # Heart signal-fraction (fair oracle I2)
    adult = dict(K=10,
                 mag_fed=an["multiseed"]["mean"]["I2_vs_oracle"],
                 mag_naive=an["multiseed"]["mean"]["naive_vs_oracle"],
                 sig_fed=oi["multiseed"]["FedHetX_I2_vs_oracle_I2"]["mean"],
                 sig_naive=oi["multiseed"]["naive_vs_oracle_I2"]["mean"])
    if ak:
        adult["inp_fed"] = ak["multiseed"]["mean"]["I2_vs_kruskal"]
        adult["inp_naive"] = ak["multiseed"]["mean"]["naive_vs_kruskal"]
    bank = dict(K=11,
                mag_fed=bk["natural"]["tracking_mean"]["I2_vs_oracle"],
                mag_naive=bk["natural"]["tracking_mean"]["naive_vs_oracle"],
                inp_fed=bk["natural"]["tracking_mean"]["I2_vs_kruskal"],
                inp_naive=bk["natural"]["tracking_mean"]["naive_vs_kruskal"])
    if ob:
        bank["sig_fed"] = ob["multiseed"]["FedHetX_I2_vs_oracle_I2"]["mean"]
        bank["sig_naive"] = ob["multiseed"]["naive_vs_oracle_I2"]["mean"]
    heart = dict(K=4,
                 mag_fed=hn["multiseed"]["tracking_spearman_mean"]["I2_vs_oracle"],
                 mag_naive=hn["multiseed"]["tracking_spearman_mean"]["naive_vs_oracle"],
                 inp_fed=hn["multiseed"]["tracking_spearman_mean"]["I2_vs_kruskal"],
                 inp_naive=hn["multiseed"]["tracking_spearman_mean"]["naive_vs_kruskal"])
    if oh:
        heart["sig_fed"] = oh["multiseed"]["FedHetX_I2_vs_oracle_I2"]["mean"]
        heart["sig_naive"] = oh["multiseed"]["naive_vs_oracle_I2"]["mean"]
    out["targets"] = dict(adult=adult, heart=heart, bank=bank)

    # ---- MNIST vision audit ----
    mn = L("mnist_fedavg_ig.json")
    out["mnist"] = dict(
        config={k: mn["config"][k] for k in ("acc", "alpha", "rounds",
                "shift_region", "shift_clients", "K")},
        regions=[dict(region=f["region"], I2=f["I2"], magnitude=f["magnitude"],
                      rel_magnitude=f.get("rel_magnitude", 0), naive=f["naive"],
                      injected=f["injected"], flag=f["flag"], p_adj=f.get("p_adj"))
                 for f in mn["features"]])

    # ---- communication / cost ----
    out["cost"] = L("e8_cost.json")

    # ---- genuinely-federated FedAvg audit (used for a hero stat) ----
    fa = L("fedavg.json")
    out["fedavg"] = dict(acc=fa["config"]["acc"], rounds=fa["config"]["rounds"],
                         features=[dict(feature=f["feature"], I2=f["I2"],
                                        injected=f["injected"], flag=f["flag"])
                                   for f in fa["features"]])
    return out


def main():
    ap = argparse.ArgumentParser(description="Build the FedHetX dashboard.")
    ap.add_argument("--results", default=None, help="path to results/ directory")
    ap.add_argument("--template", default=os.path.join(HERE, "template.html"))
    ap.add_argument("--out", default=os.path.join(HERE, "index.html"))
    a = ap.parse_args()

    RES = find_results(a.results)
    print(f"[build] results:  {RES}")
    data = extract(RES)

    with open(a.template, encoding="utf-8") as fh:
        html = fh.read()
    token = "/*__DATA__*/"
    if token not in html:
        sys.exit(f"ERROR: placeholder {token} not found in {a.template}")
    payload = json.dumps(data, separators=(",", ":"))
    html = html.replace(token, payload)

    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(html)
    kb = len(html) / 1024
    print(f"[build] template: {a.template}")
    print(f"[build] wrote:    {a.out}  ({kb:.0f} KB, self-contained)")
    print(f"[build] panels:   {', '.join(data.keys())}")
    print("[build] done. Open index.html in any browser.")


if __name__ == "__main__":
    main()
