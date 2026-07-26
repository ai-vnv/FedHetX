# FedHetX interactive dashboard

A self-contained, offline companion to the paper. It renders eight interactive
"stations" that mirror the paper's argument (thesis → non-identifiability →
protocol → Q1 → Q2 → replication budget → real data & honest scope → vision
audit). **Every number is pulled from the released `results/*.json` run files**, so
the figures stay in lockstep with the experiments.

## Run it locally

No server, no internet, no dependencies to view it:

```
# just open the built file in any browser
dashboard/index.html      # double-click it, or drag it into a browser tab
```

That's it. The page inlines its own data, styles, and scripts, and works from
`file://`.

## Rebuild it from the results

If you rerun experiments (or edit the layout in `template.html`), regenerate the
page:

```bash
cd dashboard
python build.py
```

`build.py` reads `../results/*.json`, extracts just the fields each panel needs,
injects them into `template.html`, and writes a fresh self-contained `index.html`.
Only Python 3 standard library is required (`json`, no third-party packages).

Options:

```bash
python build.py --results /path/to/results   # point at a different results dir
python build.py --out mypage.html            # write somewhere else
```

## Files

| File | What it is |
|---|---|
| `index.html` | The built dashboard — open this. Self-contained, ~80 KB. |
| `template.html` | Source layout/CSS/JS with a `/*__DATA__*/` placeholder. |
| `build.py` | Reads `results/*.json` → injects data → writes `index.html`. |
| `README.md` | This file. |

## Which run file feeds which panel

| Station | Source file(s) |
|---|---|
| 00 Thesis (hero metrics + decomposition strip) | `q1.json`, `oracle_i2_adult.json`, `e8_cost.json` |
| 01 Non-identifiability | analytic (illustrates Proposition 1) |
| 02 Protocol / cost | `e8_cost.json` |
| 03 Recovery (Q1 table) | `q1.json`, `q1_bayes.json` |
| 04 Small-K (Q2) | `q2.json` |
| 05 Replication budget | `rb.json` |
| 06 Real data & scope (scatter + forest + target selector) | `oracle_i2_adult.json`, `adult_real.json`, `adult_natural.json`, `adult_kruskal.json`, `heart_natural.json`, `oracle_i2_heart.json`, `bank.json`, `oracle_i2_bank.json` |
| 07 Vision audit | `mnist_fedavg_ig.json` |

## Regenerating the real-data cells (needs a SHAP env)

Most panels read pre-computed JSON, so `build.py` needs no heavy deps. Two of the
station-06 cells were produced by fresh 5-seed runs and can be regenerated:

```bash
# from fedhetx/ , in an env with numpy<2 + shap (KernelSHAP needs numpy 1.x):
python adult_kruskal.py     # -> results/adult_kruskal.json    (Adult input-space, ~4 min)
python bank_oracle_i2.py    # -> results/oracle_i2_bank.json   (Bank signal-fraction, ~23 min)
python heart_oracle_i2.py   # -> results/oracle_i2_heart.json  (Heart signal-fraction, ~14 min)
```

They all parallelize across seeds (`N_SEEDS`, `N_JOBS` env vars) and run fastest
thread-pinned (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`),
which stops five workers oversubscribing six cores. Install the pinned
environment with `pip install -r ../fedhetx/requirements.txt` — numpy must stay
`<2` and shap must be `0.44.0`, or the numbers will not match.

Equivalently, from the repository root: `make grid`.

## Notes

- **Themes.** Follows your OS light/dark setting; the ◐ button in the sidebar
  toggles it. Both themes are hand-tuned; the categorical palette is
  colorblind-safe.
- **Honest scope.** Station 06's target selector deliberately shows the datasets
  and audit targets on which naive dispersion beats FedHetX (raw magnitude on
  Adult/Heart/Bank), matching the paper's honest-scope discussion — the dashboard
  does not oversell.
- **On the Q3 scatter,** the naive series is *rescaled* magnitude (labeled as such)
  so both series share one axis; it shows naive not tracking the diagonal, which
  is the point.
- **Double-blind.** The page is a single offline file with no external calls — safe
  to bundle in an anonymized supplement. Do not attach a *named* hosted link before
  acceptance.
