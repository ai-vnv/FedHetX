import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_data_experiment as R
SEEDS = list(range(15))
per_feat = {}
for seed in SEEDS:
    res = R.run(R=5, B=10, seed=seed)
    for f in res['features']:
        d = per_feat.setdefault(f['feature'], {'I2':[], 'flag':[], 'injected':f['injected']})
        d['I2'].append(round(f['I2'],4))
        d['flag'].append(bool(f['flag_cal']))          # calibrated null
        d.setdefault('flag_chi2', []).append(bool(f['flag_fedhetx']))
    print('done seed', seed, flush=True)
summary = {}
for k,d in per_feat.items():
    I2 = np.array(d['I2']); fl = np.array(d['flag'])
    fl_chi2 = np.array(d['flag_chi2'])
    summary[k] = dict(injected=d['injected'], I2_mean=round(float(I2.mean()),3),
                      I2_sd=round(float(I2.std()),3), I2_min=float(I2.min()),
                      I2_max=float(I2.max()), flag_freq=f"{int(fl.sum())}/{len(fl)}",
                      flag_freq_chi2=f"{int(fl_chi2.sum())}/{len(fl_chi2)}")
json.dump({'seeds':SEEDS,'R':5,'B':10,'summary':summary,'raw':per_feat},
          open(os.path.join(os.path.dirname(__file__),'..','results','stability_sweep.json'),'w'), indent=2)
print('\n=== STABILITY over', len(SEEDS), 'seeds (R=5,B=10) ===')
for k,s in summary.items():
    tag='INJ' if s['injected'] else '   '
    print(f"  {k:16s} {tag} I2 mean={s['I2_mean']:.3f} sd={s['I2_sd']:.3f} range=[{s['I2_min']:.3f},{s['I2_max']:.3f}] flagged {s['flag_freq']}")
