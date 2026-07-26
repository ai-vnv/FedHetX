import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_data_experiment as R
rows=[]
for seed in [0,1,2,3,4]:
    for (r,b) in [(3,6),(5,10)]:
        res=R.run(R=r,B=b,seed=seed)
        cg=[f for f in res['features'] if f['feature']=='capital-gain'][0]
        rows.append((seed,r,b,round(cg['I2'],3),cg['flag_fedhetx'],round(cg['p_adj'],4)))
        print(f"seed={seed} R={r} B={b}  capital-gain I2={cg['I2']:.3f} flag={cg['flag_fedhetx']} p_adj={cg['p_adj']:.4f}", flush=True)
json.dump(rows, open(os.path.join(os.path.dirname(__file__),'..','results','cg_sweep.json'),'w'), indent=2)
