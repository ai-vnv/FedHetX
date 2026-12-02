import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_data_experiment as R
def flags(res):
    return {f['feature']: (f['flag_fedhetx'], round(f['I2'],3)) for f in res['features']}
r36 = R.run(R=3, B=6); r510 = R.run(R=5, B=10)
f36, f510 = flags(r36), flags(r510)
print("feature           R3B6              R5B10")
agree=0; tot=0
for k in f36:
    a,b=f36[k],f510[k]; tot+=1; agree+=(a[0]==b[0])
    mark='' if a[0]==b[0] else '  <-- FLIP'
    print(f"  {k:16s} flag={str(a[0]):5s} I2={a[1]:.3f}   flag={str(b[0]):5s} I2={b[1]:.3f}{mark}")
print(f"\nverdict agreement: {agree}/{tot}")
json.dump({'R3B6':{k:list(v) for k,v in f36.items()},'R5B10':{k:list(v) for k,v in f510.items()},'agreement':f'{agree}/{tot}'}, open(os.path.join(os.path.dirname(__file__),'..','results','rb_check.json'),'w'), indent=2)
