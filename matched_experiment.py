from pathlib import Path
import sys, csv, os
os.environ["OPENBLAS_NUM_THREADS"]="1"
root=Path(__file__).resolve().parent
root=root/'results'/'comparison'
import numpy as np, cv2
from fabric.synthetic import make_case, make_nonperiodic_case
from fabric.processing import process_image,ProcessParams,_to_lab_l,_from_lab_l
from fabric.metrics import synthetic_metrics,luminance,_rmse
from concurrent.futures import ProcessPoolExecutor
cv2.setNumThreads(1)
def run(pair):
    kind,seed=pair
    c=make_case(seed,size=384) if kind=='standard' else make_nonperiodic_case(kind,seed=seed,size=384)
    x=c.composite
    def process(method,s):
        return process_image(x,ProcessParams(method=method,strength=s),analysis=False)
    full=process('full',.9)
    f=synthetic_metrics(c,x,full.rgb)
    local=process('local',1.)
    lab,l=_to_lab_l(x)
    bg=c.background_mask
    def trial(s):
        y=_from_lab_l(lab,l-np.clip(s*local.confidence,0,1)*local.texture)
        return 20*np.log10(f['bg_rmse_in']/_rmse(luminance(y)[bg],c.clean[bg]))-f['bg_suppression_db']
    lo,hi=0.,1.
    candidates=[(abs(trial(hi)),hi)]
    for i in range(11):
        s=(lo+hi)/2
        d=trial(s)
        candidates.append((abs(d),s))
        if d<0: lo=s
        else: hi=s
    s=min(candidates)[1]
    a=synthetic_metrics(c,x,process('local',s).rgb)
    delta=a['bg_suppression_db']-f['bg_suppression_db']
    row=dict(kind=kind,seed=seed,local_strength=s,gap_db=delta,matched=int(abs(delta)<=.05))
    for name,m in [('local',a),('full',f)]:
        for k in ['bg_suppression_db','target_amp','target_corr','target_rmse','patch_amp','patch_corr']:
            row[name+'_'+k]=m[k]
    return row
if __name__=='__main__':
    root.mkdir(parents=True,exist_ok=True)
    tasks=[('standard',i) for i in range(5000,5240)]+[(k,i) for k in ['warped_weave','irregular_slub','aperiodic_felt','weak_knit'] for i in range(101,121)]
    with ProcessPoolExecutor(5) as pool, (root/'matched.csv').open('w',newline='') as out:
        for i,r in enumerate(pool.map(run,tasks)):
            if not i:
                w=csv.DictWriter(out,fieldnames=r);w.writeheader()
            w.writerow(r)
            if i%20==0:out.flush(); print(i,flush=True)
