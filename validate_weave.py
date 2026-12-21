from pathlib import Path
import csv, os, hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np, cv2
from PIL import Image
from fabric.processing import ProcessParams, process_image, _to_lab_l
from fabric.directional import coherent, render
from fabric.variants import candidates
from fabric.synthetic import make_case
from fabric.spectrum import band_energy
from fabric.metrics import synthetic_metrics, luminance

cv2.setNumThreads(1)
root=Path(__file__).resolve().parent
folder=root/'results'/'comparison'
base=Path(os.environ.get('FABRIC_DATA',root/'data'/'public'))
def process(x):
    return process_image(x,ProcessParams(method='full',strength=.9),analysis=False)
def production(t,p,w):
    return coherent(t,p,w,repeat=True)
def added(x,r):
    return render(x,r,coherent(r.texture,r.peaks,r.protection),.85,.9)
def write(name,rows):
    with (folder/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def methods(x,r):
    m=candidates(r)
    assert np.array_equal(m['repeat'],production(r.texture,r.peaks,r.protection))
    m['half']=.5*m['direction']
    return {'original':r.rgb,**{k:render(x,r,v,.85,.9) for k,v in m.items()}}
def work3(row):
    i=int(row['id'])
    if hashlib.sha256((base/row['path']).read_bytes()).hexdigest()!=row['sha256']: raise ValueError(row['path'])
    x=np.asarray(Image.open(base/row['path']).convert('RGB'),dtype='f')/255
    r=process(x)
    outputs=methods(x,r)
    assert np.array_equal(outputs['direction'],added(x,r))
    def e(a):return band_energy(_to_lab_l(a)[1],r.peaks,ProcessParams().notch_sigma,500)
    energy=e(x)
    rec={k:dict(id=i,method=k,db=10*np.log10(energy/max(e(v),1e-12)) if energy else np.nan,parallel=np.nan,oblique=np.nan) for k,v in outputs.items()}
    if r.peaks:
        for mode,offset in [('parallel',90),('oblique',135)]:
            angle=np.deg2rad(r.peaks[0]['angle']+offset)
            vec=np.rint(65*np.array([np.cos(angle),np.sin(angle)])).astype(int)
            mask=np.zeros(x.shape[:2],'uint8')
            cv2.line(mask,tuple(250-vec),tuple(250+vec),255,2,cv2.LINE_AA)
            m=cv2.GaussianBlur(mask.astype('f')/255,(7,7),.8)
            z=np.clip(x+(.18 if i%2==0 else -.18)*m[:,:,None],0,1)
            t=luminance(z)-luminance(x)
            for k,v in methods(z,process(z)).items():
                diff=luminance(v)-luminance(outputs[k])
                rec[k][mode]=float((diff*t).sum()/(t*t).sum())
    return list(rec.values())
def synth(s):
    c=make_case(s,size=384); x=c.composite
    rows=[]
    for k,y in methods(x,process(x)).items():
        a=synthetic_metrics(c,x,y)
        rows.append(dict(seed=s,method=k,db=a['bg_suppression_db'],rmse=a['target_rmse'],patch_error=abs(a['patch_amp']-1),patch_corr=a['patch_corr']))
    return rows
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--real',action='store_true')
    args=parser.parse_args()
    folder.mkdir(parents=True,exist_ok=True)
    fn=synth
    tasks=range(12000,12120)
    if args.real:
        fn=work3
        with (root/'validation'/'manifest.csv').open(encoding='utf8') as f:
            tasks=list(csv.DictReader(f))
    with ProcessPoolExecutor(4) as pool:
        rows=[r for batch in pool.map(fn,tasks) for r in batch]
    write('test_real.csv' if args.real else 'test_synthetic.csv',rows)
