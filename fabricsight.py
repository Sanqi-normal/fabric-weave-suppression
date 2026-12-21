"""Local-only FabricSight workbench."""
import base64, io, json, time, csv, zipfile, threading, webbrowser, sys
from PIL import Image, ImageOps, UnidentifiedImageError
from flask import Flask, request, send_file, jsonify
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
root=Path(sys.executable if getattr(sys,'frozen',False) else __file__).resolve().parent
import numpy as np, cv2
cv2.setNumThreads(1)
from fabric.processing import process_image, ProcessParams, _to_lab_l
from fabric.spectrum import band_energy, spectrum_magnitude
from fabric.directional import coherent, render
from fabric.synthetic import make_case, make_nonperiodic_case

app=Flask(__name__, static_folder=str(root/'ui'),static_url_path='/ui')
app.config['MAX_CONTENT_LENGTH']=16*1024*1024
samples=root/'data'/'fabricsight'
samples.mkdir(exist_ok=True,parents=True)
def prepare():
    cases=json.loads((root/'fabric'/'cases.json').read_text(encoding='utf8'))
    base=Path(os.environ.get('FABRIC_DATA',root/'data'/'public'))
    available=[]
    for item in cases:
        key=item['id']
        target=samples/item['file']
        if key in ('same','grid','felt'):
            c=make_nonperiodic_case('aperiodic_felt',seed=101,size=384) if key=='felt' else make_case(5016 if key=='same' else 5125,size=384)
            im=Image.fromarray(np.rint(c.composite*255).astype('uint8'))
        else:
            path=base/item['member']
            if not path.is_file():continue
            with Image.open(path) as image:im=image.convert('RGB')
            if key=='fiber':
                x=np.asarray(im,dtype='f')/255
                peaks=process_image(x,ProcessParams(),analysis=False).peaks
                if not peaks or im.size!=(500,500):continue
                angle=np.deg2rad(peaks[0]['angle']+90)
                v=np.rint(65*np.array([np.cos(angle),np.sin(angle)])).astype(int)
                mask=np.zeros((500,500),'uint8')
                cv2.line(mask,tuple(250-v),tuple(250+v),255,2,cv2.LINE_AA)
                line=cv2.GaussianBlur(mask.astype('f')/255,(7,7),.8)
                im=Image.fromarray(np.rint(np.clip(x-.18*line[:,:,None],0,1)*255).astype('uint8'))
        im.save(target)
        available.append(item)
    return available
catalog=prepare()
presets={s['id']:s for s in catalog}
lock=threading.Lock()

@app.get('/')
def home():return app.send_static_file('index.html')
@app.get('/catalog')
def listing():return jsonify(catalog)
@app.get('/photo/<key>')
def photo(key):return send_file(samples/presets[key]['file']) if key in presets else ('',404)
def png(x):
    b=io.BytesIO()
    Image.fromarray(np.rint(np.clip(x,0,1)*255).astype('uint8')).save(b,format='PNG',compress_level=2)
    return b.getvalue()

def run():
    f=request.files.get('photo')
    if f:source=f.stream
    else:source=samples/presets[request.form['key']]['file']
    with Image.open(source) as im:
        if im.format not in ('JPEG','PNG','WEBP') or min(im.size)<128 or im.width*im.height>32000000:
            raise ValueError()
        im=ImageOps.exif_transpose(im)
        im.thumbnail((1200,1200),Image.Resampling.LANCZOS)
        if min(im.size)<128:raise ValueError()
        x=np.asarray(im.convert('RGB'),dtype='f')/255
    roi=request.form.get('roi','')
    if roi:
        left,top,w,h=map(int,roi.split(','))
        if min(left,top)<0 or min(w,h)<128 or left+w>x.shape[1] or top+h>x.shape[0]:raise ValueError()
        x=x[top:top+h,left:left+w].copy()
    method=request.form.get('method','repeat')
    s=float(request.form.get('strength','.9'))
    beta=float(request.form.get('beta','.85'))
    if method not in ['baseline','local','full','direction','repeat'] or not (0<=s<=1 and 0<=beta<=1):raise ValueError()
    start=time.perf_counter()
    def calc(m):return process_image(x,ProcessParams(method=m,strength=s),analysis=False)
    full=calc('full')
    r=full if method in ('direction','repeat','full') else calc(method)
    y=r.rgb
    if method in ('direction','repeat'):
        d=coherent(r.texture,r.peaks,r.protection,repeat=method=='repeat')
        y=render(x,r,d,beta,s)
    if not s:y=x
    old=full.rgb if s else x
    elapsed=round(1000*(time.perf_counter()-start))
    orig,lum,ref=[_to_lab_l(v)[1] for v in (x,y,old)]
    def energy(v):return band_energy(v,r.peaks,ProcessParams().notch_sigma,min(x.shape[:2]))
    e=energy(orig)
    def db(v):return round(float(10*np.log10(e/max(energy(v),1e-12))),3) if e>1e-12 else None
    spec=spectrum_magnitude(orig)
    after=spectrum_magnitude(lum)
    scale=max(float(spec.max()),1e-5)
    images=dict(input=x,result=y,original=old,spectrum=spec/scale,filtered=after/scale,
                removed=.5+2*(orig-lum),protection=r.protection,confidence=r.confidence,
                difference=np.abs(lum-ref)*6)
    alt=presets.get(request.form.get('key'),{}).get('alt')
    if alt:
        if alt=='direction':
            images['reference']=render(x,full,coherent(full.texture,full.peaks,full.protection),beta,s)
        elif alt=='full': images['reference']=old
        elif alt=='input': images['reference']=x
        else: images['reference']=calc(alt).rgb
        if not s:images['reference']=x
    stats=dict(roi=roi,method=method,strength=s,beta=beta if method in ('direction','repeat') else 0,
               width=x.shape[1],height=x.shape[0],peaks=len(r.peaks),db=db(lum),original_db=db(ref),
               elapsed_ms=elapsed,protection_pct=round(float(r.protection.mean())*100,2))
    return stats,{k:png(v) for k,v in images.items()}

@app.post('/analyze')
def analyze():
    try:
        with lock: stats,imgs=run()
    except (OSError,KeyError,ValueError,UnidentifiedImageError,Image.DecompressionBombError):
        return jsonify(error='请检查图片格式和尺寸。短边至少 128 像素，最多 3200 万像素，长宽比不超过 9:1。'),400
    if request.form.get('zip'):
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w') as z:
            for k,v in imgs.items():z.writestr(k+'.png',v)
            table=io.StringIO();writer=csv.DictWriter(table,fieldnames=stats)
            writer.writeheader();writer.writerow(stats)
            z.writestr('metrics.csv',table.getvalue().encode('utf-8-sig'))
            z.writestr('说明.txt','input 输入；original 原版；result 当前结果；spectrum / filtered 输入与输出频谱；removed 移除亮度（中灰为零，放大2倍）；difference 与原版亮度绝对差×6；protection 保护权重；confidence 底纹置信度。db 表示输入选定频带的衰减，不能作为起球等级。')
        buf.seek(0)
        return send_file(buf,mimetype='application/zip',download_name='FabricSight.zip')
    return jsonify(stats=stats,images={k:'data:image/png;base64,'+base64.b64encode(v).decode() for k,v in imgs.items()})
@app.errorhandler(413)
def large(e):return jsonify(error='图片过大，请选择小于 15 MB 的图片。'),413

@app.get('/health')
def health():return jsonify(ready=True,samples=len(catalog))

def launch():
    from werkzeug.serving import make_server
    import urllib.request
    for f in ['ui/index.html','ui/app.js','ui/style.css',*['samples/'+k['file'] for k in catalog]]:
        if not (root/f).is_file():raise FileNotFoundError(f)
    server=make_server('127.0.0.1',0,app,threaded=True)
    url=f'http://127.0.0.1:{server.server_port}/'
    worker=threading.Thread(target=server.serve_forever,daemon=True)
    worker.start()
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url+'health',timeout=6) as resp:
        assert json.load(resp)['ready']
    print('FabricSight ready. Keep this window open. Press Ctrl+C to exit.',flush=True)
    print(url,flush=True)
    if '--test' not in sys.argv:
        try:webbrowser.open(url)
        except Exception:print('Open the URL above in your browser.')
    try:
        while worker.is_alive():worker.join(.5)
    except KeyboardInterrupt:pass
    finally:server.shutdown()
if __name__=='__main__':
    try:launch()
    except Exception as exc:
        print('Startup failed. Check the project directory and dependencies.',repr(exc))
        if '--test' not in sys.argv:input('Press Enter to exit.')
        raise
