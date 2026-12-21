const $=id=>document.getElementById(id), icons={lens:'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0 M15 15l6 6 M7 10h6 M10 7v6',crop:'M3 6h15v15 M6 3v15h15',
help:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M9 9a3 3 0 1 1 4 3v2 M13 17h.01',
info:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M12 11v5 M12 8h.01',
stack:'M3 7l9-4 9 4-9 4z M3 12l9 4 9-4 M3 17l9 4 9-4',
reset:'M4 10A8.5 8.5 0 1 1 5 17 M4 4v6h6', save:'M12 3v12 M7 10l5 5 5-5 M4 15v5h16v-5',
upload:'M12 16V3 M7 8l5-5 5 5 M3 15v5h18v-5',split:'M9 4H3v16h6 M15 4h6v16h-6 M12 2v20',
pair:'M2 4h8v16H2z M14 4h8v16h-8z',layers:'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
expand:'M8 3H3v5 M16 3h5v5 M3 16v5h5 M21 16v5h-5',minus:'M5 12h14',plus:'M5 12h14 M12 5v14',
compare:'M9 7l-5 5 5 5 M15 7l5 5-5 5',fit:'M3 3l6 6 M4 9h5V4 M21 3l-6 6 M15 4v5h5 M3 21l6-6 M4 15h5v5 M21 21l-6-6 M20 15h-5v5',
tune:'M3 6h3m4 0h11 M3 12h11m4 0h3 M3 18h5m4 0h9 M6 6a2 2 0 1 0 4 0 2 2 0 1 0-4 0 M14 12a2 2 0 1 0 4 0 2 2 0 1 0-4 0 M8 18a2 2 0 1 0 4 0 2 2 0 1 0-4 0',
chart:'M4 20V10h3v10z M11 20V4h3v16z M18 20v-7h3v7z',close:'M5 5l14 14 M19 5L5 19'}
document.querySelectorAll('[data-icon]').forEach(b=>b.insertAdjacentHTML('afterbegin','<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="'+icons[b.dataset.icon]+'"/></svg>'))
const canvas=$('canvas'),ctx=canvas.getContext('2d'),stage=$('stage'),line=$('line'),method=$('method'),strength=$('strength'),beta=$('beta')
let mode='split',cut=.5,zoom=1,px=0,py=0,drag=null,pics=null,selection,requestId=0,timer,toastTimer,controller,done,fit=false,uploaded
const clamp=(x,l,h)=>Math.min(h,Math.max(l,x))
function toast(msg){$('toast').textContent=msg;$('toast').hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').hidden=true,3800)}
function draw(){
 const w=stage.clientWidth,h=stage.clientHeight,dpr=devicePixelRatio||1
 if(!w||!h)return
 if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr)}
 ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h)
 const maps=mode==='maps',pair=mode==='pair',left=$('compare').value
 line.hidden=mode!=='split'||!pics;line.style.left=(cut*100)+'%';line.setAttribute('aria-valuenow',Math.round(cut*100))
 $('compare').hidden=maps;$('maps').hidden=!maps
 $('leftTag').textContent=maps?$('maps').selectedOptions[0].text:leftName()
 $('rightTag').textContent=rightName()
 $('leftTag').hidden=!pics||(mode==='split'&&cut*w<105);$('rightTag').hidden=!pics||maps||(mode==='split'&&(1-cut)*w<105)
 $('scale').textContent=Math.round(zoom*100)+'%'
 const special=['roi','layers','lens'].includes(mode)
 if(selection?.kind&&!region) {
    const changed=method.value!==selection.method||strength.value!=='90'||beta.value!=='85'
    $('tip').textContent=changed?'已调整参数或方法。点击复位可恢复本案例的推荐对照。':selection.tip
 }
 $('roiControls').hidden=mode!=='roi';$('lensControls').hidden=mode!=='lens'
 $('roi').hidden=mode==='roi';$('roi').lastChild.textContent=region?'返回全图':'框选'
 $('apply').textContent=isOffline?'查看选区':'分析选区'
 $('compare').hidden=maps||mode==='roi'||mode==='layers'
 document.querySelector('.zoom').hidden=special
 canvas.style.cursor=special?'crosshair':'grab'
 $('hint').textContent=({lens:'移动定位 · 点击锁定 · 选择放大倍率',roi:isOffline?'选区仅裁切显示，指标仍为全图':'框选至少 128 × 128 像素后独立分析',layers:'中灰表示移除量为零 · 底纹放大 2 倍',maps:'左下角可切换过程图'})[mode]||'拖动分界线对比 · 滚轮缩放 · 拖动图像平移'
 if(special){$('leftTag').hidden=$('rightTag').hidden=true;if(pics)paintSpecial(w,h);return}
 if(!pics)return
 const im=pics.input,v=pair?w/2:w,ratios=[v/im.width,h/im.height]
 const ratio=(fit||pair||maps||Math.max(...ratios)>1.65*Math.min(...ratios)?Math.min(...ratios):Math.max(...ratios))*zoom
 const iw=im.width*ratio,ih=im.height*ratio
 px=clamp(px,-Math.max(0,iw-v)/2,Math.max(0,iw-v)/2);py=clamp(py,-Math.max(0,ih-h)/2,Math.max(0,ih-h)/2)
 function paint(img,from,to,offset=0){
 ctx.save();ctx.beginPath();ctx.rect(from,0,to-from,h);ctx.clip();ctx.drawImage(img,offset+(v-iw)/2+px,(h-ih)/2+py,iw,ih);ctx.restore()}
 if(maps)paint(pics[$('maps').value],0,w)
 else if(pair){paint(pics[left],0,v-1);paint(pics.result,v+1,w,v)}
 else{paint(pics[left],0,w*cut);paint(pics.result,w*cut,w)}
}
function center(all=false){zoom=1;px=py=0;fit=all;cut=.5;draw()}
function magnify(f,x=0,y=0){let z=clamp(zoom*f,.5,8);px=(px-x)*z/zoom+x;py=(py-y)*z/zoom+y;zoom=z;draw()}
new ResizeObserver(draw).observe(stage)
stage.onpointerdown=e=>{if(['roi','layers','lens'].includes(mode))return;drag={line:line.contains(e.target),x:e.clientX,y:e.clientY};stage.setPointerCapture(e.pointerId)}
stage.onpointermove=e=>{if(!drag)return
 if(drag.line)cut=clamp((e.clientX-stage.getBoundingClientRect().left)/stage.clientWidth,.015,.985)
 else{px+=e.clientX-drag.x;py+=e.clientY-drag.y}
 drag.x=e.clientX;drag.y=e.clientY;draw()}
stage.onlostpointercapture=()=>drag=null
line.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();cut=clamp(cut+(e.key==='ArrowLeft'?-.03:.03),.015,.985);draw()}}
stage.onwheel=e=>{if(['roi','layers','lens'].includes(mode))return;e.preventDefault();const b=stage.getBoundingClientRect(),v=mode==='pair'?b.width/2:b.width;magnify(e.deltaY<0?1.15:1/1.15,(e.clientX-b.left)%v-v/2,e.clientY-b.top-b.height/2)}
$('plus').onclick=()=>magnify(1.25);$('minus').onclick=()=>magnify(.8);$('scale').onclick=()=>center();$('fit').onclick=()=>center(true)
$('expand').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.querySelector('.viewer').requestFullscreen()
$('maps').onchange=$('compare').onchange=draw
function tab(b){mode=b.dataset.mode;document.querySelectorAll('#tabs button').forEach(t=>t.classList.toggle('active',b===t));center()}
document.querySelectorAll('#tabs button').forEach(b=>b.onclick=()=>tab(b))
function controls(){
 const m=method.value
 $('protect').checked=!['baseline','local'].includes(m)
 $('direction').checked=['direction','repeat'].includes(m)
 $('repeat').checked=m==='repeat'
 beta.disabled=isOffline||!$('direction').checked
 strength.disabled=isOffline
 document.querySelectorAll('#presets button').forEach(b=>b.classList.toggle('sel',b.dataset.m===m))
 $('description').textContent=({full:'仅用局部保护，适合优先查看细长结构。',repeat:'检查相邻纹理是否重复，减少对孤立细线的影响。',direction:'优先减弱连续纱线，可能同时削弱平行细线。'})[m]||''
 for(const [el,out] of [[strength,'sv'],[beta,'bv']]){el.style.setProperty('--fill',el.value+'%');$(out).value=(el.value/100).toFixed(2)}
}
function params(){const fd=new FormData()
 if(selection.fileObj)fd.append('photo',selection.fileObj);else fd.append('key',selection.id)
 if(region&&!isOffline)fd.append('roi',region.join(','));fd.append('strength',strength.value/100);fd.append('beta',beta.value/100);fd.append('method',method.value);return fd}
async function analyze(fd,signal){const res=await fetch('/analyze',{method:'POST',body:fd,signal})
 if(!res.ok)throw Error((await res.json().catch(()=>null))?.error||'处理失败，请检查图片或重新启动本地服务。');return res}
function refresh(delay=0){
 for(const id of ['before','after'])$(id).firstChild.removeAttribute('src')
 $('stage').classList.add('pending')

 controls();clearTimeout(timer);controller?.abort();const id=++requestId
 $('save').disabled=true;$('busy').hidden=false;$('busy').textContent='正在处理织物图像…'
 for(let k of ['db','peaks','weight','time'])$(k).textContent='—'
 timer=setTimeout(async()=>{
 try{
 controller=new AbortController()
 const fd=params(),data=isOffline?offline[selection.id][method.value]:await (await analyze(fd,controller.signal)).json(),next={}
 await Promise.all(Object.entries(data.images).map(async([k,url])=>{const im=new Image();im.src=isOffline?files[url]:url;await im.decode();next[k]=isOffline&&region&&!['spectrum','filtered'].includes(k)?cropImage(im):im}))
 if(id!==requestId)return
 if(next.reference){
   const c=document.createElement('canvas');c.width=next.result.width;c.height=next.result.height
   const g=c.getContext('2d',{willReadFrequently:true})
   const pix=im=>{g.drawImage(im,0,0);return g.getImageData(0,0,c.width,c.height)}
   const a=pix(next.result),b=pix(next.reference)
   for(let i=0;i<a.data.length;i+=4){
     const v=Math.abs(.299*(a.data[i]-b.data[i])+.587*(a.data[i+1]-b.data[i+1])+.114*(a.data[i+2]-b.data[i+2]))*6
     a.data[i]=a.data[i+1]=a.data[i+2]=v
   }
   g.putImageData(a,0,0);next.refdiff=c
 }
 done=fd;pics=next;const m=data.stats;record(m)
 $('db').textContent=m.db?.toFixed(2)??'—';$('peaks').textContent=m.peaks;$('weight').textContent=m.protection_pct+'%';$('time').textContent=m.elapsed_ms+' ms'
 $('detail').textContent=selection.title+(region?(isOffline?' · 选区预览（全图指标与频谱）':' · 独立选区'):'')+'　·　'+pics.input.width+' × '+pics.input.height+' px　·　'+method.selectedOptions[0].text
 $('save').disabled=false;$('stage').classList.remove('pending');$('busy').hidden=true;draw()
 }catch(err){if(id===requestId){pics=null;draw();$('stage').classList.remove('pending');$('busy').hidden=true;toast(err.message);$('detail').textContent='请选择其他样本或调整参数重试'}}
 },delay)
}
method.onchange=()=>refresh()
for(let el of [strength,beta])el.oninput=()=>refresh(320)
$('protect').onchange=e=>{method.value=e.target.checked?'full':'local';refresh()}
$('direction').onchange=e=>{method.value=e.target.checked?'direction':'full';refresh()}
$('repeat').onchange=e=>{method.value=e.target.checked?'repeat':'direction';refresh()}
const names={input:'输入原图',full:'局部细节保护',baseline:'全局陷波',local:'无保护局部抑制',direction:'方向补偿',repeat:'相邻重复约束'}
function leftName(){return $('compare').value==='reference'?names[selection?.alt]:$('compare').value==='input'?'输入原图':'原版算法'}
function rightName(){return selection?.kind?names[method.value]:'处理结果'}
function libraryView(cases){
 $('cases').classList.toggle('selected',cases);$('samples').classList.toggle('selected',!cases)
 $('examples').hidden=!cases;$('filters').hidden=cases;$('list').hidden=cases
}
$('cases').onclick=()=>libraryView(true)
$('samples').onclick=()=>libraryView(false)
$('restore').onclick=()=>selection.btn.click()
function choose(s,b){
 if(selection?.kind&&!s.kind){method.value='repeat';beta.value=85;strength.value=90;switchTab('split')}
 region=null;box=null;pics=null;area=null
 focus=s.focus||[.5,.5];locked=!!s.kind;$('pin').textContent=locked?'解锁':'锁定'
 selection=s;libraryView(!!s.kind)
 document.querySelectorAll('.library .chosen').forEach(el=>el.classList.remove('chosen'));b.classList.add('chosen')
 $('refdiff').hidden=!s.kind;if(!s.kind&&$('maps').value==='refdiff')$('maps').value='difference';$('alt').hidden=!s.kind;$('note').hidden=!s.kind
 $('compare').value=s.kind?'reference':'input'
 if(s.kind){
    $('mag').value='4';$('caseName').textContent=s.title;$('caseSource').textContent=s.kind+' · '+s.source
    $('tip').textContent=s.tip;$('alt').textContent=names[s.alt]+' 对照'
    method.value=s.method;strength.value=90;beta.value=85
    if(basic&&!['full','direction','repeat'].includes(s.method)){preference(false);toast('已切换到专业模式以显示本案例的处理方法')}
    switchTab(s.view)
 }else if(mode==='roi')switchTab('split')
 $('detail').textContent=s.title;center();refresh()
}
function sample(s){
 if(s.kind){
    const b=document.createElement('button'),im=new Image()
    im.src=isOffline?files[offline[s.id].full.images.input]:'/photo/'+s.id
    b.innerHTML='<span><small>'+s.kind+'　/　0'+($('examples').children.length+1)+'</small>'+s.title+'</span>'
    b.prepend(im);b.title=s.source;s.btn=b;b.onclick=()=>choose(s,b);$('examples').append(b);return
 }

 let b=document.createElement('button'),im=new Image(),t=document.createElement('span'),sm=document.createElement('small')
 im.src=isOffline?files[offline[s.id].full.images.input]:s.fileObj?URL.createObjectURL(s.fileObj):'/photo/'+s.id
 t.textContent=s.fileObj?s.title:s.title.split('（')[0].split(' ·')[0]
 sm.textContent=s.fileObj?'本地图片':s.group.split(' ')[0]+'  ·  '+s.grade+' 级'
 t.append(sm);b.append(im,t);b.title=s.title
 s.btn=b;b.onclick=()=>choose(s,b)
 if(s.fileObj){if(uploaded){URL.revokeObjectURL(uploaded.firstChild.src);uploaded.remove()}uploaded=b;filter($('filters').firstChild);$('list').prepend(b);$('count').textContent=$('list').children.length;b.click();$('list').scrollTop=0;$('list').scrollLeft=0}
 else $('list').append(b)
}
$('upload').onclick=()=>$('file').click()
function upload(f){if(!f)return;if(f.size>15*1024**2||!['image/png','image/jpeg','image/webp'].includes(f.type))return toast('请选择 15 MB 以内的 JPG、PNG 或 WebP 图片');sample({fileObj:f,title:f.name})}
$('file').onchange=e=>{upload(e.target.files[0]);e.target.value=''}
window.ondragover=e=>e.preventDefault();window.ondrop=e=>{e.preventDefault();upload(e.dataTransfer.files[0])}
$('reset').onclick=()=>{if(selection?.kind){selection.btn.click();return}region=null;locked=false;focus=[.5,.5];$('pin').textContent='锁定';$('mag').value='4';method.value='repeat';strength.value=90;beta.value=85;$('compare').value='input';$('maps').value='protection';tab(document.querySelector('#tabs button'));refresh()}
function modal(title,content){$('body').innerHTML='<h2>'+title+'</h2>'+content;$('modal').showModal()}
$('close').onclick=()=>$('modal').close()
$('help').onclick=()=>modal('操作指南','<p>典型案例自动载入推荐算法与观察区域。点击复位恢复案例起点，左下可切换原图对照。案例结论针对默认参数。细微变化可在过程图中查看「与案例对照差异 ×6」，亮区表示变化大，不代表效果更好。混合表示在真实背景上叠加人工细线。</p><p>选取样本，或拖入本地图片。长边超过 1200 像素时会等比缩小。图片仅在本机处理。</p><p>局部观察可点击锁定位置。框选后可返回全图。拖动白色分界线查看处理效果。滚轮缩放，拖动画面平移，右下角内收箭头显示完整图片。并排模式下两侧同步移动。</p><p>选择「原版与当前算法」查看改进差异。原版指开启局部细节保护、不追加方向补偿的算法。开启重复性约束会同时开启方向补偿和局部保护。</p><p>过程图中的移除底纹以中灰为零，绝对差异放大 6 倍。此工具用于辅助观察，不输出起球等级。</p>')
$('info').onclick=()=>modal('如何读这些数值','<p>频带抑制量衡量输入频谱峰附近的能量下降。数值大不等于毛球保留得好，没有可靠频谱峰时显示横杠。</p><p>平均保护权重是全图保护图的均值，不是毛球面积。计算耗时包含原版对照和当前算法计算，不含图片传输与编码。</p>')
function download(url,name){let a=document.createElement('a');a.download=name;a.href=url;a.click()}
const isOffline=typeof offline!=='undefined'
let focus=[.5,.5],locked=false,box=null,region=null,area=null,roiStart=null,stats=null,logbook=[],basic=false
const cap=(v)=>clamp(v,0,1)
function place(im,x,y,w,h,label,crop){
 const a=crop||[0,0,im.width,im.height],k=Math.min(w/a[2],h/a[3]),u=a[2]*k,v=a[3]*k
 const rect=[x+(w-u)/2,y+(h-v)/2,u,v]
 ctx.drawImage(im,...a,...rect)
 if(label){ctx.fillStyle='#243e39';ctx.font='13px Microsoft YaHei';ctx.textAlign='center';ctx.fillText(label,x+w/2,y+h+19)}
 return rect
}
function paintSpecial(w,h){
 const {input,result,removed}=pics
 ctx.fillStyle='#eff3ef';ctx.fillRect(0,0,w,h)
 if(mode==='roi'){
  area=place(input,10,10,w-20,h-46,box?box[2]+' × '+box[3]+' px':'拖动框选观察区域')
  if(box){
   const [x,y,u,v]=area,k=u/input.width
   ctx.fillStyle='#08282688';ctx.beginPath();ctx.rect(x,y,u,v);ctx.rect(x+k*box[0],y+k*box[1],box[2]*k,box[3]*k);ctx.fill('evenodd')
   ctx.strokeStyle='#fbc46c';ctx.lineWidth=2;ctx.strokeRect(x+k*box[0],y+k*box[1],box[2]*k,box[3]*k)
  }
 }else if(mode==='layers'){
  const gap=8
  place(input,gap,8,w-16,h*.56-32,'输入原图')
  place(removed,gap,h*.56+6,w/2-12,h*.44-36,'移除底纹 ×2')
  place(result,w/2+4,h*.56+6,w/2-12,h*.44-36,'处理结果')
 }else{
  const a=pics[$('compare').value],k=Number($('mag').value)
  area=place(input,6,6,w-12,h*.52-35,locked?'位置已锁定 · 点击解锁':'移动定位 · 点击锁定')
  const [x,y,u,v]=area,d=Math.min(input.width,input.height)/k
  const sx=clamp(focus[0]*input.width-d/2,0,input.width-d),sy=clamp(focus[1]*input.height-d/2,0,input.height-d)
  const crop=[sx,sy,d,d]
  ctx.strokeStyle='#ffe0a2';ctx.lineWidth=2;ctx.strokeRect(x+sx*u/input.width,y+sy*v/input.height,d*u/input.width,d*v/input.height)
  place(a,5,h*.52,w/2-8,h*.48-32,leftName(),crop)
  place(result,w/2+3,h*.52,w/2-8,h*.48-32,rightName(),crop)
 }
}
function position(e,limit=false){
 if(!area||!pics)return
 const r=stage.getBoundingClientRect(),[x,y,w,h]=area
 const u=(e.clientX-r.left-x)/w,v=(e.clientY-r.top-y)/h
 if(limit||u>=0&&v>=0&&u<=1&&v<=1)return [cap(u),cap(v)]
}
function lock(){locked=!locked;$('pin').textContent=locked?'解锁':'锁定';draw()}
$('pin').onclick=lock;$('mag').onchange=draw
stage.addEventListener('pointerdown',e=>{
 const p=position(e)
 if(!p)return
 if(mode==='lens'){if(!locked)focus=p;lock()}
 if(mode==='roi'){roiStart=p;box=null;stage.setPointerCapture(e.pointerId);draw()}
})
stage.addEventListener('pointermove',e=>{
 if(mode==='lens'&&!locked){const p=position(e);if(p){focus=p;draw()}}
 if(mode==='roi'&&roiStart&&pics){
 const [x,y]=roiStart,[u,v]=position(e,true),{width:w,height:h}=pics.input
 const a=Math.round(Math.min(x,u)*w),b=Math.round(Math.min(y,v)*h)
 box=[a,b,Math.round(Math.max(x,u)*w)-a,Math.round(Math.max(y,v)*h)-b];draw()
 }
})
stage.addEventListener('lostpointercapture',()=>roiStart=null)
function switchTab(m){tab(document.querySelector('[data-mode="'+m+'"]'))}
$('roi').onclick=()=>{
 if(!pics||$('save').disabled)return
 if(region){$('note').hidden=!selection.kind;region=null;box=null;pics=null;switchTab('split');refresh();return}
 box=null;mode='roi';document.querySelectorAll('#tabs button').forEach(t=>t.classList.remove('active'));center()
}
$('cancel').onclick=()=>{box=null;switchTab('split')}
$('apply').onclick=()=>{
 if(!box||Math.min(box[2],box[3])<(isOffline?16:128))return toast(isOffline?'请框选至少 16 × 16 像素':'请框选至少 128 × 128 像素')
 region=box;box=null;pics=null;$('note').hidden=true;focus=[.5,.5];switchTab('split');refresh()
}
function cropImage(im){
 const c=document.createElement('canvas');c.width=region[2];c.height=region[3]
 c.getContext('2d').drawImage(im,...region,0,0,c.width,c.height);return c
}
function preference(simple){
 basic=simple;document.body.classList.toggle('basic',basic);$('presets').hidden=!basic
 $('simple').classList.toggle('on',basic);$('pro').classList.toggle('on',!basic)
 if(basic&&!['full','direction','repeat'].includes(method.value)){method.value='repeat';refresh()}
 controls()
}
$('simple').onclick=()=>preference(true);$('pro').onclick=()=>preference(false)
document.querySelectorAll('#presets button').forEach(b=>b.onclick=()=>{method.value=b.dataset.m;beta.value=85;refresh()})
function filter(b){
 document.querySelectorAll('#filters button').forEach(t=>t.classList.toggle('sel',t===b))
 let n=0
 for(const t of $('list').children){t.hidden=b.textContent!=='全部'&&!t.title.includes(b.textContent);if(!t.hidden)n++}
 $('count').textContent=n;$('list').scrollTop=0
}
document.querySelectorAll('#filters button').forEach(b=>b.onclick=()=>filter(b))
for(const [id,v] of [['before','spectrum'],['after','filtered']])$(id).onclick=()=>{$('maps').value=v;switchTab('maps')}
function record(m){
 stats=m;const entry={s:selection,m:method.value,a:strength.value,b:beta.value,region,name:method.selectedOptions[0].text}
 logbook=[entry,...logbook.filter(i=>i.s!==entry.s||i.m!==entry.m||i.a!==entry.a||i.b!==entry.b||String(i.region)!==String(region))].slice(0,12)
 for(const [id,key] of [['before','spectrum'],['after','filtered']])$(id).firstChild.src=pics[key].src
}
$('history').onclick=()=>{
 modal('本次处理历史','<p>保留最近 12 项，刷新后清空。</p>')
 for(const i of logbook){
 let b=document.createElement('button')
 b.textContent=i.s.title+' · '+i.name+' · '+i.a+'%'+(i.region?' · 选区':'')
 b.onclick=()=>{$('modal').close();preference(false);method.value=i.m;strength.value=i.a;beta.value=i.b
 filter($('filters').firstChild)
 if(i.s.fileObj)sample(i.s);else i.s.btn.click()
 method.value=i.m;strength.value=i.a;beta.value=i.b;region=i.region;$('note').hidden=!!region||!i.s.kind;switchTab('split');refresh()}
 $('body').append(b)
 }
}
function png(im,name){
 if(im.toBlob)im.toBlob(b=>{let u=URL.createObjectURL(b);download(u,name+'.png');setTimeout(()=>URL.revokeObjectURL(u),60000)})
 else download(im.src,name+'.png')
}
function sheet(){
 const c=document.createElement('canvas');c.width=1800;c.height=1390;const g=c.getContext('2d')
 g.fillStyle='#f6f5ed';g.fillRect(0,0,c.width,c.height)
 g.fillStyle='#103e3b';g.fillRect(0,0,1800,142)
 g.fillStyle='white';g.font='bold 48px Microsoft YaHei';g.fillText('织见  FabricSight',60,88)
 g.font='30px Microsoft YaHei';g.textAlign='right';g.fillText('织物底纹抑制与局部细节保护',1740,85)
 const {input,result,removed}=pics,k=+$('mag').value,d=Math.min(input.width,input.height)/k
 const crop=[clamp(focus[0]*input.width-d/2,0,input.width-d),clamp(focus[1]*input.height-d/2,0,input.height-d),d,d]
 function panel(im,x,y,w,h,label,a=[0,0,input.width,input.height]){
 const scale=Math.min(w/a[2],h/a[3]),u=a[2]*scale,v=a[3]*scale
 const X=x+(w-u)/2,Y=y+(h-v)/2
 g.drawImage(im,...a,X,Y,u,v)
 if(im!==removed&&y===180){g.strokeStyle='#f3c377';g.lineWidth=4;g.strokeRect(X+crop[0]*scale,Y+crop[1]*scale,d*scale,d*scale)}
 g.fillStyle='#18423c';g.font='28px Microsoft YaHei';g.textAlign='center';g.fillText(label,x+w/2,y+h+40)
 }
 ;[input,removed,result].forEach((im,i)=>panel(im,60+i*570,180,540,500,['输入原图','移除底纹（中灰为零，放大 2 倍）','处理结果'][i]))
 panel(input,60,780,540,480,'原图局部 ×'+k,crop);panel(result,630,780,540,480,'结果局部 ×'+k,crop)
 g.textAlign='left'
 const m=stats
 ;[(selection.kind?selection.kind+' · ':'')+selection.title,method.selectedOptions[0].text,'图像尺寸   '+input.width+' × '+input.height,'抑制强度   '+m.strength,'补偿系数   '+m.beta,'频带抑制量   '+(m.db??'—')+' dB',region?(isOffline?'全图指标 · 选区展示':'选区独立计算'):'全图指标'].forEach((v,i)=>g.fillText(v,1230,845+i*60,510))
 png(c,'织见_处理对比')
}
$('save').onclick=()=>{
 modal('导出当前结果','<p>对比图使用「局部观察」中的位置与倍率，默认放大中心区域。</p><button id="sheet">排版对比图 · PNG</button><button id="png">处理结果 · PNG</button>'+(isOffline?'':'<button id="zip">原图、结果、过程图与指标 · ZIP</button>'))
 $('sheet').onclick=()=>{sheet();$('modal').close()}
 $('png').onclick=()=>{png(pics.result,'FabricSight-'+method.value);$('modal').close()}
 if(!isOffline)$('zip').onclick=async e=>{let b=e.currentTarget;b.disabled=true;b.textContent='正在打包…'
 try{let fd=new FormData();done.forEach((v,k)=>fd.set(k,v));fd.set('zip','1');const url=URL.createObjectURL(await (await analyze(fd)).blob());download(url,'FabricSight.zip');setTimeout(()=>URL.revokeObjectURL(url),60000);$('modal').close()}catch(err){b.textContent=err.message;b.disabled=false}}
}

controls();$('save').disabled=true
if(isOffline){
 $('upload').hidden=true;window.ondrop=e=>{e.preventDefault();toast('上传图片请使用完整版')}
}
;(isOffline?Promise.resolve(library):fetch('/catalog').then(r=>r.json())).then(data=>{data.forEach(sample);$('count').textContent=$('list').children.length;$('cases').querySelector('span').textContent=$('examples').children.length;$('examples').firstChild.click()}).catch(()=>toast('无法加载样本，请检查本地服务'))
