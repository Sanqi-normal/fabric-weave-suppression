"""Check whether other yarns or distant sections support each correction."""
import numpy as np, cv2

def candidates(r):
    t=r.texture
    h,w=t.shape
    axes=[]
    maps={k:np.zeros_like(t) for k in ('direction','repeat','support')}
    for peak in r.peaks:
        a=peak['angle']%180
        if any(abs((a-b+90)%180-90)<35 for b in axes):continue
        axes.append(a)
        M=cv2.getRotationMatrix2D((w/2,h/2),a,1)
        M[:,2]+=[w/4,h/4]
        def rotate(z):
            return cv2.warpAffine(z,M,(round(1.5*w),round(1.5*h)),borderMode=cv2.BORDER_REFLECT)
        u=rotate(t)
        wt=rotate(1-r.protection)
        def avg(v,n):return cv2.boxFilter(v,-1,(1,n))
        def hp(v):return v-cv2.GaussianBlur(v,(61,1),10)
        band=hp(avg(u*wt,121)/np.maximum(avg(wt,121),.25))
        # Two remote strips along the yarn, excluding the central 151 pixels.
        def remote(v):return (avg(v,301)*301-avg(v,151)*151)/150
        far=hp(remote(u*wt)/np.maximum(remote(wt),.25))
        d=int(np.clip(round(peak['period']),3,50))
        pad=cv2.copyMakeBorder(band,0,0,d,d,cv2.BORDER_REFLECT)
        neighbor=(pad[:,:-2*d]+pad[:,2*d:])*.5
        def agreement(other):
            return np.clip((band*other+.000025)/(band*band+.000025),0,1)
        rep=agreement(neighbor)
        support=np.maximum(agreement(far),rep*.55)
        for key,v in [('direction',band),('repeat',band*rep),('support',band*support)]:
            maps[key]+=cv2.warpAffine(v,cv2.invertAffineTransform(M),(w,h))
        if len(axes)==2:break
    return maps
