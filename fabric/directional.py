"""Estimate coherent yarn components of the removed texture by long directional averaging."""
import numpy as np, cv2
from fabric.processing import process_image,ProcessParams,_to_lab_l,_from_lab_l

def coherent(t,peaks,protection,length=121,repeat=False):
    h,w=t.shape
    component=np.zeros_like(t)
    axes=[]
    for p in peaks:
        angle=p['angle']%180
        if any(abs((angle-a+90)%180-90)<35 for a in axes): continue
        axes.append(angle)
        # Rotate frequency normal onto x; yarn runs along y.
        M=cv2.getRotationMatrix2D((w/2,h/2),angle,1)
        M[:,2]+= [w/4,h/4]
        u=cv2.warpAffine(t,M,(round(1.5*w),round(1.5*h)),borderMode=cv2.BORDER_REFLECT)
        weight=cv2.warpAffine(1-protection,M,(u.shape[1],u.shape[0]),borderMode=cv2.BORDER_REFLECT)
        smooth=cv2.boxFilter(u*weight,-1,(1,length))/np.maximum(cv2.boxFilter(weight,-1,(1,length)),.25)
        band=smooth-cv2.GaussianBlur(smooth,(61,1),10)
        if repeat:
            # After rotation, the horizontal axis is normal to the yarn.
            d=int(np.clip(round(p["period"]),3,50))
            pad=cv2.copyMakeBorder(band,0,0,d,d,cv2.BORDER_REFLECT)
            neighbor=(pad[:,:-2*d]+pad[:,2*d:])*.5
            # Same signed contrast supports correction. Stabilize near zero.
            gate=np.clip((band*neighbor+2.5e-5)/(band*band+2.5e-5),0,1)
            band=band*gate
        component+=cv2.warpAffine(band,cv2.invertAffineTransform(M),(w,h))
        if len(axes)==2: break
    return component

def render(x,r,pred,beta,strength):
    lab,l=_to_lab_l(x)
    # Keep suppressing the predictable component even inside protected regions.
    estimate=(1-r.protection)*r.texture+beta*r.protection*pred
    return _from_lab_l(lab,l-strength*r.confidence*estimate)

def enhance(x,beta=0.85,strength=.9,repeat=True):
    r=process_image(x,ProcessParams(method='full',strength=strength),analysis=False)
    return render(x,r,coherent(r.texture,r.peaks,r.protection,repeat=repeat),beta,strength)
