"""Implicit surface of the car body: f(x,y,z)<0 inside. Symmetric in y."""
import numpy as np
from scipy.interpolate import BSpline, CubicSpline
def smax(a,b,k):
    h=np.maximum(k-np.abs(a-b),0)/k
    return np.maximum(a,b)+h*h*h*k/6
def smin(a,b,k): return -smax(-a,-b,k)
def sstep(t):
    t=np.clip(t,0,1); return t*t*t*(t*(6*t-15)+10)
def prof(pts,n=1500,deg=3):
    """smooth function through a clamped B-spline control polygon (x monotone)"""
    P=np.array(sorted(pts),float); m=len(P); d=min(deg,m-1)
    kn=np.r_[[0]*d,np.linspace(0,1,m-d+1),[1]*d]
    t=np.linspace(0,1,n); C=BSpline(kn,P,d)(t)
    x,i=np.unique(C[:,0],return_index=True); keep=np.r_[True,np.diff(x)>1e-7]
    cs=CubicSpline(x[keep],C[i][keep,1],bc_type='natural'); x0,x1=x[0],x[-1]; s0,s1=cs(x0,1),cs(x1,1); y0,y1=cs(x0),cs(x1)
    def g(q):
        q=np.asarray(q,float); r=cs(np.clip(q,x0,x1))
        return r+np.where(q<x0,(q-x0)*s0,0)+np.where(q>x1,(q-x1)*s1,0)
    return g
def interp(pts):
    P=np.array(sorted(pts),float); cs=CubicSpline(P[:,0],P[:,1],bc_type='natural'); x0,x1=P[0,0],P[-1,0]
    def g(q):
        q=np.asarray(q,float); r=cs(np.clip(q,x0,x1))
        return r+np.where(q<x0,(q-x0)*cs(x0,1),0)+np.where(q>x1,(q-x1)*cs(x1,1),0)
    return g
XF,XR,RW=1.45,-1.45,.365       # axles, tyre radius
HUBZ=.365; RARCH=.412; RBAND=.525
# ---- plan / section curves -------------------------------------------------
Wmax=prof([(-2.6,.900),(-2.3,.918),(-1.9,.938),(-1.45,.948),(-1.0,.936),(-.5,.914),(0,.908),(.5,.912),(1.0,.926),(1.45,.938),(1.9,.925),(2.2,.900),(2.5,.875)])
sec=prof([(.05,-.075),(.16,-.052),(.22,-.030),(.29,-.014),(.36,-.012),(.46,-.010),(.56,-.004),(.66,.0),(.76,-.001),(.86,-.010),(.94,-.030),(1.01,-.060),(1.08,-.10),(1.2,-.17)])
zstrip=interp([(-1.12,.50),(-1.02,.452),(-.92,.408),(-.80,.368),(-.60,.326),(-.35,.307),(0,.298),(.5,.288),(1.0,.276),(1.3,.27)])
def W(x,z):
    w=Wmax(x)+sec(z)
    # sill shelf : door skin tucks in above the bright strip, scooped back out higher up
    d=z-zstrip(x); fade=sstep((x+1.05)/.25)*sstep((1.12-x)/.45)
    w=w-fade*.028*sstep((d+.012)/.052)*(1-sstep((d-.035)/.20))
    # wheel-arch bands stand proud
    for xc in (XF,XR):
        r=np.hypot(x-xc,z-HUBZ); w=w+.007*(1-sstep((r-RBAND+.020)/.034))
    return w
Fc=prof([(.08,1.90),(.13,2.02),(.18,2.17),(.235,2.245),(.30,2.232),(.38,2.205),(.48,2.200),(.58,2.205),(.66,2.200),(.73,2.165),(.80,2.115),(.88,2.06),(.95,1.99)])
def F(y,z): return Fc(z)-.225*y**2-.09*y**4
Rc=prof([(.08,2.10),(.14,2.25),(.20,2.36),(.27,2.42),(.36,2.458),(.46,2.468),(.56,2.470),(.66,2.470),(.74,2.462),(.80,2.450),(.88,2.415),(.96,2.396),(1.03,2.412),(1.08,2.448),(1.115,2.480),(1.2,2.55)])
def Rr(y,z): return Rc(z)-.150*y**2-.15*y**4
# top of the lower body (bonnet, shoulder, rear deck), centre line and across
Tc=prof([(-2.7,1.095),(-2.48,1.112),(-2.3,1.128),(-2.0,1.135),(-1.6,1.10),(-1.2,1.07),(-.6,1.055),(0,1.05),(.6,1.045),(.95,1.040),(1.2,1.022),(1.45,.992),(1.7,.944),(1.9,.884),(2.05,.826),(2.15,.772),(2.3,.68)])
def T(x,y):
    t=Tc(x)
    fr=sstep((x-.7)/.5); rr=sstep((-1.2-x)/.8)
    t=t-fr*(.055*y**2+.05*y**4)-rr*(.045*y**2+.085*y**4)
    # bonnet: raised fender crowns, shallow valley inboard
    ridge=np.exp(-((y-.63+.10*(x-1.4))/.13)**2)-.55*np.exp(-((y-.36+.14*(x-1.4))/.15)**2)
    return t+fr*(1-sstep((x-1.75)/.4))*.012*ridge
# greenhouse
Hc=prof([(-2.75,.985),(-2.45,1.090),(-2.2,1.180),(-1.95,1.270),(-1.72,1.355),(-1.50,1.440),(-1.25,1.482),(-.95,1.500),(-.6,1.508),(-.25,1.503),(.02,1.488),(.22,1.462),(.38,1.392),(.58,1.292),(.8,1.182),(1.0,1.082),(1.25,.957),(1.5,.832)])
def Hh(x,y):
    a=.16*sstep((x+.2)/.8)-.10*sstep((-1.2-x)/.8)
    return Hc(x+a*y**2+.25*a*y**4)-.050*y**2-.14*y**4
gb=prof([(-2.7,.60),(-2.4,.655),(-2.0,.735),(-1.6,.795),(-1.1,.838),(-.5,.858),(0,.862),(.5,.852),(.9,.825),(1.2,.79),(1.6,.72)])
tum=prof([(.80,-.03),(.95,.012),(1.03,.0),(1.12,-.040),(1.22,-.096),(1.32,-.160),(1.42,-.232),(1.55,-.33)])
def G(x,z): return gb(x)+tum(z)
def zbot(x): return .165+.035*sstep((x-1.75)/.40)+.09*sstep((-1.95-x)/.5)
def f_tub(x,y,z):
    side=y-W(x,z)
    kc=np.where(x>0,.26,.34)
    fr=(x-F(y,z))*.97; rr=(-x-Rr(y,z))*.97
    b=smax(side,smax(fr,rr,.01),kc)
    kt=.30-.10*sstep((x-1.3)/.6)
    # the tail lip is a tight edge, shoulders are soft
    kt=np.where(x<-1.4,kt*(1-.68*sstep((-1.45-x)/.6)),kt)
    kt=np.where(x>1.7,.20-.10*sstep((x-1.7)/.35),kt)
    b=smax(b,(z-T(x,y))*.96,kt)
    return smax(b,(zbot(x)-z),.05)
def f_gh(x,y,z):
    s=(y-G(x,z))*.90; t=(z-Hh(x,y))*.92
    k=.16
    g=smax(s,t,k)
    g=smax(g,-x-Rr(y,1.115)+.17,.08)
    return smax(g,.90+.17*sstep((-1.75-x)/.45)-z,.02)
def f(x,y,z):
    y=np.abs(y)
    k=.05+.20*sstep((-1.05-x)/.7)+.05*sstep((x-.8)/.4)
    return smin(f_tub(x,y,z),f_gh(x,y,z),k)
def grad(P,h=5e-4):
    x,y,z=P.T
    g=np.stack([f(x+h,y,z)-f(x-h,y,z),f(x,y+h,z)-f(x,y-h,z),f(x,y,z+h)-f(x,y,z-h)],-1)/(2*h)
    return g
def normals(P):
    g=grad(P); return g/np.linalg.norm(g,axis=1,keepdims=True)
def project(P,it=6):
    P=P.copy()
    for _ in range(it):
        g=grad(P); v=f(*P.T); P-=np.clip(v/np.maximum((g*g).sum(1),.05),-.02,.02)[:,None]*g
    return P
def raycast(o,d,ns=420):
    """first hit of rays (o + t d) with the body, vectorised; misses return the closest-approach surface point"""
    d=np.atleast_2d(d).astype(float); o=np.broadcast_to(o,d.shape).astype(float)
    lo=np.array([-2.7,-1.05,.1]); hi=np.array([2.4,1.05,1.6]); dd=np.where(np.abs(d)<1e-12,1e-12,d)
    a=(lo-o)/dd; b=(hi-o)/dd; t0=np.minimum(a,b).max(1); t1=np.maximum(a,b).min(1); t1=np.maximum(t1,t0+1e-3)
    ts=np.linspace(0,1,ns); T_=t0[:,None]+ts[None]*(t1-t0)[:,None]; P=o[:,None]+T_[...,None]*d[:,None]
    v=f(*P.reshape(-1,3).T).reshape(T_.shape); hit=(v<0).any(1); k=np.argmax(v<0,1); r=np.arange(len(d))
    A=T_[r,np.maximum(k-1,0)]; B=T_[r,k]
    for _ in range(22):
        m=(A+B)/2; q=f(*(o+m[:,None]*d).T)<0; B=np.where(q,m,B); A=np.where(q,A,m)
    out=o+B[:,None]*d; ms=~hit
    if ms.any(): out[ms]=project(P[ms,np.argmin(v[ms],1)],25)
    return out
