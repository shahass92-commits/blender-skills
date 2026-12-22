import numpy as np
from scipy.spatial import cKDTree
from scipy.interpolate import CubicSpline
from matplotlib.path import Path
import shape as S
def clean(V,F):
    F=F[(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2])]
    u,i=np.unique(F.ravel(),return_inverse=True); return V[u],i.reshape(-1,3)
def edges(F):
    E=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); E.sort(1)
    u,inv=np.unique(E[:,0].astype(np.int64)*(1<<32)+E[:,1],return_inverse=True)
    return np.stack([u>>32,u&0xffffffff],1).astype(int),inv.reshape(3,-1).T
def split_edges(V,F,mark,E,FE,newpos):
    """split marked edges, conforming"""
    idx=-np.ones(len(E),int); idx[mark]=len(V)+np.arange(mark.sum()); V=np.vstack([V,newpos]); m=idx[FE]; n=(m>=0).sum(1); out=[F[n==0]]
    a=F[n==1]; ma=m[n==1]
    if len(a):
        k=np.argmax(ma>=0,1); r=np.arange(len(a)); p,q,o=a[r,k],a[r,(k+1)%3],a[r,(k+2)%3]; c=ma[r,k]; out+= [np.stack([p,c,o],1),np.stack([c,q,o],1)]
    a=F[n==2]; ma=m[n==2]
    if len(a):
        k=np.argmax(ma<0,1); r=np.arange(len(a)); p,q,o=a[r,k],a[r,(k+1)%3],a[r,(k+2)%3]; e1=ma[r,(k+1)%3]; e2=ma[r,(k+2)%3]
        out+=[np.stack([e1,o,e2],1)]
        d1=np.linalg.norm(V[p]-V[e1],axis=1); d2=np.linalg.norm(V[q]-V[e2],axis=1); s=d1<=d2
        out+=[np.stack([p,q,e1],1)[s],np.stack([p,e1,e2],1)[s],np.stack([p,q,e2],1)[~s],np.stack([q,e1,e2],1)[~s]]
    a=F[n==3]; ma=m[n==3]
    if len(a): out+=[np.stack([a[:,0],ma[:,0],ma[:,2]],1),np.stack([ma[:,0],a[:,1],ma[:,1]],1),np.stack([ma[:,2],ma[:,1],a[:,2]],1),ma]
    return V,np.concatenate(out)
def refine(V,F,target,proj=True,it=4):
    for _ in range(it):
        E,FE=edges(F); mid=(V[E[:,0]]+V[E[:,1]])/2; L=np.linalg.norm(V[E[:,0]]-V[E[:,1]],axis=1); mk=L>target(mid)*1.35
        if not mk.any(): break
        V,F=split_edges(V,F,mk,E,FE,S.project(mid[mk],2) if proj else mid[mk])
    return V,F
def snapper(fld,proj=True,h=2e-4):
    def g(P,s):
        G=np.stack([fld(P+np.eye(3)[i]*h)-fld(P-np.eye(3)[i]*h) for i in range(3)],1)/(2*h); Q=P-(s/np.maximum((G*G).sum(1),.2))[:,None]*G
        return S.project(Q,2) if proj else Q
    return g
def cut(V,F,s,snap=None,eps=.18):
    """split triangles along s=0. returns V,F,s"""
    E,FE=edges(F); s=s.copy()
    L=np.full(len(V),9.); l=np.linalg.norm(V[E[:,0]]-V[E[:,1]],axis=1); np.minimum.at(L,E[:,0],l); np.minimum.at(L,E[:,1],l)
    z=np.abs(s)<eps*L
    if snap is not None and z.any(): V=V.copy(); V[z]=snap(V[z],s[z])
    s[z]=0
    a,b=s[E[:,0]],s[E[:,1]]; mk=(np.sign(a)*np.sign(b)<0)
    if not mk.any(): return V,F,s
    t=(a/(a-b))[mk][:,None]; P=V[E[mk,0]]*(1-t)+V[E[mk,1]]*t
    V2,F2=split_edges(V,F,mk,E,FE,P); return V2,F2,np.r_[s,np.zeros(mk.sum())]
def dense(pts,step=.0015):
    pts=np.asarray(pts,float); 
    if len(pts)==2: 
        n=max(2,int(np.linalg.norm(pts[1]-pts[0])/step)); return pts[0]+(pts[1]-pts[0])*np.linspace(0,1,n)[:,None]
    t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1)**.6)]; cs=CubicSpline(t,pts,bc_type='natural')
    C=cs(np.linspace(0,t[-1],60*len(pts))); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]; n=max(3,int(L[-1]/step))
    q=np.linspace(0,L[-1],n); return np.stack([np.interp(q,L,C[:,i]) for i in range(3)],1)
def resample(C,step=.0015,closed=True):
    if closed: C=np.vstack([C,C[:1]])
    L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]; n=max(8,int(L[-1]/step)); q=np.linspace(0,L[-1],n,endpoint=not closed)
    return np.stack([np.interp(q,L,C[:,i]) for i in range(3)],1)
def roundcurve(C,r,step=.0015):
    """gaussian-smooth closed polyline -> rounds the corners with radius ~r"""
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(C,r/step*.55,axis=0,mode='wrap')
class Region:
    """closed curve on the body surface. segs: list of point lists (each splined; joints are corners)"""
    def __init__(s,name,segs,param,rnd=.006,mirror=False,ymin=None,surf=True):
        C=[dense(g) for g in segs]
        for i in range(len(C)-1):
            pass
        C=np.concatenate(C)
        if mirror:
            y=np.abs(C[:,1])<2.5e-3; j=np.nonzero(y&np.roll(y,-1)&(np.linalg.norm(np.roll(C,-1,0)-C,axis=1)>.012))[0]
            j=[a for a in j if a<len(C)-1]
            if len(j): C=np.roll(C,-(j[0]+1),0)
            C=np.concatenate([C,(C*[1,-1,1])[::-1]])
        C=resample(C); 
        if rnd: C=roundcurve(C,rnd)
        if surf: C=S.project(C,5)
        s.name=name; s.C=C; s.param=param; s.ymin=ymin; s.tree=cKDTree(C); s.path=Path(param(C)); s.surf=surf
    def signed(s,P):
        d,i=s.tree.query(P); n=len(s.C); best=d
        near=d<.05
        if near.any():
            Q=P[near]; ii=i[near]; b=np.full(len(Q),9.)
            for k in(-1,0):
                A=s.C[(ii+k)%n]; B=s.C[(ii+k+1)%n]; AB=B-A; t=np.clip(((Q-A)*AB).sum(1)/np.maximum((AB*AB).sum(1),1e-12),0,1); b=np.minimum(b,np.linalg.norm(Q-A-t[:,None]*AB,axis=1))
            best=d.copy(); best[near]=b
        ins=s.path.contains_points(s.param(P))
        if s.ymin is not None: ins&=np.abs(P[:,1])>s.ymin
        return np.where(ins,-best,best)
def p_side(P): return P[:,[0,2]]
def p_top(P): return P[:,[0,1]]
def p_sph(c):
    c=np.array(c,float); sg=np.sign(c[0])
    def g(P):
        d=P-c; r=np.hypot(d[:,0],d[:,1]); return np.stack([np.arctan2(d[:,1],d[:,0]*sg),np.arctan2(d[:,2],r)],1)
    return g
p_rear=p_sph([-1.25,0,.62]); p_front=p_sph([1.15,0,.50])
def bloops(F):
    """ordered boundary loops/chains"""
    E=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); k=np.sort(E,1); u,i,c=np.unique(k[:,0].astype(np.int64)*(1<<32)+k[:,1],return_index=True,return_counts=True)
    B=E[i[c==1]]; nxt={}
    for a,b in B: nxt.setdefault(int(a),[]).append(int(b))
    loops=[]; indeg={}
    for a,b in B: indeg[int(b)]=indeg.get(int(b),0)+1
    starts=[a for a in nxt if a not in indeg]
    def walk(a):
        L=[a]
        while nxt.get(L[-1]):
            b=nxt[L[-1]].pop(); 
            if b==L[0]: return L,True
            L.append(b)
        return L,False
    for a in starts:
        if nxt.get(a): loops.append(walk(a))
    for a in list(nxt):
        while nxt.get(a): loops.append(walk(a))
    return [(np.array(l),c) for l,c in loops if len(l)>2]
def vnormals(V,F):
    n=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]); N=np.zeros_like(V)
    for i in range(3): np.add.at(N,F[:,i],n)
    return N/np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-12)
def strip(rings,closed):
    """rings: list of (n,3) arrays -> V,F quads as tris"""
    n=len(rings[0]); V=np.concatenate(rings); F=[]
    m=n if closed else n-1; i=np.arange(m); j=(i+1)%n
    for k in range(len(rings)-1):
        a,b=k*n,(k+1)*n; F+=[np.stack([a+j,a+i,b+i],1),np.stack([a+j,b+i,b+j],1)]
    return V,np.concatenate(F)
def merge(parts):
    V,F,N,o=[],[],[],0
    for v,f,n in parts:
        V.append(v); F.append(f+o); N.append(n); o+=len(v)
    return np.concatenate(V),np.concatenate(F),np.concatenate(N)
def flange(V,F,N,prof,skip=None,dirs=None):
    """walls hanging from boundary loops. prof: [(outward,depth),...] first is (0,0)"""
    out=[]
    for L,cl in bloops(F):
        P=V[L]; n=N[L]
        if skip is not None and not cl: pass
        t=(np.roll(P,-1,0)-np.roll(P,1,0)) if cl else np.gradient(P,axis=0); t/=np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-9)
        o=np.cross(t,n); o/=np.maximum(np.linalg.norm(o,axis=1,keepdims=True),1e-9)
        if skip is not None:
            k=skip(P)
            if k.all(): continue
            en=k&~(np.roll(k,1)&np.roll(k,-1)); kf=k.copy(); k=k&~en
            for q in np.nonzero(en)[0]:
                w=P[q]-P[q-1] if not kf[q-1] else P[(q+1)%len(P)]-P[q]; w=w/max(np.linalg.norm(w),1e-9); o[q]=np.cross(w,n[q]); o[q,1]=0; o[q]/=max(np.linalg.norm(o[q]),1e-9)
            o=np.where(k[:,None],0,o); 
        else: k=np.zeros(len(P),bool); kf=k
        d=-n if dirs is None else dirs(P,n)
        R=[P+o*a+d*b*(~k)[:,None] for a,b in prof]; v,f=strip(R,cl)
        # analytic ring normals: blend n -> outward
        ns=[]
        for q in range(len(prof)):
            a=prof[min(q+1,len(prof)-1)]; b=prof[max(q-1,0)]; da,db=a[0]-b[0],a[1]-b[1]; l=np.hypot(da,db); m=n*(da/l)+o*(db/l) if q else n
            ns.append(m/np.maximum(np.linalg.norm(m,axis=1,keepdims=True),1e-9))
        nn=np.concatenate(ns); fk=kf[f%len(P)].all(1); out.append((v,f[~fk],nn))
    return out
