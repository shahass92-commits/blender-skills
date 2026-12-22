import numpy as np, pickle
import shape as S
from geom import *
import bl
from reduce import reduce
ROLL=lambda r,d:[(0,0),(.707*r,.293*r),(r,r),(r,d)]
def patch(P,k,ratio=.25,off=0.,prof=None,wall=None,floor=None):
    """decimated surface patch on the body with analytic normals -> (V,F,N) right half"""
    V,F=P[k]; 
    V,F=reduce(V,F,ratio*.62,curv=k in('DOORF','DOORR','FENDER','QUART','HOOD','TGATE','BUMPF'))
    c=np.abs(V[:,1])<8e-4; V=S.project(V,3); V[c,1]=0; N=S.normals(V); N[c,1]=0; N/=np.linalg.norm(N,axis=1,keepdims=True)
    out=[(V-N*off,F,N)] if floor is None else [(V-N*floor,F,N)]
    if prof: 
        base=V-N*off if floor is None else V
        out+=flange(base,F,N,prof,skip=lambda P:np.abs(P[:,1])<1e-6)
    return merge(out)
def mirror(m):
    V,F,N=m; k=[1,-1,1]; return merge([(V,F,N),(V*k,F[:,::-1],N*k)])
def mir1(m): V,F,N=m; k=[1,-1,1]; return V*k,F[:,::-1],N*k
def tube(C,r,n=10,ell=None,cap=True,up=None):
    """sweep; ell=(rn,rb) half sizes along surface normal / binormal; rounded-rect-ish"""
    C=np.asarray(C,float); T=np.gradient(C,axis=0); T/=np.linalg.norm(T,axis=1,keepdims=True); U=S.normals(C) if up is None else np.tile(up,(len(C),1)); B=np.cross(T,U); B/=np.linalg.norm(B,axis=1,keepdims=True); U=np.cross(B,T)
    a,b=(r,r) if ell is None else ell; th=np.linspace(0,2*np.pi,n,endpoint=False); p=.5 if ell else 1
    cu=np.sign(np.cos(th))*np.abs(np.cos(th))**p*a; cb=np.sign(np.sin(th))*np.abs(np.sin(th))**p*b
    V=(C[:,None]+cu[None,:,None]*U[:,None]+cb[None,:,None]*B[:,None]); m=len(C); V=V.reshape(-1,3); i=np.arange(m-1)[:,None]*n; j=np.arange(n)[None]; k=(j+1)%n
    q=np.stack([i+j,i+k,i+n+k,i+n+j],-1).reshape(-1,4); F=np.concatenate([q[:,[0,1,2]],q[:,[0,2,3]]])
    if cap: 
        for s,e in((0,1),(m-1,-1)):
            c=len(V); V=np.vstack([V,C[s]]); a_=np.arange(n)+s*n; b_=(np.arange(n)+1)%n+s*n; F=np.vstack([F,np.stack([np.full(n,c),b_,a_] if e==1 else [np.full(n,c),a_,b_],1)])
    # orient outward
    if (vnormals(V,F)[:n*m]*(V[:n*m]-np.repeat(C,n,0))).sum()<0: F=F[:,::-1]
    return V,F,vnormals(V,F)
def build(objs):
    """objs(name,(V,F,N),mat)"""
    D=pickle.load(open('panels.pkl','rb')); P=D['P']; pr=ROLL(.0016,.011)
    two=lambda n,k,m,**a:[objs(f'SM_EV_{n}_{s}',x,m) for s,x in zip(('R','L'),(lambda q:(q,mir1(q)))(patch(P,k,**a)))]
    one=lambda n,k,m,**a:objs(f'SM_EV_{n}',mirror(patch(P,k,**a)),m)
    one('BodyShell','QUART','Paint_PearlWhite',ratio=.34,prof=pr); one('Hood','HOOD','Paint_PearlWhite',ratio=.22,prof=pr); one('Tailgate','TGATE','Paint_PearlWhite',ratio=.28,prof=pr); one('BumperFront','BUMPF','Paint_PearlWhite',ratio=.30,prof=pr)
    two('Fender','FENDER','Paint_PearlWhite',ratio=.40,prof=pr); two('DoorFront','DOORF','Paint_PearlWhite',ratio=.36,prof=pr); two('DoorRear','DOORR','Paint_PearlWhite',ratio=.40,prof=pr)
    p2=ROLL(.0011,.008); two('HandleFront','HDLF','Paint_PearlWhite',ratio=.4,prof=p2); two('HandleRear','HDLR','Paint_PearlWhite',ratio=.4,prof=p2); two('TowCover','TOW','Paint_PearlWhite',ratio=.5,prof=p2)
    one('LowerCladding','LOW','Trim_SatinBlack',ratio=.10,prof=ROLL(.0012,.008))
    one('Windshield','WSG','Glass_Windshield',ratio=.12); one('WindshieldFrit','WSF','Trim_GlossBlack',ratio=.3,prof=pr); one('RoofGlass','ROOFG','Glass_Roof',ratio=.12,prof=pr)
    one('RearGlass','BLG','Glass_Privacy',ratio=.12); one('RearGlassFrit','BLF','Trim_GlossBlack',ratio=.3,prof=pr)
    two('Pillars','PILLAR','Trim_GlossBlack',ratio=.22,prof=pr); two('WindowFront','GF','Glass_Side',ratio=.15,off=.0015,prof=ROLL(.0008,.004)); two('WindowRear','GR','Glass_Privacy',ratio=.15,off=.0015,prof=ROLL(.0008,.004)); two('WindowQuarter','GQ','Glass_Privacy',ratio=.2,off=.0015,prof=ROLL(.0008,.004))
    one('RearClad','RBLK','Trim_GlossBlack',ratio=.35,off=.004,prof=pr); one('RearDiffuser','DIFF','Trim_SatinBlack',ratio=.5,off=.014,prof=pr); two('RearReflector','REFL','Lamp_Reflector',ratio=.4,off=.002,prof=ROLL(.001,.006))
    one('TailLens','TAIL','Lamp_RedLens',ratio=.30,prof=ROLL(.0014,.010))
    one('FrontPanel','CENTER','Trim_GlossBlack',ratio=.5,off=.010,prof=ROLL(.0014,.02)); two('HeadlampLens','HL','Glass_LampClear',ratio=.35,prof=ROLL(.0014,.006))
    two('AirCurtainFrame','CURTT','Trim_GlossBlack',ratio=.35,off=.003,prof=ROLL(.0014,.010))
    V,F=P['SEALS']; V,F=reduce(V,F,.20,3e-4,.02); V=S.project(V,2); N=S.normals(V); objs('SM_EV_Seals',mirror((V-N*.0160,F,N)),'Rubber_Seal')
    return D,P
