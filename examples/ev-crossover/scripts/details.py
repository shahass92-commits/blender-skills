import numpy as np, bpy, bl, shape as S
from reduce import reduce
from geom import *
from body import ROLL, patch, mirror, mir1, tube
from wheels import multi, lathe
from trace import Fr, Re, Sd, zF, zR, zr, top, side
def front(*yz): return S.raycast(np.array([[4.,-abs(y),z] for y,z in yz]),np.tile([-1.,0,0],(len(yz),1)))
def rear(*yz): return S.raycast(np.array([[-4.,-abs(y),z] for y,z in yz]),np.tile([1.,0,0],(len(yz),1)))
F_=lambda *p: Fr(*zF(*p))
def frame(P):
    """local frame on the body: normal, horizontal tangent, up tangent"""
    n=S.normals(P[None])[0]; t=np.cross([0,0,1.],n); t/=np.linalg.norm(t); return n,t,np.cross(n,t)
def sbox(c,ax,half,p=.25,nu=20,nv=10,taper=None,warp=None):
    """superellipsoid rounded box. ax: 3 axes rows, half sizes"""
    u=np.linspace(-np.pi/2,np.pi/2,nv+1); v=np.linspace(0,2*np.pi,nu,endpoint=False); e=lambda x:np.sign(x)*np.abs(x)**p
    U,W=np.meshgrid(u,v,indexing='ij'); X=np.stack([e(np.cos(U))*e(np.cos(W)),e(np.cos(U))*e(np.sin(W)),e(np.sin(U))],-1).reshape(-1,3)
    if warp: X=warp(X)
    V=np.asarray(c)+(X*np.asarray(half))@np.asarray(ax,float); i,j=np.meshgrid(np.arange(nv),np.arange(nu),indexing='ij'); a=(i*nu+j).ravel(); b=(i*nu+(j+1)%nu).ravel()
    F=np.concatenate([np.stack([a,b,b+nu],1),np.stack([a,b+nu,a+nu],1)])
    ar=np.linalg.norm(np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]),axis=1); F=F[ar>1e-12]
    # weld poles for normals
    r=np.round(V,6); _,ix,inv=np.unique(r,axis=0,return_index=True,return_inverse=True); V=V[ix]; F=inv.ravel()[F]; F=F[(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2])]
    if ((V[F].mean(1)-V.mean(0))*np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]])).sum()<0: F=F[:,::-1]
    return V,F,vnormals(V,F)
I3=np.eye(3)
def grid(fn,nu,nv,flip=False):
    u,v=np.meshgrid(np.linspace(0,1,nu),np.linspace(0,1,nv),indexing='ij'); V=fn(u.ravel(),v.ravel()); i,j=np.meshgrid(np.arange(nu-1),np.arange(nv-1),indexing='ij'); a=(i*nv+j).ravel()
    F=np.concatenate([np.stack([a,a+nv,a+nv+1],1),np.stack([a,a+nv+1,a+1],1)]); F=F[:,::-1] if flip else F; return V,F,vnormals(V,F)
def rod(a,b,r,n=8): 
    C=np.linspace(a,b,3); d=np.asarray(b,float)-a; up=np.array([0,0,1.]) if abs(d[2])<.9*np.linalg.norm(d) else np.array([1.,0,0]); return tube(C,r,n,up=up)
def onbody(C,off): C=S.project(np.asarray(C,float),6); return C+S.normals(C)*off
def smoothC(P,n=60):
    C=dense(P,.003); k=np.linspace(0,len(C)-1,n).astype(int); return C[k]
def sub(C,a,b,n):
    L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]; q=np.linspace(a,b,n); return np.stack([np.interp(q,L,C[:,i]) for i in range(3)],1),L[-1]
def pair(name,parts):
    """right + mirrored left objects"""
    multi(f'SM_EV_{name}_R',parts,(0,0,0)); multi(f'SM_EV_{name}_L',[(*mir1(p[:3]),p[3]) for p in parts],(0,0,0))
def both(parts): return parts+[(*mir1(p[:3]),p[3]) for p in parts]
# ------------------------------------------------------------------ lamps
def headlamps(P,D):
    A=[]; q=D['DRL']
    v,f,n=patch(P,'HL',ratio=.35,floor=.060,prof=[(0,.004),(-.002,.030),(-.004,.060)]); A.append((v,f,n,'Lamp_Housing'))
    a=smoothC(q['a'],30); b=smoothC(q['b'],60)
    for C in(a,b):
        A.append((*tube(onbody(C,-.013),.004,10,ell=(.0035,.0048)),'Lamp_WhiteDRL')); A.append((*tube(onbody(C,-.0205),.004,10,ell=(.0045,.0085)),'Trim_GlossBlack'))
    # inner shelf that follows the lower edge
    C=smoothC(F_((120,228),(200,252),(400,272),(690,292),(770,303)),40); A.append((*tube(onbody(C,-.030),.004,10,ell=(.016,.005)),'Trim_GlossBlack'))
    # projector modules
    for (x,y),w,h in(((205,228),.026,.0145),((345,243),.029,.0155),((490,255),.029,.0155),((615,268),.025,.013)):
        p=F_((x,y))[0]; n_,t,u=frame(p); ax=np.stack([t,u,n_]); c=p-n_*.040
        A.append((*sbox(c,ax,(w,h,.012),.22,28,8),'Chrome_Satin')); A.append((*sbox(c+n_*.0085,ax,(w*.86,h*.78,.0055),.22,28,6),'Lamp_Lens'))
        for s in(-.45,0,.45): A.append((*sbox(c+n_*.0125+t*s*w,ax,(w*.17,h*.34,.0022),.3,12,4),'Lamp_LowBeam'))
    pair('HeadlampUnit',A)
    # centre panel sensor bar line
    C=np.vstack([front((-0.0,.690)),front((.2,.690)),front((.33,.688))]); C=smoothC(C,30); C=np.vstack([(C*[1,-1,1])[::-1][:-1],C]); multi('SM_EV_FrontPanelTrim',[(*tube(onbody(C,-.0085),.002,8,ell=(.0016,.0022)),'Chrome_Satin')],(0,0,0))
def taillamps(P,D):
    T=D['TAILC']; A=[]
    mid=(T['lt'][:5]*.50+T['lb'][:5]*.50); Cc=onbody(smoothC(mid,60),0); 
    # centre strip (mirrored whole)
    L=np.linalg.norm(np.diff(Cc,axis=0),axis=1).sum(); k=np.abs(Cc[:,1])<.600; c=Cc[k]; c=np.vstack([(c*[1,-1,1])[::-1][:-1],c]); LED=[(*tube(onbody(c,.0005),.004,10,ell=(.0030,.0085)),'Lamp_RedLED')]
    # outboard: two short bars then cell pattern running round the corner
    te=np.vstack([T['lt'][4:6],T['bl_t'][:2]]); path=np.vstack([mid[4],(T['lt'][5]+T['lb'][5])/2,Sd((158,346.5))[0],Sd((184,364))[0]]); C=onbody(smoothC(path,200),0)
    pos=.004; Lt=sub(C,0,1,2)[1]
    first=True
    while pos<Lt-.02:
        ln=.074 if first else .0165; s,_=sub(C,pos,pos+ln,7 if first else 3); LED+=both([(*tube(onbody(s,.0005),.004,8,ell=(.0030,.0085)),'Lamp_RedLED')]); pos+=ln+(.010 if first else .0032); first=False
    multi('SM_EV_TailLED',LED,(0,0,0))
    # hook light guide + blade marker
    h=np.vstack([Sd((168,376.5))[0],(T['hk_o'][2]+T['hk_i'][2])/2,(T['hk_o'][3]+T['hk_i'][1])/2,(T['hk_o'][3]*.3+T['hk_i'][0]*.7)]); C=onbody(smoothC(h,40),0); C,_=sub(C,.01,sub(C,0,1,2)[1]-.012,30)
    b=onbody(smoothC(np.vstack([Sd((192,368.5),(210,374),(226,381))]),24),0)
    pair('TailMarker',[(*tube(C+S.normals(C)*.0003,.004,8,ell=(.0022,.0040)),'Lamp_Reflector'),(*tube(b+S.normals(b)*.0003,.004,8,ell=(.0020,.0030)),'Lamp_Reflector')])
# ------------------------------------------------------------------ front / rear fascia
def fascia(P,D):
    A=[(*mirror(patch(P,'GRIL',ratio=.4,floor=.085,prof=[(0,0),(-.002,.004),(-.004,.085)])),'Underbody')]
    for z,ym in((.300,.455),(.345,.415),(.392,.375)):
        C=smoothC(front((0,z),(ym*.5,z),(ym,z)),24); C=np.vstack([(C*[1,-1,1])[::-1][:-1],C]); A.append((*tube(onbody(C,-.030),.004,8,ell=(.014,.0045)),'Trim_GlossBlack'))
    for y in(.10,.20,.30,.38):
        a,b=front((y,.285 if y<.35 else .30),(y+.0,.435 if y<.35 else .40)); A+=both([(*rod(onbody([a],-.036)[0],onbody([b],-.036)[0],.0035,6),'Trim_GlossBlack')])
    p=front((0,.350))[0]; A.append((*sbox(p-[.010,0,0],np.array([[0,1.,0],[0,0,1],[1,0,0]]),(.062,.052,.012),.12,28,6),'Trim_SensorPanel'))
    multi('SM_EV_LowerGrille',A,(0,0,0))
    # lip of the splitter
    C=smoothC(np.vstack([front((0,.215),(.3,.215),(.6,.215)),side((1.90,.212))]),40); C=np.vstack([(C*[1,-1,1])[::-1][:-1],C]); multi('SM_EV_Splitter',[(*tube(onbody(C,.001),.004,10,ell=(.013,.0040)),'Trim_SatinBlack')],(0,0,0))
    # air curtain cavity + blade
    v=patch(P,'CURTO',ratio=.5,floor=.075,prof=[(0,.001),(-.010,.03),(-.022,.075)]); q=[(*v,'Trim_GlossBlack')]
    C=smoothC(F_((192,522),(280,527),(374,531)),20); q.append((*tube(onbody(C,-.018),.004,10,ell=(.020,.0045)),'Trim_GlossBlack')); q.append((*tube(onbody(C,.0012),.002,8,ell=(.0016,.0022)),'Chrome_Satin')); pair('AirCurtain',q)
    # number plate blank, bolts, camera, sensors
    B=[]
    def pl(u,v): 
        y=(u-.5)*.46; z=.500+v*.125; P_=S.raycast(np.stack([np.full(len(y),4.),y*.6,np.full(len(y),.56)],1),np.tile([-1.,0,0],(len(y),1))); return np.stack([P_[:,0]*0+front((.0,.56))[0][0]+.010-.16*y*y,y,z],1)
    g=grid(pl,17,3); g=g if g[2][:,0].mean()>0 else (g[0],g[1][:,::-1],-g[2]); B.append((*merge([g]+flange(*g,ROLL(.0015,.022))),'Plate_White'))
    for y in(-.165,.165):
        x=front((0,.56))[0][0]+.010-.16*y*y; v_,f,n,_=lathe([(0,.0062),(.0022,.0060),(.0030,.0042),(.0031,.0001)],14); R=np.array([[0,1.,0],[-1,0,0],[0,0,1]]); B.append((v_@R+[x,y,.545],f,n@R,'Trim_SatinBlack'))
    multi('SM_EV_PlateFront',B,(0,0,0))
    def disc(p,r,mat,ring=None,h=.0016):
        n_,t,u=frame(p); v_,f,n,_=lathe([(-.002,r),(h*.6,r),(h,r*.86),(h,.0001)],20); R=np.stack([t,-n_,u]); o=[(v_@R+p,f,n@R,mat)]
        if ((o[0][2]*n_).sum(1).mean())<0: o=[(o[0][0],o[0][1][:,::-1],-o[0][2],mat)]
        return o
    Z=[]; Z+=disc(front((0,.645))[0],.0080,'Trim_GlossBlack')
    for p in(F_((547,572))[0],F_((980,490))[0],F_((95,462))[0],Re((765,424))[0]*[1,1,1]+[0,0,-.06],Re((868,455))[0]): 
        p=S.project(p[None],6)[0]; Z+=both(disc(p,.0105,'Paint_PearlWhite',h=.0008)+disc(p+S.normals(p[None])[0]*.0006,.0072,'Paint_PearlWhite',h=.0009))
    multi('SM_EV_Sensors',Z,(0,0,0))
    # bonnet badge : two slanted bars
    c=S.project(F_((1160,210)),6)[0]; c[1]=0; c=S.project(c[None],6)[0]; n_=S.normals(c[None])[0]; t=np.array([0,1.,0]); u=np.cross(n_,t); E=[]
    for s in(-1,1):
        w=lambda X,s=s:np.stack([X[:,0]+.55*X[:,1]*(1),X[:,1],X[:,2]],1); E.append((*sbox(c+t*s*.017+n_*.002,np.stack([t,u,n_]),(.0075,.017,.003),.15,20,6,warp=w),'Chrome_Bright'))
    E.append((*sbox(c+n_*.002,np.stack([t,u,n_]),(.006,.006,.003),.3,14,6),'Chrome_Bright')); multi('SM_EV_Badge',E,(0,0,0))
    # tailgate handle slot & seam line under the hooks
    C=smoothC(rear((0,.683),(.05,.683),(.105,.684)),16); C=np.vstack([(C*[1,-1,1])[::-1][:-1],C]); multi('SM_EV_TailgateHandle',[(*tube(onbody(C,-.003),.004,8,ell=(.006,.0075)),'Trim_GlossBlack')],(0,0,0))
    T=D['TAILC']; h=T['hk_i'][0]; C=smoothC(np.vstack([rear((0,.752),(.35,.753)),h[None]+[0,.004,0]]),50); C=np.vstack([(C*[1,-1,1])[::-1][:-1],C]); multi('SM_EV_TailgateCrease',[(*tube(onbody(C,-.0006),.001,6,ell=(.0010,.0016)),'Rubber_Seal')],(0,0,0))
# ------------------------------------------------------------------ roof parts
def spoiler():
    YS=.605
    def sec(y,t,rnd=True):
        """closed xz section at half width y ; t in [0,1]"""
        k=abs(y)/YS; xt=-1.815+.075*k**2+.05*k**6; zt=1.402-.018*k**2-.030*k**6; xr=-1.415; zr=S.raycast(np.array([[xr,y,3.]]),np.array([[0,0,-1.]]))[0][2]+.0005
        s=(S.raycast(np.array([[xr+.02,y,3.]]),np.array([[0,0,-1.]]))[0][2]-zr)/.02
        return xr,zr,xt,zt,s
    ys=YS*np.sin(np.linspace(-1,1,41)*np.pi/2*.999); W=[];K=[]
    n1=14
    for y in ys:
        xr,zr,xt,zt,s=sec(y,0); a=np.linspace(0,1,n1); L=xr-xt
        # hermite top
        h00=2*a**3-3*a**2+1;h10=a**3-2*a**2+a;h01=-2*a**3+3*a**2;h11=a**3-a**2
        z=h00*zr+h10*(-s*L)*1.0+h01*zt+h11*(-.30*L); x=xr-L*a; topc=np.c_[x,np.full(n1,y),z]
        low=[]; xb=-1.63; zb=S.raycast(np.array([[xb,y,3.]]),np.array([[0,0,-1.]]))[0][2]+.001
        lip=np.array([[xt-.004,y,zt-.006],[xt-.002,y,zt-.013],[xt+.010,y,zt-.017]])
        a2=np.linspace(.1,1,8); e=np.array([xt+.010,zt-.017]); fz=e[1]+(zb-e[1])*a2+.006*np.sin(np.pi*a2); low=np.c_[e[0]+(xb-e[0])*a2,np.full(8,y),fz]
        W.append(topc);K.append(np.vstack([topc[-1:],lip,low]))
    def sheet(R,flip):
        R=np.array(R); m,n=R.shape[:2]; V=R.reshape(-1,3); i,j=np.meshgrid(np.arange(m-1),np.arange(n-1),indexing='ij'); a=(i*n+j).ravel(); F=np.concatenate([np.stack([a,a+n,a+n+1],1),np.stack([a,a+n+1,a+1],1)]); F=F[:,::-1] if flip else F; return V,F,vnormals(V,F)
    t=sheet(W,False); t=t if t[2][:,2].mean()>0 else (t[0],t[1][:,::-1],-t[2]); b=sheet(K,True); b=b if b[2][:,2].mean()<0 else (b[0],b[1][:,::-1],-b[2])
    A=[(*t,'Paint_PearlWhite'),(*b,'Trim_GlossBlack')]
    for q in(0,-1):  # end caps
        pts=np.vstack([W[q],K[q][1:]]); c=pts.mean(0); V=np.vstack([pts,c]); n=len(pts); F=np.stack([np.arange(n),(np.arange(n)+1)%n,np.full(n,n)],1); N=np.tile([0,-1. if q==0 else 1.,0],(n+1,1))
        if (vnormals(V,F)[:,1]*N[:,1]).sum()<0: F=F[:,::-1]
        A.append((V,F,N,'Trim_GlossBlack'))
    # flow-through slot inserts and high level stop lamp
    for s in(-1,1): A.append((*sbox((-1.735,s*.20,1.3868),I3,(.030,.135,.0050),.3,24,6),'Trim_SatinBlack'))
    A.append((*sbox((-1.8165,0,1.3925),I3,(.004,.135,.0036),.3,24,6),'Lamp_Reflector'))
    multi('SM_EV_Spoiler',A,(0,0,0))
def roof():
    # shark-fin antenna
    x0,x1=-1.40,-1.235; z=S.raycast(np.array([[-1.33,0,3.]]),np.array([[0,0,-1.]]))[0][2]
    def fin(u,v):
        a=2*np.pi*u; h=v; L=(1-h)**.75; cx=-1.305-.055*h**1.1; hw=.018*(1-h**1.6)+.0012; hl=.088*(1-h)**.8+.006; e=lambda t,p:np.sign(t)*np.abs(t)**p
        zz=np.interp(cx+hl*np.cos(a),[-1.5,-1.4,-1.3,-1.2,-1.1],S.raycast(np.array([[q,0,3.] for q in(-1.5,-1.4,-1.3,-1.2,-1.1)]),np.tile([0,0,-1.],(5,1)))[:,2])
        return np.stack([cx+hl*np.cos(a),hw*e(np.sin(a),.9),zz*(1-h)+h*(z+.056)-.002],1)
    g=grid(fin,33,12); g=g if (g[2][:,1]*np.sign(g[0][:,1])).sum()>0 else (g[0],g[1][:,::-1],-g[2]); multi('SM_EV_Antenna',[(*g,'Trim_GlossBlack')],(0,0,0))
    # wipers
    B=[]
    def ontop(xy): o=np.array([[x,y,3.] for x,y in xy]); return S.raycast(o,np.tile([0,0,-1.],(len(o),1)))
    for a in([(1.045,-.54),(1.092,-.28),(1.108,-.02)],[(1.108,.06),(1.094,.28),(1.050,.53)]):
        C=smoothC(ontop(a),24); B.append((*tube(onbody(C,.006),.004,8,ell=(.0050,.0040)),'Trim_SatinBlack'))
    multi('SM_EV_WipersFront',B,(0,0,0))
    C=smoothC(ontop([(-2.262,-.36),(-2.285,-.10),(-2.28,.22)]),24); multi('SM_EV_WiperRear',[(*tube(onbody(C,.010),.004,8,ell=(.007,.0045)),'Trim_SatinBlack'),(*sbox(onbody(ontop([(-2.285,-.02)]),.012)[0],I3,(.018,.035,.010),.4,16,8),'Trim_SatinBlack')],(0,0,0))
def mirrors():
    """slim aero door mirror: swept blade housing, near-frameless glass, LED indicator blade"""
    c=np.array([.652,-.957,1.094]); ca,sa=np.cos(.12),np.sin(.12); HY,HZ=.126,.057
    rot=lambda X:np.stack([X[:,0]*ca-X[:,1]*sa,X[:,0]*sa+X[:,1]*ca,X[:,2]],1); put=lambda X:rot(X)+c; e=lambda q,p:np.sign(q)*np.abs(q)**p
    def deform(x0,y,z,v):
        o=np.clip(-y/HY,-1,1); z=z*(1-.20*np.clip(o,0,1)**1.5+.05*np.clip(-o,0,1)); z=z+.006*o-.012*v; return np.stack([x0-.062*np.clip(o,0,1)**2*v-.009*(o+1)-.020*np.clip(-o,0,1)**2*v+.003*(z/HZ)*(1-v),y,z],-1)
    kv=lambda v:np.maximum((1-v**2.3)**.56,.010)
    nu,nv=60,18; th=np.linspace(0,2*np.pi,nu,endpoint=False); R=[]
    for v in np.linspace(0,1,nv)**.9: k=kv(v); R.append(deform(np.full(nu,-.052+.142*v),HY*k**.90*e(np.cos(th),.50),HZ*k*e(np.sin(th),.60),v))
    L=R[0]; m=L.mean(0); rg=[L,m+(L-m)*[1,.990,.982]+[-.0022,0,0],m+(L-m)*[1,.978,.958]+[-.0026,0,0],m+(L-m)*[1,.972,.946]+[.0095,0,0]]
    V=np.concatenate(R+rg); q=np.arange(nu); w=(q+1)%nu; F=[]
    for a in range(nv-1): F+=[np.stack([a*nu+q,a*nu+w,(a+1)*nu+w],1),np.stack([a*nu+q,(a+1)*nu+w,(a+1)*nu+q],1)]
    for a in range(nv,nv+3): F+=[np.stack([a*nu+q,(a+1)*nu+w,a*nu+w],1),np.stack([a*nu+q,(a+1)*nu+q,(a+1)*nu+w],1)]
    F=np.concatenate(F); N=vnormals(V,F); body=slice(0,nu*(nv-2))
    if (N[body]*(V[body]-m)).sum()<0: F=F[:,::-1]; N=-N
    A=[(put(V),F,rot(N),'Trim_GlossBlack')]
    rr=np.linspace(1,.03,12); gx=lambda y,z:-.052-.009*(1-y/HY)+.003*z/HZ+.0078-.0060*(1-(y/HY)**2)-.00125*(1-(z/HZ)**2) # convex, R about 1.3 m
    G=[]
    for r in rr: p=m+(L-m)*[1,.973*r,.948*r]; p[:,0]=gx(p[:,1],p[:,2]); G.append(p)
    V=np.concatenate(G); F=np.concatenate([np.concatenate([np.stack([a*nu+q,a*nu+w,(a+1)*nu+w],1),np.stack([a*nu+q,(a+1)*nu+w,(a+1)*nu+q],1)]) for a in range(len(rr)-1)]+[np.stack([np.full(nu-2,(len(rr)-1)*nu),(len(rr)-1)*nu+np.arange(1,nu-1),(len(rr)-1)*nu+np.arange(2,nu)],1)])
    h=1e-4; N=np.stack([np.ones(len(V)),-(gx(V[:,1]+h,V[:,2])-gx(V[:,1]-h,V[:,2]))/(2*h),-(gx(V[:,1],V[:,2]+h)-gx(V[:,1],V[:,2]-h))/(2*h)],1)*-1; N/=np.linalg.norm(N,axis=1,keepdims=True)
    A.append((put(V),F,rot(N),'Mirror_Glass'))
    def hug(ys,zf,off,ell,mat):
        P=[]; v=np.linspace(0,.998,500); k=kv(v)
        for y in ys:
            z=zf*HZ; ins=((np.abs(y)/(HY*k**.90))**(2/.50)+(np.abs(z)/(HZ*k))**(2/.60))<1; vi=v[ins].max() if ins.any() else 0.; P.append(deform(np.array(-.052+.142*vi+off),np.array(y),np.array(z),vi))
        C=dense(np.array(P),.004); return (*tube(put(C),.002,8,ell=ell,up=np.array([0,0,1.])),mat)
    A.append(hug(np.linspace(-.117,.104,18),-.30,.0003,(.0010,.0010),'Rubber_Seal')); A.append(hug(np.linspace(-.119,.010,14),-.44,.0008,(.0022,.0016),'Lamp_Indicator'))
    C=dense(np.array([[.772,-.798,1.020],[.752,-.833,1.028],[.725,-.868,1.042],[.695,-.902,1.054]]),.004); A.append((*tube(C,.01,18,ell=(.0085,.036),up=np.array([0,0,1.])),'Trim_GlossBlack')); A.append((*sbox((.772,-.810,1.019),I3,(.056,.020,.012),.5,24,10),'Trim_GlossBlack'))
    pair('Mirror',A)
# ------------------------------------------------------------------ hidden structure + interior
def tuck(a,m=.016):
    """keep interior trim at least m inside the body skin"""
    V=np.array(a[0],float); 
    for _ in range(4):
        h=1e-3; f0=S.f(*V.T); g=np.stack([(S.f(*(V+h*e).T)-S.f(*(V-h*e).T))/(2*h) for e in np.eye(3)],1); L=np.maximum(np.linalg.norm(g,axis=1),1e-6); d=f0/L; w=(d>-m)&(V[:,2]>.55)&(d<.2)
        V[w]-=(g[w]/L[w,None])*(d[w]+m)[:,None]
    return (V,)+tuple(a[1:])
def mouldings():
    A=[]
    m=90; xs=np.linspace(-1.040,.985,m); C=side(*zip(xs,S.zstrip(xs))); y=np.convolve(np.pad(C[:,1],6,'edge'),np.ones(13)/13,'valid'); C[:,1]=y
    wd=.0080*np.clip((1.02-xs)/.55,.25,1)*np.clip((xs+1.045)/.05,.30,1); T=np.gradient(C,axis=0); T/=np.linalg.norm(T,axis=1,keepdims=True); Bn=np.stack([-T[:,2],0*xs,T[:,0]],1); Bn/=np.linalg.norm(Bn,axis=1,keepdims=True)
    k=16; th=np.linspace(0,2*np.pi,k,endpoint=False); cy=np.sign(np.cos(th))*np.abs(np.cos(th))**.8*.0042; cz=np.sign(np.sin(th))*np.abs(np.sin(th))**.7
    v=(C[:,None]+np.array([0,-1.,0])*cy[None,:,None]+Bn[:,None]*(cz[None]*wd[:,None])[:,:,None]).reshape(-1,3); i=np.arange(m-1)[:,None]*k; j=np.arange(k)[None]; jn=(j+1)%k
    q=np.stack([i+j,i+jn,i+k+jn,i+k+j],-1).reshape(-1,4); f=np.concatenate([q[:,[0,1,2]],q[:,[0,2,3]]]+[np.stack([np.full(k-2,o),o+np.arange(1,k-1),o+np.arange(2,k)],1)[:,::s_] for o,s_ in((0,-1),((m-1)*k,1))])
    n=vnormals(v,f); n=n if (n*(v-np.repeat(C,k,0))).sum()>0 else -n; A.append((v,f,n,'Chrome_Satin'))
    a=np.radians(np.linspace(-6,186,80)); r=S.RBAND+.004; q=np.stack([S.XR+r*np.cos(a),S.HUBZ+r*np.sin(a)],1); q=q[(q[:,1]>.335)]; C=side(*q); C=C+S.normals(C)*.0006; A.append((*tube(C,.002,8,ell=(.0014,.0030)),'Chrome_Satin'))
    pair('SideMoulding',A)
def liners(P):
    A=[]
    for xc in(S.XF,S.XR):
        th=np.linspace(np.radians(-28),np.radians(208),44); R=S.RARCH+.006
        def lf(u,v,xc=xc): a=np.interp(u,np.linspace(0,1,44),th); return np.stack([xc+R*np.cos(a),-.945+.40*v+.030,S.HUBZ+R*np.sin(a)],1)
        g=grid(lf,44,3); c=np.array([xc,0,S.HUBZ]); d=(g[2][:,[0,2]]*(g[0]-c)[:,[0,2]]).sum(); g=g if d<0 else (g[0],g[1][:,::-1],-g[2])
        y=lambda x:np.array([S.raycast(np.array([[q,-3.,z]]),np.array([[0,1.,0]]))[0][1] for q,z in x])
        V=g[0]; o=V[:,1]<-.90; V=V.copy(); V[o,1]=y(np.c_[np.clip(V[o,0],-2.3,1.98),V[o,2]])+.012; A.append((V,g[1],g[2],'Underbody'))
        def wl(u,v,xc=xc): a=np.interp(u,np.linspace(0,1,44),th); r=v*R; return np.stack([xc+r*np.cos(a),np.full(len(a),-.516),S.HUBZ+r*np.sin(a)],1)
        g=grid(wl,44,3); g=g if g[2][:,1].mean()<0 else (g[0],g[1][:,::-1],-g[2]); A.append((*g,'Underbody'))
    multi('SM_EV_WheelLiners',both(A),(0,0,0))
def interior(P):
    A=[]
    # headliner / inner shell : inner offset of the opaque body, seen through the glass
    for k,r,o in(('PILLAR',.06,.014),('WSF',.10,.012),('BLF',.10,.012)):
        v,f=reduce(*P[k],r,4e-4,.08); v=S.project(v,2); n=S.normals(v); A.append((*mirror((v-n*o,f[:,::-1],-n)),'Cabin_Headliner'))
    for k,w,r,o in(('QUART',lambda c:(c[:,2]>1.0)|((c[:,0]<-1.0)&(c[:,2]>.55)),.05,.018),('DOORF',lambda c:c[:,2]>.80,.05,.018),('DOORR',lambda c:c[:,2]>.80,.05,.018),('TGATE',lambda c:c[:,2]>.5,.06,.022),('TAIL',lambda c:c[:,2]>.5,.10,.030)):
        V,F=P[k]; q=clean(V,F[w(V[F].mean(1))]); v,f=reduce(*q,r,4e-4,.08); v=S.project(v,2); n=S.normals(v); A.append((*mirror((v-n*o,f[:,::-1],-n)),'Cabin_Headliner'))
    # door cards
    def dc(u,v): x=-1.10+2.10*u; z=.30+.74*v; return np.stack([x,-(S.W(x,z)-.075-.055*S.sstep((z-.55)/.5)*0-.02*(np.sin(np.clip((z-.62)/.08,-1,1)*np.pi/2)+1)),z],1)
    g=grid(dc,30,16); g=g if g[2][:,1].mean()>0 else (g[0],g[1][:,::-1],-g[2]); A+=both([(*g,'Cabin_Black')])
    A+=both([(*sbox((x,-.795,.86),I3,(.24,.035,.022),.4,20,8),'Cabin_Leather') for x in(.28,-.72)])
    box=lambda c,h,m,p=.3,w=None,nu=20,nv=10,ax=I3:A.append((*sbox(c,ax,h,p,nu,nv,warp=w),m))
    box((-.35,0,.285),(1.60,.80,.02),'Cabin_Black',.1); box((-1.78,0,.80),(.46,.64,.02),'Cabin_Black',.15); box((-1.38,0,.60),(.03,.72,.22),'Cabin_Black',.2)
    # dashboard, twin screen, console
    w=lambda X:np.stack([X[:,0]-.18*X[:,1]**2,X[:,1],X[:,2]*(1-.25*np.clip(X[:,0],-1,0)*-1)],1)
    box((.80,0,.925),(.25,.655,.070),'Cabin_Leather',.42,w,40,16); box((.78,0,.78),(.18,.66,.15),'Cabin_Black',.4,w,32,12); box((.620,.02,.86),(.012,.56,.010),'Cabin_Ambient',.3)
    a=np.radians(-14); T=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]); box((.665,.17,1.005),(.010,.345,.062),'Trim_GlossBlack',.14,None,32,8,T)
    for y,s in((.345,.155),(.0,.170)): box((.6545,y,1.004),(.0022,s,.052),'Cabin_Screen',.10,None,28,4,T)
    box((.18,0,.52),(.46,.105,.10),'Cabin_Leather',.3); box((.10,0,.615),(.30,.085,.012),'Trim_GlossBlack',.2)
    # seats
    def seat(x,y,w=1.):
        r=np.radians(20); B=np.array([[np.cos(r),0,np.sin(r)],[0,1,0],[-np.sin(r),0,np.cos(r)]])
        cu=lambda X:np.stack([X[:,0],X[:,1],X[:,2]+.42*np.abs(X[:,1])**3*(X[:,2]>-.2)],1); bk=lambda X:np.stack([X[:,0]+.55*np.abs(X[:,1])**3*(X[:,0]>-.2)+.18*np.sin(X[:,2]*3),X[:,1]*(1-.16*np.clip(X[:,2],0,1)),X[:,2]],1)
        box((x,y,.525),(.265,.255*w,.075),'Cabin_Leather',.45,cu,26,10); box((x-.03,y,.40),(.24,.22*w,.08),'Cabin_Black',.3)
        box((x-.355,y,.845),(.062,.245*w,.315),'Cabin_Leather',.45,bk,26,14,B); box((x-.480,y,1.205),(.045,.130,.072),'Cabin_Leather',.5,None,24,12,B)
        for s in(-.05,.05): A.append((*rod((x-.468,y+s,1.10),(x-.480,y+s,1.18),.006),'Chrome_Satin'))
        box((x-.312,y,.86),(.008,.10*w,.22),'Cabin_Accent',.4,None,20,8,B)
    seat(.10,.375); seat(.10,-.375); 
    for y in(-.40,.40): seat(-.86,y,1.02)
    r=np.radians(22); B=np.array([[np.cos(r),0,np.sin(r)],[0,1,0],[-np.sin(r),0,np.cos(r)]]); box((-.86,0,.53),(.25,.17,.07),'Cabin_Leather',.4); box((-1.215,0,.82),(.05,.17,.28),'Cabin_Leather',.4,None,20,12,B)
    # steering wheel (LHD)
    t=np.radians(24); c=np.array([.475,.375,.915]); ux=np.array([0,1.,0]); uz=np.array([-np.sin(t)*-1,0,np.cos(t)]); an=np.linspace(0,2*np.pi,49); e=lambda q:np.sign(q)*np.abs(q)**.88
    C=c+.178*e(np.cos(an))[:,None]*ux+.168*e(np.sin(an))[:,None]*uz; ax=np.cross(ux,uz); A.append((*tube(C,.0155,12,cap=False,up=ax),'Cabin_Leather'))
    X=np.stack([ux,uz,ax]); A.append((*sbox(c+ax*.0,X,(.066,.050,.022),.45,28,10),'Cabin_Black')); A.append((*sbox(c,X,(.165,.015,.009),.4,20,8),'Trim_GlossBlack')); A.append((*sbox(c-uz*.08,X,(.018,.085,.009),.4,20,8),'Trim_GlossBlack')); A.append((*rod(c,c+np.array([.30,0,-.10]),.03,12),'Cabin_Black'))
    box((.33,0,1.300),(.012,.110,.030),'Trim_GlossBlack',.35); A.append((*rod((.335,0,1.31),(.36,0,1.365),.007),'Trim_SatinBlack'))
    A=[tuck(a) for a in A]
    multi('SM_EV_Interior',A,(0,0,0))
def build(objs):
    import pickle; D=pickle.load(open('panels.pkl','rb')); P=D['P']
    bl.M('Lamp_Lens',(.55,.62,.72),.03,.0,1.,.01); bl.M('Lamp_LowBeam',(1,1,1),.3,em=(.90,.95,1.),es=3.5); bl.M('Lamp_Indicator',(.85,.55,.22),.15,em=(1.,.55,.14),es=.9); bl.M('Trim_SensorPanel',(.018,.018,.020),.35); bl.M('Plate_White',(.80,.80,.79),.4,0,.5)
    bl.M('Mirror_Glass',(.80,.83,.86),.02,1.); bl.M('Cabin_Black',(.018,.018,.019),.7); bl.M('Cabin_Leather',(.060,.058,.057),.52); bl.M('Cabin_Accent',(.30,.29,.28),.6); bl.M('Cabin_Headliner',(.045,.045,.047),.9); bl.M('Cabin_Screen',(.004,.006,.010),.08,em=(.05,.16,.32),es=.9); bl.M('Cabin_Ambient',(.1,.3,.6),.4,em=(.10,.42,1.),es=1.6)
    headlamps(P,D); taillamps(P,D); fascia(P,D); spoiler(); roof(); mirrors(); mouldings(); liners(P); interior(P)
