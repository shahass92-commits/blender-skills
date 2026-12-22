import os
import shape as S
import numpy as np, bpy, bl, shapely, shapely.geometry as sg, shapely.affinity as sa
from shapely.ops import unary_union
from geom import *
from body import ROLL
from reduce import reduce
HUBY=.800
def lathe(prof,n=96,uvv=None,rep=1.,ref=(0.,0.)):
    """prof (axial,r) -> V in (x=r cos, y=-axial, z=r sin)"""
    p=np.array(prof,float); th=np.linspace(0,2*np.pi,n+1); m=len(p)
    V=np.stack([p[:,1][:,None]*np.cos(th),-np.repeat(p[:,0][:,None],n+1,1),p[:,1][:,None]*np.sin(th)],-1).reshape(-1,3)
    d=np.gradient(p,axis=0); nr=np.stack([-d[:,1],d[:,0]],1); nr/=np.maximum(np.linalg.norm(nr,axis=1,keepdims=True),1e-9)  # (axial,r) normal
    if (nr*(p-np.array(ref))).sum()<0: nr=-nr
    i,j=np.meshgrid(np.arange(m-1),np.arange(n),indexing='ij'); a=(i*(n+1)+j).ravel(); b=a+1; c=a+n+1; e=c+1
    F=np.concatenate([np.stack([a,b,e],1),np.stack([a,e,c],1)])
    N=np.stack([nr[:,1][:,None]*np.cos(th),-np.repeat(nr[:,0][:,None],n+1,1),nr[:,1][:,None]*np.sin(th)],-1).reshape(-1,3)
    fn=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]); F=np.where(((fn*N[F].mean(1)).sum(1)<0)[:,None],F[:,::-1],F)
    uv=None
    if uvv is not None: uv=np.stack([np.tile(th/(2*np.pi)*rep,m),np.repeat(uvv,n+1)],-1)
    return V,F,N,uv
def flipn(m): V,F,N,uv=m; return V,F[:,::-1],-N,uv
def bez(p,q,n=6):
    return p
def polar(pts): return [(t,r) for t,r in pts]
def arc(t0,t1,r,n=10): a=np.linspace(t0,t1,n); return [(r*np.sin(x),r*np.cos(x)) for x in a]
RO=.2725   # inner edge of rim ring
def spoke_shapes():
    """2D (tangential t, radial r) shapes of one of five spokes"""
    blade=sg.Polygon([(-.0075,.040),(.0085,.040),(.0135,.110),(.0215,.170),(.0330,.214),(.0420,.238),(.0215,.280),(-.0140,.280),(-.0095,.236),(-.0050,.170),(-.0055,.100)])
    arm=sg.Polygon([(.0100,.140),(.0240,.176),(.0450,.212),(.0830,.2475),(.0990,.262),(.1150,.250),(.0960,.2330),(.0560,.190),(.0260,.150),(.0110,.112)])
    web=sg.Polygon([(.030,.20),(.0420,.238),(.0215,.280),(.100,.270),(.0860,.2480),(.045,.212)])
    return blade.buffer(.002).buffer(-.002),arm.buffer(.002).buffer(-.002),web
def sdist(poly):
    B=poly.boundary
    def f(xy):
        p=shapely.points(xy); d=shapely.distance(p,B); return np.where(shapely.contains(poly,p),-d,d)
    return f
def face_h(r):   # axial height of the wheel face, gentle concave dish
    return .086+.022*S.sstep((r-.05)/.21)-.004*np.exp(-((r-.16)/.05)**2)
def build_rim():
    bl_,arm,web=[],[],[]
    b,a,w=spoke_shapes()
    for k in range(5):
        an=-72*k; bl_.append(sa.rotate(b,an,origin=(0,0))); arm.append(sa.rotate(a,an,origin=(0,0))); web.append(sa.rotate(w,an,origin=(0,0)))
    disc=sg.Point(0,0).buffer(.2885,quad_segs=48); hub=sg.Point(0,0).buffer(.062,quad_segs=32); ring=disc.difference(sg.Point(0,0).buffer(RO,quad_segs=48))
    solid=unary_union([ring,hub]+bl_+arm).buffer(.0045).buffer(-.009).buffer(.0045).intersection(disc)
    # slim the pockets between blade and arm
    win=disc.difference(solid); win=unary_union([g for g in (win.geoms if hasattr(win,'geoms') else [win]) if g.area>2e-5])
    edge=win.buffer(.0042).intersection(sg.Point(0,0).buffer(.281)).difference(sg.Point(0,0).buffer(.150))
    big=unary_union([g for g in win.geoms if g.area>.004]); edge=big.buffer(.0040).difference(sg.Point(0,0).buffer(.135))
    silver=unary_union(bl_+[edge,sg.Point(0,0).buffer(.2885,quad_segs=48).difference(sg.Point(0,0).buffer(.2810,quad_segs=48))]).intersection(disc).difference(hub.buffer(-.004)).buffer(-.0008).buffer(.0008)
    win=win.simplify(6e-5); silver=silver.simplify(6e-5)
    # triangulated disc
    h=.0062; pts=[]
    for r in np.arange(h,.2885,h):
        n=max(6,int(round(2*np.pi*r/h))); t=np.arange(n)*2*np.pi/n+r*37; pts.append(np.c_[r*np.cos(t),r*np.sin(t)])
    n=300; t=np.arange(n)*2*np.pi/n; pts.append(np.c_[.2885*np.cos(t),.2885*np.sin(t)]); pts=np.concatenate(pts)
    from scipy.spatial import Delaunay
    F=Delaunay(pts).simplices; V=np.c_[pts,np.zeros(len(pts))]
    a2=np.cross(np.c_[V[F[:,1]]-V[F[:,0]]],V[F[:,2]]-V[F[:,0]])[:,2]; F=np.where((a2<0)[:,None],F[:,::-1],F)
    dw=sdist(win); ds=sdist(silver)
    tg=lambda P:np.where(np.minimum(np.abs(dw(P[:,:2])),np.abs(ds(P[:,:2])))<.0028,.0022,np.where(np.minimum(np.abs(dw(P[:,:2])),np.abs(ds(P[:,:2])))<.006,.0040,.0068))
    V,F=refine(V,F,tg,False,3)
    for fld,lv in ((dw,0),(ds,-.0006),(ds,.0006)):
        s=fld(V[:,:2])-lv; V,F,_=cut(V,F,s,snapper(lambda P,fld=fld:fld(P[:,:2]),False),eps=.22)
    print('rim raw',len(F)); c=V[F].mean(1)[:,:2]; w=dw(c)<0; s=ds(c)
    sil=clean(V,F[(~w)&(s<-.0006)]); blk=clean(V,F[(~w)&(s>-.0006)])
    def lift(v,off): r=np.hypot(v[:,0],v[:,1]); return np.c_[v[:,0],-(face_h(r)-off),v[:,1]]
    out=[]
    for (v,f),off,mat,prof,ra in((sil,0,'Alloy_Machined',[(0,0),(.0007,.0007),(.0007,.0045)],.06),(blk,.0035,'Alloy_Black',ROLL(.0022,.040),.06)):
        q=np.c_[v[:,:2],np.zeros(len(v))]; q,f=reduce(q,f,ra,1.6e-4,.05)
        q=lift(q,off); f=f[:,::-1]; n=vnormals(q,f)
        if n[:,1].mean()>0: f=f[:,::-1]; n=-n
        r=np.hypot(q[:,0],q[:,2]); e=1e-3; dh=(face_h(r+e)-face_h(r-e))/(2*e); n=np.c_[-0+dh*q[:,0]/np.maximum(r,1e-6),-np.ones(len(q)),dh*q[:,2]/np.maximum(r,1e-6)]; n[:,[0,2]]*=-1; n/=np.linalg.norm(n,axis=1,keepdims=True)
        out.append((*merge([(q,f,n)]+flange(q,f,n,prof)),mat))
    print('rim',[len(o[1]) for o in out]); return out
def disc_mesh():
    h=.0085; pts=[]
    for r in np.linspace(.092,.178,11):
        n=int(round(2*np.pi*r/h)); t=np.arange(n)*2*np.pi/n+r*31; pts.append(np.c_[r*np.cos(t),r*np.sin(t)])
    pts=np.concatenate(pts); from scipy.spatial import Delaunay
    F=Delaunay(pts).simplices; V=np.c_[pts,0*pts[:,0]]; c=V[F].mean(1); F=F[np.hypot(c[:,0],c[:,1])>.0925]
    a2=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]])[:,2]; F=np.where((a2<0)[:,None],F[:,::-1],F)
    H=[sg.Point(r*np.cos(a),r*np.sin(a)).buffer(.0033,quad_segs=4) for k in range(20) for r,a in((.112,k*np.pi/10),(.134,k*np.pi/10+.10),(.156,k*np.pi/10+.20))]
    U=unary_union(H); f=sdist(U); V,F=refine(V,F,lambda P:np.where(np.abs(f(P[:,:2]))<.0022,.0022,.009),False,3); V,F,_=cut(V,F,f(V[:,:2]),snapper(lambda P:f(P[:,:2]),False),eps=.12); c=V[F].mean(1); F=F[f(c[:,:2])>0]; V,F=clean(V,F)
    return reduce(V,F,.10,2.2e-4,.04)
def build_disc():
    v,f=disc_mesh(); A=.036
    q=np.c_[v[:,0],np.full(len(v),-A),v[:,1]]; n=np.tile([0,-1.,0],(len(q),1))
    if vnormals(q,f)[:,1].mean()>0: f=f[:,::-1]
    face=merge([(q,f,n)]+flange(q,f,n,[(0,0),(0,.006)]))
    p=[(.0,.0925),(.0,.178),(.006,.178)]
    rim=lathe([(.016,.092),(.016,.178)],48)[:3]; ed=lathe([(.036,.1785),(.029,.1785)],72)[:3]; ed2=lathe([(.016,.1785),(.009,.1785)],72)[:3]; core=lathe([(.029,.172),(.016,.172)],48)[:3]; back=lathe([(.009,.092),(.009,.178)],48,ref=(.05,.13))[:3]; mid=lathe([(.029,.092),(.029,.178)],48,ref=(.05,.13))[:3]
    hat=lathe([(.036,.0935),(.040,.092),(.052,.088),(.058,.082),(.060,.074),(.060,.02)],48)[:3]
    return [(*merge([face,rim,mid,back,ed,ed2]),'Brake_Steel'),(*merge([core]),'Trim_SatinBlack'),(*hat,'Alloy_Black')]
def build_caliper():
    """six-piston monobloc, polar-mapped rounded block"""
    nu,nv=46,18; u=np.linspace(-1,1,nu); th=np.linspace(0,2*np.pi,nv*2,endpoint=False); V=[]
    for a in u:
        k=max(1-abs(a)**7,0)**.5; k=max(k,.02)
        for t in th:
            c,s=np.cos(t),np.sin(t); p=.34; cc=np.sign(c)*abs(c)**p; ss=np.sign(s)*abs(s)**p
            bulge=.0045*(np.cos(a*np.pi*2.0*1.5)**2)*(cc>.2)
            ax=.022+.043*cc*k**.45+bulge; r=.156+(.040-.004*abs(a))*ss*k**.5
            r-= .012*(abs(a)>.62)*(ss<0)*(-ss)*0
            A=a*np.radians(36); V.append((r*np.cos(A),-ax,r*np.sin(A)))
    V=np.array(V); m=nv*2; i,j=np.meshgrid(np.arange(nu-1),np.arange(m),indexing='ij'); a=(i*m+j).ravel(); b=(i*m+(j+1)%m).ravel(); F=np.concatenate([np.stack([a,b,b+m],1),np.stack([a,b+m,a+m],1)])
    for s in(0,nu-1):
        c=len(V); V=np.vstack([V,V[s*m:(s+1)*m].mean(0)]); q=np.arange(m)+s*m; w=(np.arange(m)+1)%m+s*m; F=np.vstack([F,np.stack([np.full(m,c),w,q] if s==0 else [np.full(m,c),q,w],1)])
    N=vnormals(V,F); ctr=V.mean(0)
    if ((V-ctr)*N).sum()<0: F=F[:,::-1]; N=-N
    out=[(V,F,N,'Caliper_Yellow')]
    # bolts + pad window
    for A in(-26,-9,9,26):
        a=np.radians(A); C=np.array([.156*np.cos(a),0,.156*np.sin(a)]); v,f,n,_=lathe([(.060,.0062),(.0715,.0062),(.0722,.0052),(.0722,.0001)],12); out.append((v+C,f,n,'Trim_SatinBlack'))
    return out
def tyre():
    s=[(.100,.280),(.108,.2860),(.1165,.2915),(.1215,.2990),(.1255,.3080),(.1272,.3180),(.1268,.3280),(.1240,.3385),(.1185,.3480)]
    vs=np.linspace(0,1,len(s)); side=lathe(s,96,vs,-1.,(0.,.31))
    in_=lathe([(-a,r) for a,r in s[::-1]],96,1-vs,1.,(0.,.31))
    g=lambda c:[(c+.0052,None),(c+.0040,-.0068),(c-.0040,-.0068),(c-.0052,None)]
    crown=lambda a:.3655-.35*a*a-9.*a**4
    p=[(.1185,.3480),(.1145,.3530),(.1085,.3572),(.0990,.3610)]
    for c in(.064,.0225,-.0225,-.064):
        for a,d in g(c): p.append((a,crown(a)+(d or 0)))
    p+=[(-.0990,.3610),(-.1085,.3572),(-.1145,.3530),(-.1185,.3480)]
    p=np.array(p); vv=(p[:,0]+.1185)/.237; q=[]; w=[]
    # duplicate groove shoulders for crisp shading
    for k in range(len(p)): q.append(p[k]); w.append(vv[k])
    tr=lathe(q,96,np.array(w),24.,(0.,.0))
    # flat shading of groove walls
    return side,in_,tr
def multi(name,parts,loc,coll=None,mesh=None):
    if mesh is None:
        o=0;V=[];F=[];N=[];mi=[];mats=[];UV=[]
        for p in parts:
            v,f,n,m=p[:4]; uv=p[4] if len(p)>4 and p[4] is not None else np.zeros((len(v),2))
            if m not in mats: mats.append(m)
            V.append(v);F.append(f+o);N.append(n);UV.append(uv);mi.append(np.full(len(f),mats.index(m)));o+=len(v)
        ob=bl.mesh(name,np.concatenate(V),np.concatenate(F),np.concatenate(N),None,np.concatenate(UV) if any(len(p)>4 and p[4] is not None for p in parts) else None,coll)
        for m in mats: ob.data.materials.append(bl.MATS[m])
        ob.data.polygons.foreach_set('material_index',np.concatenate(mi).astype(np.int32)); ob.data.update()
    else:
        ob=bpy.data.objects.new(name,mesh); (coll or bpy.context.scene.collection).objects.link(ob)
    ob.location=loc; return ob
def mirp(parts):
    k=np.array([1,-1,1]); return [(p[0]*k,p[1][:,::-1],p[2]*k,p[3],(p[4]*[-1,1] if p[3]!='Tyre_Sidewall' else p[4]*[-1,1]) if len(p)>4 and p[4] is not None else None) for p in parts]
def mats():
    bl.M('Alloy_Machined',(.70,.71,.73),.17,1.,.6,.04); bl.M('Alloy_Black',(.010,.010,.012),.22,.4,1.,.04); bl.M('Alloy_Barrel',(.035,.036,.04),.38,.8); bl.M('Brake_Steel',(.42,.42,.43),.30,1.); bl.M('Caliper_Yellow',(.90,.42,.0),.28,0,1.,.03)
    for n,f in(('Tyre_Sidewall','T_EV_TyreSidewall_N.png'),('Tyre_Tread','T_EV_TyreTread_N.png')):
        m=bl.M(n,(.014,.014,.0145),.72 if 'Side' in n else .88); nt=m.node_tree; im=bpy.data.images.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),f)); im.colorspace_settings.name='Non-Color'
        t=nt.nodes.new('ShaderNodeTexImage'); t.image=im; q=nt.nodes.new('ShaderNodeNormalMap'); q.inputs[0].default_value=1.0; nt.links.new(t.outputs[0],q.inputs[1]); nt.links.new(q.outputs[0],nt.nodes['Principled BSDF'].inputs['Normal'])
def wheel_parts():
    sd,ins,tr=tyre()
    P=[(sd[0],sd[1],sd[2],'Tyre_Sidewall',sd[3]),(ins[0],ins[1],ins[2],'Tyre_Sidewall',ins[3]),(tr[0],tr[1],tr[2],'Tyre_Tread',tr[3])]
    P+=build_rim()
    lip=lathe([(.1085,.2800),(.1105,.2860),(.1150,.2885),(.1165,.2905),(.1155,.2925),(.108,.2935)],96,ref=(.09,.287)); P.append((*lip[:3],'Alloy_Machined'))
    bar=lathe([(.104,.2885),(.098,.2740),(.085,.2660),(.050,.2580),(-.060,.2540),(-.100,.262),(-.112,.286)],72,ref=(0.,.9)); P.append((*bar[:3],'Alloy_Barrel'))
    cap=lathe([(.082,.0330),(.0905,.0325),(.0925,.0305),(.0935,.027),(.0940,.0001)],40); P.append((*cap[:3],'Trim_GlossBlack')); r=lathe([(.0925,.0305),(.0940,.0285),(.0937,.0262)],40); P.append((*r[:3],'Alloy_Machined'))
    for k in range(5):
        a=np.radians(72*k+36+90); C=np.array([.0470*np.cos(a),0,.0470*np.sin(a)]); v,f,n,_=lathe([(.080,.0085),(.0895,.0085),(.0905,.0070),(.0905,.0045),(.086,.0040),(.086,.0001)],12); P.append((v+C,f,n,'Chrome_Satin'))
    return P
def build(objs):
    mats(); W=wheel_parts(); print('wheel tris',sum(len(p[1]) for p in W)); B=build_disc(); C=build_caliper(); print('brake tris',sum(len(p[1]) for p in B+C))
    WL,BL_,CL=mirp(W),mirp(B),mirp(C); me={}
    for ax,x in(('F',1.45),('R',-1.45)):
        for s,sg_ in(('R',-1),('L',1)):
            for nm_,p in(('Wheel',W if s=='R' else WL),('BrakeDisc',B if s=='R' else BL_),('Caliper',C if s=='R' else CL)):
                k=(nm_,s); o=multi(f'SM_EV_{nm_}_{ax}{s}',p,(x,sg_*HUBY,.365),mesh=me.get(k)); me[k]=o.data
