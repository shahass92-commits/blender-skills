import pymeshlab as ml, numpy as np, time
import shape as S
from geom import bloops, clean
def dec(V,F,n,curv=False):
    if n>=len(F): return V,F
    if curv:
     # keep density where the body curves tightly, so reflections stay smooth
     N=S.normals(V); e=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); c=np.linalg.norm(N[e[:,0]]-N[e[:,1]],axis=1)/np.maximum(np.linalg.norm(V[e[:,0]]-V[e[:,1]],axis=1),2e-3)
     q=np.zeros(len(V)); np.maximum.at(q,e[:,0],c); np.maximum.at(q,e[:,1],c); q=np.clip(q/3.,1,14)
    ms=ml.MeshSet(verbose=False); ms.add_mesh(ml.Mesh(V,F.astype(np.int32),v_scalar_array=q) if curv else ml.Mesh(V,F.astype(np.int32)))
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(n),qualitythr=.3,preserveboundary=True,boundaryweight=1,preservenormal=True,preservetopology=False,optimalplacement=True,planarquadric=True,planarweight=1e-3,qualityweight=curv)
    m=ms.current_mesh(); return clean(m.vertex_matrix(),m.face_matrix().astype(int))
def bsimp(V,F,tol,lmax):
    F=[list(map(int,f)) for f in F]; vf=[set() for _ in range(len(V))]
    for i,f in enumerate(F):
        for v in f: vf[v].add(i)
    alive=[True]*len(F); P=V.tolist()
    def nrm(a,b,c):
        ax,ay,az=P[a];ux,uy,uz=P[b][0]-ax,P[b][1]-ay,P[b][2]-az;vx,vy,vz=P[c][0]-ax,P[c][1]-ay,P[c][2]-az
        return (uy*vz-uz*vy,uz*vx-ux*vz,ux*vy-uy*vx)
    def collapse(v,a):
        ch=[]
        for i in vf[v]:
            f=F[i]
            if a in f: continue
            g=[a if q==v else q for q in f]; n0=nrm(*f); n1=nrm(*g); d=n0[0]*n1[0]+n0[1]*n1[1]+n0[2]*n1[2]; l0=(n0[0]**2+n0[1]**2+n0[2]**2)**.5; l1=(n1[0]**2+n1[1]**2+n1[2]**2)**.5
            if l1<1e-10 or d<.5*l0*l1: return False
            ch.append((i,g))
        for i in list(vf[v]):
            if a in F[i]:
                alive[i]=False
                for q in F[i]: vf[q].discard(i)
        for i,g in ch: F[i]=g; vf[a].add(i)
        vf[v].clear(); return True
    for L,cl in bloops(np.array(F)):
        Q=V[L]; n=len(L); k0=0
        t=np.linalg.norm(np.diff(Q,axis=0),axis=1); k=0
        # greedy farthest segments; anchor points stay on the original curve
        while k<n-2:
            e=k+2; last=k+1
            while e<n:
                AB=Q[e]-Q[k]; l=np.linalg.norm(AB)
                if l>lmax or l<1e-9: break
                M=Q[k+1:e]-Q[k]; s=np.clip(M@AB/(l*l),0,1); d=np.linalg.norm(M-s[:,None]*AB,axis=1).max()
                if d>tol: break
                last=e; e+=1
            a=int(L[k])
            for q in range(k+1,last):
                if not collapse(int(L[q]),a): a=int(L[q])
            k=last
    F=np.array([f for f,o in zip(F,alive) if o]); return clean(V,F)
def reduce(V,F,ratio,tol=1.2e-4,lmax=.045,imin=0,curv=False):
    """ratio relative to boundary-free interior detail"""
    n=max(int(len(F)*ratio),1); v,f=dec(V,F,max(n,int(len(F)*.30)),curv); v,f=bsimp(v,f,tol,lmax); v,f=dec(v,f,n,curv); v,f=bsimp(v,f,tol,lmax); return dec(v,f,n,curv)
if __name__=='__main__':
    import pickle; from scipy.spatial import cKDTree
    P=pickle.load(open('panels.pkl','rb'))['P']
    for k in ('DOORF','PILLAR','QUART','CURTT'):
        V,F=P[k]; t=time.time(); v,f=reduce(V,F,.10); b0=V[np.concatenate([l for l,_ in bloops(F)])]; seg=[]; nb=0
        for l,c in bloops(f): p=v[l]; q=np.roll(p,-1,0); nb+=len(l); seg.append((p[:,None]+(q-p)[:,None]*np.linspace(0,1,40)[None,:,None]).reshape(-1,3))
        d=cKDTree(np.concatenate(seg)).query(b0)[0]; print(k,len(F),'->',len(f),'bverts',nb,'err max %.2f 95%% %.2f mm'%(d.max()*1e3,np.quantile(d,.95)*1e3),round(time.time()-t,2),'s',flush=True)
