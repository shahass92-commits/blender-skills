import numpy as np, time
from skimage.measure import marching_cubes
import shape as S
def build(h=.010):
    xs=np.arange(-2.62,2.36,h); ys=np.arange(-3*h,1.02,h); zs=np.arange(.10,1.60,h)
    X,Y,Z=np.meshgrid(xs,ys,zs,indexing='ij'); v=np.empty(X.shape,np.float32)
    for i in range(0,len(xs),40):
        sl=slice(i,i+40)
        a,b,c=X[sl],Y[sl],Z[sl]; v[sl]=S.f(a.ravel(),b.ravel(),c.ravel()).reshape(a.shape)
    V,F,_,_=marching_cubes(v,0,spacing=(h,)*3); V=V+[xs[0],ys[0],zs[0]]
    return V,F
if __name__=='__main__':
    t=time.time(); V,F=build(.012); V=S.project(V.astype(float),3); print(len(V),len(F),time.time()-t); print(V.min(0),V.max(0))
    np.savez('body0.npz',V=V,F=F,N=S.normals(V))
