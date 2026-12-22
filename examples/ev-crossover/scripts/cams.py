"""Calibrated pinhole cameras for the reference frames. x fwd, y left, z up, metres. 1280x720 px."""
import numpy as np
from scipy.optimize import least_squares
W,H=1280,720
class Cam:
    def __init__(s,p,yaw,pitch,roll,f): s.p=np.array(p,float); s.yaw,s.pitch,s.roll,s.f=yaw,pitch,roll,f; s._r()
    def _r(s):
        cy,sy,cp,sp=np.cos(s.yaw),np.sin(s.yaw),np.cos(s.pitch),np.sin(s.pitch)
        fw=np.array([cy*cp,sy*cp,sp]); r=np.array([sy,-cy,0.]); u=np.cross(r,fw)
        cr,sr=np.cos(s.roll),np.sin(s.roll)
        s.fw=fw; s.r=r*cr+u*sr; s.u=-r*sr+u*cr
    def proj(s,X):
        d=np.asarray(X,float)-s.p; z=d@s.fw
        return np.stack([W/2+s.f*(d@s.r)/z, H/2-s.f*(d@s.u)/z],-1)
    def rays(s,uv):
        uv=np.asarray(uv,float); a=(uv[...,0]-W/2)/s.f; b=-(uv[...,1]-H/2)/s.f
        d=s.fw+a[...,None]*s.r+b[...,None]*s.u
        return s.p,d/np.linalg.norm(d,axis=-1,keepdims=True)
    def par(s): return [*s.p,s.yaw,s.pitch,s.roll,s.f]
def fit(X,uv,p0,prior_w=None,wts=None):
    X=np.array(X,float); uv=np.array(uv,float); p0=np.array(p0,float)
    sc=np.array([1,1,1,.1,.1,.05,1000.]); w=np.ones(len(X)) if wts is None else np.array(wts)
    pw=np.array(prior_w if prior_w is not None else [.3,.3,.3,.3,.3,3,.3])
    def r(q):
        c=Cam(q[:3]*sc[:3],q[3]*sc[3],q[4]*sc[4],q[5]*sc[5],q[6]*sc[6])
        return np.concatenate([((c.proj(X)-uv)*w[:,None]).ravel(),(q-p0/sc)*pw])
    s=least_squares(r,p0/sc,loss='soft_l1',f_scale=6); q=s.x*sc
    c=Cam(q[:3],q[3],q[4],q[5],q[6]); return c,(c.proj(X)-uv)
SIDE=Cam([-0.17,-14.6,1.0],np.pi/2,(343-360)/3358*1.0,0,3358.)
R=.367
def _go():
    out={'side':SIDE}
    # rear frame 6.5 ; (x,y,z)->px ; right side of car (y<0) is image right
    X=[[-1.45,.93,0.03],[-1.45,-.93,0.03],[-1.45,.945,.60],[-1.45,-.945,.60],[-2.46,0,1.11],[-1.81,.60,1.38],[-1.81,-.60,1.38],[-2.3,.90,.95],[-2.3,-.90,.95],[-.8,0,1.50]]
    U=[[384,598],[908,602],[379,455],[923,462],[655,306],[482,240],[820,246],[388,375],[916,380],[655,214]]
    out['rear']=fit(X,U,[-10,0,1.05,0.0,0,0,2300],prior_w=[1,1,20,.3,.3,3,3]); 
    # front 3/4 frame 28.5
    X=[[1.45,-.925,.367],[-1.45,-.925,.367],[1.45,-.925,.367+.29],[1.45,-.925,.367-.29],[1.45,-.9,0],[-1.45,-.9,0],[2.04,0,.84],[1.77,-.86,.85],[2.24,0,.24],[2.13,.70,.68],[.93,-.98,1.07],[.30,-.60,1.42],[2.20,0,.42]]
    U=[[381,505],[139,487],[381,372],[381,630],[400,655],[155,568],[940,308],[453,280],[960,580],[1105,340],[262,236],[340,158],[965,450]]
    out['f34']=fit(X,U,[4.7,-2.9,.7,np.pi-.75,0,0,1700],prior_w=[.3,.3,.3,.3,.3,10,.3],wts=[3,3,3,3,2,2,1,1,.5,1,.6,1,.3])
    # rear 3/4 frame 30
    X=[[-1.45,-.925,.367],[1.45,-.925,.367],[-1.45,-.925,.657],[-1.45,-.925,.077],[-1.45,-.9,0],[1.45,-.9,0],[-2.46,0,1.11],[-1.85,-.91,.83],[-1.81,-.6,1.40],[-1.81,.6,1.40],[-2.40,.75,.40],[.93,-.98,1.07],[-2.46,0,.62]]
    U=[[742,528],[1025,437],[738,424],[740,628],[728,655],[1010,518],[330,258],[686,368],[640,172],[300,182],[122,465],[978,272],[300,405]]
    out['r34']=fit(X,U,[-6.0,-3.5,1.1,.55,0,0,1700],prior_w=[.3,.3,.3,.3,.3,10,.3],wts=[3,3,3,3,2,2,1,1,1,1,1,.3,.6])
    return out
ALL=_go()
CAMS={k:(v[0] if isinstance(v,tuple) else v) for k,v in ALL.items()}
CAMS['f34']=Cam([4.115,-1.861,.513],2.616,.066,.022,1324.)
if __name__=='__main__':
    np.set_printoptions(precision=2,suppress=True)
    for k,v in ALL.items():
        if isinstance(v,tuple): print(k,np.array(v[0].par())); print(v[1].T)
