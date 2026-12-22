import numpy as np, pickle, time
import shape as S
from geom import *
from trace import *
from mesh0 import build
t0=time.time()
def log(*a): print(f'{time.time()-t0:6.1f}s',*a,flush=True)
def _ax(o,d): return S.raycast(np.array(o,float),np.tile(d,(len(o),1)))
def front(*yz): return _ax([[4.,-abs(y),z] for y,z in yz],[-1.,0,0])
def rear(*yz): return _ax([[-4.,-abs(y),z] for y,z in yz],[1.,0,0])
def bot(*xy): return _ax([[x,-abs(y),-1.] for x,y in xy],[0,0,1.])
J=lambda *a: np.concatenate(a)
def ln(a,b): return np.array([a[-1],b[0]])
def lip(y,nz):
    """point near tail lip at width y where the surface normal z equals nz"""
    c=np.array([-1.9,-abs(y),1.0]); a=np.linspace(-.25,.7,240); d=np.stack([-np.cos(a),0*a,np.sin(a)],1)
    P=S.raycast(c+d*3,-d); n=S.normals(P)[:,2]; k=np.nonzero(n>nz)[0]; k=k[0] if len(k) else np.argmax(n); return P[k]
# ---------------------------------------------------------------- curves
R={}
hdr=top((.300,0),(.285,-.30),(.228,-.585)); wss=top((.228,-.585),(.50,-.643),(.80,-.703),(1.055,-.755)); cow=top((1.055,-.755),(1.13,-.42),(1.160,0))
R['WS']=Region('WS',[hdr,wss,cow],p_top,.012,True)
R['WSG']=Region('WSG',[top((.262,0),(.250,-.30),(.200,-.525)),top((.200,-.525),(.50,-.600),(.80,-.660),(1.015,-.70)),top((1.015,-.70),(1.075,-.42),(1.10,0))],p_top,.03,True)
R['ROOFG']=Region('ROOFG',[top((.300,0),(.285,-.30),(.252,-.50)),top((.252,-.50),(-.3,-.525),(-1.02,-.505)),top((-1.02,-.505),(-1.075,-.25),(-1.09,0))],p_top,.022,True)
lowe=Sd((889,339.3),(850,338.6),(800,335.7),(707,332.5),(623,328),(523,322.3),(457,317.3),(423,310.7),(383.3,300.7),(356.7,291.7),(336.7,277.7),(318.3,264.5))
tope=Sd((318.3,264.5),(356.7,255.7),(423,249.3),(523,243.6),(623,241.8),(671,241.6),(706,243.2))
fr=np.vstack([top((1.10,-.765))])
R['DLO']=Region('DLO',[np.vstack([fr,lowe]),tope,np.vstack([tope[-1:],wss[:1]]),wss,np.vstack([wss[-1:],fr])],p_side,.010,False,.40)
g1=Sd((628,249.3),(707,249.8),(750,269),(800,295),(838,319)); g2=Sd((838,319),(846,333.4)); g3=Sd((846,333.4),(800,331.6),(707,328),(647,324.6)); g4=Sd((647,324.6),(638,290),(628,249.3))
R['GF']=Region('GF',[g1,g2,g3,g4],p_side,.012,False,.40)
h1=Sd((436,254.6),(523,249.8),(592,248.6)); h2=Sd((592,248.6),(598,290),(604,322)); h3=Sd((604,322),(523,317),(462,312),(424,304.6)); h4=Sd((424,304.6),(421,280),(436,254.6))
R['GR']=Region('GR',[h1,h2,h3,h4],p_side,.012,False,.40)
q1=Sd((345,262.8),(385,257.5),(426,254.8)); q2=Sd((426,254.8),(411,280),(413,301)); q3=Sd((413,301),(385,293),(362,285),(345,272)); 
R['GQ']=Region('GQ',[q1,q2,q3,np.vstack([q3[-1:],q1[:1]])],p_side,.010,False,.40)
bs=Sd((318.3,264.0),(290,269.5),(223,287.5),(166,306)); bt=np.vstack([top((-1.44,0),(-1.44,-.3)),bs[:1]]); bb=top((-2.262,-.60),(-2.305,-.30),(-2.315,0))
R['BL']=Region('BL',[bt,bs,np.vstack([bs[-1:],bb])],p_top,.014,True)
R['BLG']=Region('BLG',[top((-1.50,0),(-1.50,-.3),(-1.52,-.555)),top((-1.52,-.555),(-1.85,-.60),(-2.20,-.60)),top((-2.20,-.60),(-2.262,-.30),(-2.275,0))],p_top,.03,True)
Y=[0,.2,.4,.55,.66,.75]
lt=np.array([lip(y,.74) for y in Y]); 
lb=[]
for y,p in zip(Y,lt): lb.append(rear((y,p[2]-.060-.012*(y/.75)**2))[0])
lb=np.array(lb)
bl_t=Sd((173,341.7),(206.7,361.7),(237.5,386)); bl_b=Sd((237.5,386),(223,382.5),(200,376),(180.5,370.5))
hk_o=np.vstack([Sd((180.5,370.5),(168,384),(155,394)),Re((909,425)),]); hk_t=np.vstack([hk_o[-1:],Re((884,427.5),(860.6,429))]); hk_i=np.vstack([Re((860.6,429)),Re((879,418),(892,406)),Sd((160,371))])
in_e=np.vstack([Sd((160,371),(143,350)),lb[::-1]])
R['TAIL']=Region('TAIL',[np.vstack([lt,bl_t]),bl_b,hk_o,hk_t,hk_i,in_e],p_rear,.006,True)
TAILC=dict(lt=lt,lb=lb,bl_t=bl_t,bl_b=bl_b,hk_o=hk_o,hk_i=hk_i,in_e=in_e)
bk=np.vstack([rear((0,.497)),Re((774,505))]); bk1=Re((774,505),(805,490),(826,484)); bk2=np.vstack([Re((826,484),(870,483)),Sd((118,447),(130,460),(145,487),(161,515))]); bk3=np.vstack([bk2[-1:],Sd((151,521))]); bk4=np.vstack([Sd((151,521)),Re((876,552),(855,539))]); bk5=np.vstack([Re((855,539),(774,535)),rear((0,.414))])
R['RBLK']=Region('RBLK',[bk,bk1,bk2,bk3,bk4,bk5],p_rear,.010,True)
rf=np.vstack([Re((806,512)),Re((822,506),(860,503.5),(891,503))]); rf2=Re((891,503),(888,511),(850,513.5),(806,516))
R['REFL']=Region('REFL',[rf,rf2,np.vstack([rf2[-1:],rf[:1]])],p_rear,.004,False)
dz=rear((0,.335),(.40,.333),(.60,.318)); d2=rear((.60,.318),(.665,.262)); 
R['DIFF']=Region('DIFF',[dz,d2,np.vstack([d2[-1:],bot((-2.12,.68))]),bot((-2.12,.68),(-2.0,.35),(-2.0,0))],p_rear,.008,True)
tg1=np.vstack([top((-2.18,-.55)),lt[4:5]*[1,1.06,1],Re((864.7,336.7),(862,369.5),(859.5,411),(858.5,440))]); tg2=np.vstack([Re((858.5,440),(850,447.5),(774,447)),rear((0,.700))])
R['TGATE']=Region('TGATE',[np.vstack([top((-2.18,0),(-2.18,-.55))]),tg1,tg2],p_rear,.012,True)
# front
F=lambda *p: Fr(*zF(*p))
oc=(S.project((F((25,135))+Sd(*zf((1430,475))))/2,20)); 
b1=np.vstack([oc,F((205,140),(400,163),(600,197),(720,228))]); b2=np.vstack([F((720,228),(1000,245)),front((0,.764))]); b3=np.vstack([front((0,.674)),F((1000,345),(860,338))]); b4=np.vstack([F((860,338),(780,315),(700,305),(400,285),(200,263),(120,232)),oc])
R['BAND']=Region('BAND',[b1,b2,b3,b4],p_front,.008,True)
hl2=np.vstack([F((720,228),(790,275),(860,338))])
R['HL']=Region('HL',[b1,hl2,b4],p_front,.004,False)
DRL=dict(a=np.vstack([F((70,157),(180,168),(310,185))]),b=np.vstack([F((335,190),(480,207),(620,228),(680,243),(745,280),(828,324))]))
c1=F((200,395),(215,381),(240,378),(275,382),(310,400)); c2=F((310,400),(345,455),(378,515)); c3=F((378,515),(379,535),(368,555)); c4=F((368,555),(290,630),(195,706)); c5=F((195,706),(215,730),(300,740),(400,741),(505,735)); c6=F((505,735),(600,712),(700,665),(790,628),(830,626)); c7=F((830,626),(903,626)); c8=F((903,626),(800,672),(700,720),(620,770),(580,785)); c9=F((580,785),(400,778),(240,770),(160,740)); c10=F((160,740),(110,660),(113,590),(150,480),(200,395))
R['CURT']=Region('CURT',[c1,c2,c3,c4,c5,c6,c7,c8,c9,c10],p_front,.007,False)
o1=F((235,392),(300,410)); o2=F((300,410),(362,518),(360,542)); o3=F((360,542),(192,692)); o4=F((192,692),(178,640),(190,520),(235,392))
R['CURTO']=Region('CURTO',[o1,o2,o3,o4],p_front,.010,False)
gr1=np.vstack([F((912,632)),front((.2,.448),(0,.450))])
gr2=np.vstack([front((0,.284),(.30,.284)),F((722,836))]); gr3=F((722,836),(800,745),(880,660)); gr4=F((880,660),(912,632))
R['GRIL']=Region('GRIL',[gr1,gr2,gr3,gr4],p_front,.008,True)
tw=F((700,525),(770,532)); tw2=F((772,588),(698,582)); R['TOW']=Region('TOW',[tw,ln(tw,tw2),tw2,ln(tw2,tw)],p_front,.010,False)
# seams
hs=np.vstack([top((1.045,-.7635),(1.12,-.757),(1.24,-.748)),F((60,60),(150,90),(205,137))]); hi=F((205,140),(300,160),(400,175)); hf=np.vstack([F((400,163),(455,157),(520,155),(660,157),(800,160)),front((0,.838))])
R['HOOD']=Region('HOOD',[top((1.0,0),(1.0,-.70)),np.vstack([top((1.0,-.70)),hs[:1]]),hs,np.vstack([hs[-1:],hi]),np.vstack([hi[-1:],hf])],p_top,.006,True)
dB=Sd((620,329),(631.7,370),(634,423),(632.5,480),(631,528)); dBt=np.vstack([side((-.26,1.2)),dB[:1]]); dBb=np.vstack([dB[-1:],side((-.21,.10))])
dF=Sd((890,339),(903.6,360),(909.6,395.7),(907.9,460),(902,505),(898,531)); 
R['DOORF']=Region('DOORF',[np.vstack([side((.55,1.18)),side((.85,1.09)),dF[:1]]),dF,np.vstack([dF[-1:],side((.88,.17))]),np.vstack([side((.88,.17)),side((-.206,.17)),dB[-1:]]),dB[::-1],np.vstack([dB[:1],side((-.24,1.18)),side((.55,1.18))])],p_side,.010,False,.45)
dR=Sd((369,297),(359,322),(356.7,353),(361.7,380),(367,404))
R['DOORR']=Region('DOORR',[np.vstack([dB[:1],side((-.4,1.18)),side((-1.15,1.22)),dR[:1]]),dR,np.vstack([dR[-1:],side((-1.33,.60)),side((-1.10,.42)),side((-1.06,.17))]),np.vstack([side((-1.06,.17)),side((-.206,.17)),dB[-1:]]),dB[::-1]],p_side,.010,False,.45)
fb=np.vstack([F((40,140)),F((20,185),(-10,215),(-40,242))]); 
R['BUMPF']=Region('BUMPF',[fb,np.vstack([fb[-1:],side((1.72,.62)),side((1.80,.37)),side((1.80,.20))]),np.vstack([side((1.80,.20)),front((.6,.228)),front((0,.228))]),np.vstack([front((0,.83)),front((.45,.78)),front((.72,.78)),fb[:1]])],p_front,.006,True)
def quad(cam,p,r): 
    a=cam(*p); return [np.array([a[i],a[(i+1)%4]]) for i in range(4)]
R['HDLR']=Region('HDLR',quad(Sd,[(400,353.5),(453.5,357.5),(453,365.5),(400.5,361.5)],0),p_side,.008,False,.45)
R['HDLF']=Region('HDLF',quad(Sd,[(653,368),(704.5,371.5),(704.5,379.5),(653.5,376)],0),p_side,.008,False,.45)
xs=np.linspace(-1.035,.985,40); zs_=S.zstrip(xs); wd=.0085*np.clip((1.02-xs)/.5,.35,1)
R['STRIP']=Region('STRIP',[side(*zip(xs,zs_+wd)),side((.985,S.zstrip(.985)+.003),(.985,S.zstrip(.985)-.003)),side(*zip(xs[::-1],(zs_-wd)[::-1])),side((-1.035,S.zstrip(-1.035)-.0085),(-1.035,S.zstrip(-1.035)+.0085))],p_side,.002,False,.45)
log('curves',len(R))
np.set_printoptions(precision=3,suppress=True); print(lt,lb,bl_t,hk_o,sep='\n')
# ---------------------------------------------------------------- base mesh

def relax(V,F,it):
    E,_=edges(F); bd=np.zeros(len(V),bool)
    k=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); k.sort(1); u,c=np.unique(k,axis=0,return_counts=True); bd[u[c==1].ravel()]=True
    for _ in range(it):
        A=np.zeros_like(V); n=np.zeros(len(V)); np.add.at(A,E[:,0],V[E[:,1]]); np.add.at(A,E[:,1],V[E[:,0]]); np.add.at(n,E[:,0],1); np.add.at(n,E[:,1],1)
        L=A/n[:,None]-V; L[bd]=0; V=S.project(V+.5*L,1)
    return V
import hashlib,os
key='base_'+hashlib.md5(open('shape.py','rb').read()).hexdigest()[:10]+'.npz'
if os.path.exists(key): z=np.load(key); V,Fc=z['V'],z['F']
else:
    V,Fc=build(.0125); V=S.project(V.astype(float),4); V=V*[1,-1,1]; Fc=Fc[:,::-1]; V=relax(V,Fc,12); np.savez(key,V=V,F=Fc)
log('base',V.shape,Fc.shape)
allC=np.concatenate([r.C for r in R.values()]); allC=allC[allC[:,1]<.02]
fine=np.concatenate([R[k].C for k in ('STRIP','REFL','HDLR','HDLF','TOW','TAIL','CURT','CURTO')]); T1=cKDTree(allC); T2=cKDTree(fine)
def target(P):
    d1=T1.query(P,distance_upper_bound=.05)[0]; d2=T2.query(P,distance_upper_bound=.05)[0]
    return np.where(d2<.012,.0045,np.where(d1<.010,.0065,np.where(d1<.03,.011,.02)))
V,Fc=refine(V,Fc,target); log('refined',V.shape,Fc.shape)
def msplit(V,F,fld,g):
    """-> inside, strip, outside sub meshes with gap g (works only near the feature)"""
    reg=getattr(fld,'__self__',None); rest=None
    if reg is not None:
        lo,hi=reg.C.min(0)-.05,reg.C.max(0)+.05; c=V[F].mean(1); k=((c>lo)&(c<hi)).all(1); rest=F[~k]; F=F[k]
        ids=np.unique(F)
        def fld2(P,ids=ids):
            s=np.full(len(P),9.); j=np.r_[ids,np.arange(n0,len(P))]; s[j]=fld(P[j]); return s
        n0=len(V)
    else: fld2=fld
    for lv in ((-g/2,g/2) if g>0 else (0,)):
        s=fld2(V)-lv; V,F,_=cut(V,F,s,snapper(fld))
    c=V[F].mean(1); s=fld(c); r=[]
    m=[s<-g/2,np.abs(s)<=g/2,s>g/2] if g>0 else [s<0,np.zeros(len(F),bool),s>=0]
    for q,w in enumerate(m):
        f=F[w]
        if q==2 and rest is not None: f=np.concatenate([f,rest])
        r.append(clean(V,f) if len(f) else (np.zeros((0,3)),np.zeros((0,3),int)))
    return r
def cat(*m):
    o=0;Vs=[];Fs=[]
    for v,f in m: Vs.append(v);Fs.append(f+o);o+=len(v)
    return np.concatenate(Vs),np.concatenate(Fs)
P={}; seals=[]
_,_,half=(lambda r:(r[0],r[1],r[2]))(msplit(V,Fc,lambda P:-P[:,1],0)); V,Fc=half if len(half[0]) else (V,Fc)
a=msplit(*( lambda v,f:(v,f))(V,Fc),lambda P:P[:,1],0)
V,Fc=a[0]; 
snapy=np.abs(V[:,1])<1e-4; V[snapy,1]=0; log('half',V[:,1].max())
def arch(P):
    r=[]
    for xc in (S.XF,S.XR): r.append(np.maximum(np.hypot(P[:,0]-xc,np.maximum(P[:,2]-S.HUBZ,0))-S.RARCH,(.56+P[:,1])*1.0))
    return np.minimum(*r)
_,_,(V,Fc)=msplit(V,Fc,arch,0); log('arches')
def zl(x): return .216+.030*S.sstep((x-1.6)/.45)+.05*S.sstep((-1.75-x)/.45)
low,sl,(V,Fc)=msplit(V,Fc,lambda P:P[:,2]-zl(P[:,0]),.003)
P['LOW']=low; seals.append(sl)
M=(V,Fc)
def take(M,name,g,store=None):
    i,s,o=msplit(*M,R[name].signed,g); P[store or name]=i; seals.append(s); return o
for n,g in (('WS',.006),('ROOFG',.007),('DLO',.006),('BL',.006),('TAIL',.006),('RBLK',.005),('DIFF',.005),('BAND',.006),('CURT',.005),('GRIL',.005)):
    M=take(M,n,g); log(n,len(P[n][1]))
for n,g in (('HOOD',.0076),('TGATE',.0076),('DOORF',.0074),('DOORR',.0074),('BUMPF',.0056)):
    M=take(M,n,g); log(n,len(P[n][1]))
P['QUART']=M
# rear quarter / front fender are disconnected: split on x
c=M[0][M[1]].mean(1)[:,0]; cz=M[0][M[1]].mean(1)[:,2]; w=(c>0)&(cz<1.2); P['FENDER']=clean(M[0],M[1][w]); P['QUART']=clean(M[0],M[1][~w])
P['DOORF']=take(P['DOORF'],'HDLF',.0046); P['DOORR']=take(P['DOORR'],'HDLR',.0046); P['BUMPF']=take(P['BUMPF'],'TOW',.0040)
P['WSF']=take(P['WS'],'WSG',0); P['BLF']=take(P['BL'],'BLG',0)
d=P['DLO']; d=take(d,'GF',.003); d=take(d,'GR',.003); d=take(d,'GQ',.003); P['PILLAR']=d
P['CENTER']=take(P['BAND'],'HL',.003); P['CURTT']=take(P['CURT'],'CURTO',0); P['RBLK']=take(P['RBLK'],'REFL',.002)
for k in ('WS','BL','DLO','BAND','CURT'): P.pop(k)
P['SEALS']=cat(*[s for s in seals if len(s[1])])
for k,(v,f) in P.items(): print(k,len(v),len(f), v.min(0).round(2) if len(v) else '',v.max(0).round(2) if len(v) else '')
pickle.dump(dict(P=P,TAILC=TAILC,DRL=DRL,C={k:r.C for k,r in R.items()}),open('panels.pkl','wb')); log('done')
