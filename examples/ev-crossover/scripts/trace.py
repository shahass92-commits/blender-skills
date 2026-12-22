"""Feature outlines traced from the reference frames, cast on to the body surface (right half, y<0)."""
import numpy as np, shape as S
from cams import CAMS
from geom import *
def _c(cam):
    def g(*uv):
        o,d=CAMS[cam].rays(np.array(uv,float)); P=S.raycast(o,d); return P
    return g
Sd,Re,Fr=_c('side'),_c('rear'),_c('f34')
zr=lambda *p:[(90+x/3,210+y/3) for x,y in p]            # crop -> frame px
zf=lambda *p:[(600+x/2.8,210+y/2.8) for x,y in p]
zF=lambda *p:[(440+x/2.33333,220+y/2.33333) for x,y in p]
zR=lambda *p:[(360+x/2.8966,190+y/2.8966) for x,y in p]
def top(*xy): # (x,|y|) -> surface from above
    o=np.array([[x,-abs(y),3.] for x,y in xy]); return S.raycast(o,np.tile([0,0,-1.],(len(o),1)))
def side(*xz):
    xz=np.array(list(xz)); return S.raycast(np.c_[xz[:,0],np.full(len(xz),-3.),xz[:,1]],np.tile([0,1.,0],(len(xz),1)))
if __name__=='__main__':
    np.set_printoptions(precision=3,suppress=True)
    print('lamp side tip',Sd(*zr((440,525),(268,480),(75,570),(115,320),(68,318))))
    print('lamp rear',Re(*zR((850,338),(1400,368),(1500,392),(1560,440),(1600,505),(1612,550),(1608,655),(1450,692),(1565,555))))
    print('bumper S',Sd(*zr((120,740),(210,915),(185,930))),'R',Re(*zR((1570,862),(1590,960),(1580,1060),(1555,1115),(1440,1010),(850,985),(850,915))))
    print('headl F',Fr(*zF((25,135),(205,140),(400,163),(720,228),(1100,250),(860,338),(1100,350),(200,263),(700,305))),'S',Sd(*zf((1430,475),(1590,520),(1600,565),(1490,520))))
    print('curt F',Fr(*zF((240,378),(378,520),(195,705),(110,660),(160,740),(580,785),(905,628),(740,810),(120,848),(715,838))),'S',Sd(*zf((1610,640),(1565,780),(1590,850))))
    print('hood',Fr(*zF((520,155),(800,160),(1060,172),(150,90),(60,60))))
