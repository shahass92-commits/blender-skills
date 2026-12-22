"""studio preview renders: python preview.py [width] <view> [view ...]"""
import os, sys, numpy as np, bpy, bl, body, time
from cams import CAMS
t=time.time(); bl.reset(); bl.materials(); tot=0
def objs(n,m,mat):
    global tot; tot+=len(m[1]); return bl.mesh(n,*m,mat)
body.build(objs); print('tris',tot,time.time()-t)
import importlib, shape as S
for x in ('wheels','details'):
    try: importlib.import_module(x).build(objs)
    except ModuleNotFoundError as e: print(e)
dg=bpy.context.evaluated_depsgraph_get(); T=sorted([(sum(len(p.vertices)-2 for p in o.data.polygons),o.name) for o in bpy.data.objects if o.type=='MESH'],reverse=True); print('TOTAL',sum(t for t,_ in T),T[:14]); bl.studio()
VW={'hero':lambda:bl.cam_at((5.6,-4.3,1.25),(.10,0,.60),62),'heror':lambda:bl.cam_at((-5.9,-4.2,1.45),(-.10,0,.64),62),'dgp':lambda:bl.cam_at((1.2,-3.0,.7),(-.2,-.88,.36),130),'tgp':lambda:bl.cam_at((-4.4,-2.0,1.2),(-2.28,-.72,.90),130),'cwl':lambda:bl.cam_at((2.2,-2.0,1.6),(1.08,-.55,1.0),80),'mir':lambda:bl.cam_at((2.35,-2.7,1.25),(.66,-1.0,1.10),110),'mib':lambda:bl.cam_at((-1.0,-1.9,1.25),(.62,-.98,1.10),100),'bck':lambda:bl.cam_at((-4.6,-1.6,2.1),(-1.7,0,1.2),60),'ctr':lambda:bl.cam_at((3.6,-.5,.85),(2.15,0,.68),110),'tyr':lambda:bl.cam_at((1.9,-3.0,.75),(1.62,-.9,.55),120),'gls':lambda:bl.cam_at((-1.9,-3.6,1.75),(-.3,-.3,1.15),55),'f34':lambda:bl.cam_from(CAMS['f34']),'side':lambda:bl.cam_from(CAMS['side']),'rear':lambda:bl.cam_from(CAMS['rear']),'r34':lambda:bl.cam_from(CAMS['r34']),
 'nose':lambda:bl.cam_at((4.4,-1.5,1.0),(2.0,-.25,.55),60),'tail':lambda:bl.cam_at((-5.0,-2.2,1.4),(-2.1,-.35,.75),60),'top':lambda:bl.cam_at((3.5,-4.5,4.2),(0,0,.7),45),'fr':lambda:bl.cam_at((6.4,0,1.2),(0,0,.7),58),
 'wheel':lambda:bl.cam_at((2.3,-3.2,.75),(1.45,-.85,.40),70),'hl':lambda:bl.cam_at((3.4,-1.9,.95),(1.95,-.6,.74),75),'cab':lambda:bl.cam_at((1.2,-3.0,1.45),(.1,0,1.05),45),'flat':lambda:bl.cam_at((.0,-7,1.0),(0,0,.72),50)}
PX=''
a=sys.argv[1:]; w=int(a[0]) if a and a[0].isdigit() else 960; vs=[x for x in a if not x.isdigit()]
for v in vs: bl.render(VW[v](),os.path.join(os.getcwd(),f'preview_{v}.png'),w,w*9//16,20)
print(time.time()-t)
