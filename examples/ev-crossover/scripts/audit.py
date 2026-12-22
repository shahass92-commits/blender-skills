"""back-face audit: from many viewpoints, which visible surfaces would be culled in a real-time viewer?"""
import bpy,sys,numpy as np,collections
from mathutils import Vector
bpy.ops.wm.open_mainfile(filepath=sys.argv[1]); sc=bpy.context.scene; dg=bpy.context.evaluated_depsgraph_get()
MB={}; 
for o in bpy.data.objects:
    if o.type=='MESH': MB[o.name]=[(m.use_backface_culling if m else True, m.name if m else '') for m in o.data.materials]
bad=collections.Counter(); ex={}; tot=0; n=int(sys.argv[2]) if len(sys.argv)>2 else 110
for az in range(0,360,30):
    for el in (4,28):
        a,e=np.radians(az),np.radians(el); o=Vector((6*np.cos(a)*np.cos(e),6*np.sin(a)*np.cos(e),.7+6*np.sin(e))); f=(Vector((0,0,.7))-o).normalized(); r=f.cross(Vector((0,0,1))).normalized(); u=r.cross(f)
        for i in np.linspace(-.42,.42,n):
            for j in np.linspace(-.16,.16,int(n*.4)):
                d=(f+r*i+u*j).normalized(); q=o
                for _ in range(8):
                    h,l,nn,k,ob,_m=sc.ray_cast(dg,q,d)
                    if not h or ob.name not in MB: break
                    p=ob.data.polygons[k]; cull,mat=MB[ob.name][p.material_index] if MB[ob.name] else (True,''); wn=(ob.matrix_world.to_3x3()@p.normal)
                    if 'Glass' in mat or 'Lens' in mat: q=l+d*1e-4; continue
                    tot+=1
                    if wn.dot(d)>0.02 and cull:
                        bad[(ob.name,mat)]+=1; ex.setdefault((ob.name,mat),[]).append([round(c,2) for c in l])
                    break
print('rays on opaque',tot,'back-facing first hits',sum(bad.values()))
for k,v in bad.most_common(14): print(v,k,ex[k][len(ex[k])//2])
