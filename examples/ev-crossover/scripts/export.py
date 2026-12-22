"""Build the full car, orient -Y forward (glTF +Z forward), save .blend + .glb"""
import sys, bpy, numpy as np, bl, body, mathutils, math, os, time
OUT=sys.argv[1]; bl.reset(); bl.materials(); t=time.time()
def objs(n,m,mat): return bl.mesh(n,*m,mat)
body.build(objs); import wheels, details; wheels.build(objs); details.build(objs)
sc=bpy.context.scene; col=bpy.data.collections.new('COL_EV_Crossover'); sc.collection.children.link(col)
root=bpy.data.objects.new('EV_Crossover',None); col.objects.link(root); root.empty_display_size=.5
R=mathutils.Matrix.Rotation(-math.pi/2,4,'Z'); done=set(); n=0
for o in [o for o in bpy.data.objects if o.type=='MESH']:
    k=o.data.as_pointer()
    if k not in done: o.data.transform(R); done.add(k); o.data.name=o.name.replace('SM_','ME_')
    o.location=R@o.location; sc.collection.objects.unlink(o); col.objects.link(o); o.parent=root; n+=len(o.data.polygons)
sc.unit_settings.system='METRIC'
used={m.name for o in col.objects if o.type=='MESH' for m in o.data.materials}
for m in list(bpy.data.materials):
    if m.name not in used: bpy.data.materials.remove(m)
for m in bpy.data.materials: m.use_backface_culling=False
for im in bpy.data.images: im.pack()
print('FLIPPED',{k:v for k,v in bl.FLIP.items() if v[0]>.02*v[1]}); print('objects',len(col.objects)-1,'tris',n,'materials',len(used))
bb=np.array([(o.matrix_world@mathutils.Vector(c)) for o in col.objects if o.type=='MESH' for c in o.bound_box]); bpy.context.view_layer.update()
bb=np.array([(o.matrix_world@mathutils.Vector(c)) for o in col.objects if o.type=='MESH' for c in o.bound_box]); print('bbox',bb.min(0).round(3),bb.max(0).round(3))
bpy.ops.export_scene.gltf(filepath=OUT+'.glb',export_format='GLB',export_apply=False,export_yup=True,export_materials='EXPORT',export_cameras=False,export_lights=False,export_extras=False,export_animations=False,export_image_format='AUTO',export_tangents=True)
bpy.ops.wm.save_as_mainfile(filepath=OUT+'.blend',compress=True)
for e in('.glb','.blend'): print(e,os.path.getsize(OUT+e)//1024,'KB')
print(round(time.time()-t,1),'s')
