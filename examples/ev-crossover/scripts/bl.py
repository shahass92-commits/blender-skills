"""Blender helpers: materials, mesh objects, studio."""
import bpy, numpy as np, math, mathutils
def reset(): bpy.ops.wm.read_factory_settings(use_empty=True)
MATS={}; FLIP={}
def M(name,c=(.5,.5,.5),r=.5,m=0.,coat=0.,coatr=.03,em=None,es=0.,tr=0.,ior=1.5,alpha=1.,spec=None,ds=False):
    k='MAT_'+name; mt=bpy.data.materials.new(k); mt.use_nodes=True; b=mt.node_tree.nodes['Principled BSDF']; i=b.inputs
    i['Base Color'].default_value=(*c,1); i['Roughness'].default_value=r; i['Metallic'].default_value=m; i['Coat Weight'].default_value=coat; i['Coat Roughness'].default_value=coatr
    i['IOR'].default_value=ior
    if em: i['Emission Color'].default_value=(*em,1); i['Emission Strength'].default_value=es
    if tr:
        i['Transmission Weight'].default_value=tr
        try: i['Thin Wall'].default_value=True
        except Exception: pass
    if alpha<1: i['Alpha'].default_value=alpha; mt.surface_render_method='BLENDED'
    mt.use_backface_culling=not ds; mt.diffuse_color=(*c,1); MATS[name]=mt; return mt
def materials():
    M('Paint_PearlWhite',(.800,.800,.785),.32,.0,1.,.025)
    M('Trim_GlossBlack',(.0045,.0045,.0052),.05)
    M('Trim_SatinBlack',(.014,.014,.015),.48)
    M('Rubber_Seal',(.006,.006,.006),.85)
    M('Chrome_Satin',(.62,.63,.65),.20,1.)
    M('Chrome_Bright',(.86,.87,.88),.06,1.)
    M('Glass_Windshield',(.72,.80,.785),.0,ds=True,tr=1.,ior=1.52)
    M('Glass_Privacy',(.085,.098,.105),.0,ds=True,tr=1.,ior=1.52)
    M('Glass_Side',(.36,.43,.43),.0,ds=True,tr=1.,ior=1.52)
    M('Glass_Roof',(.010,.011,.013),.04,.0,1.,.01)
    M('Glass_LampClear',(.86,.90,.95),.0,tr=1.,ior=1.45)
    M('Lamp_RedLens',(.050,.0008,.0035),.05,em=(.30,.0,.010),es=.05)
    M('Lamp_RedLED',(.55,.003,.004),.15,em=(1.,.0,.004),es=1.15)
    M('Lamp_WhiteDRL',(1,1,1),.3,em=(.86,.94,1.),es=6.)
    M('Lamp_Reflector',(.22,.002,.005),.10,em=(.5,.0,.01),es=.12)
    M('Lamp_Housing',(.010,.011,.013),.42)
    M('Underbody',(.012,.012,.013),.8)
def mesh(name,V,F,N=None,mat=None,uv=None,coll=None):
    me=bpy.data.meshes.new(name); me.vertices.add(len(V)); me.vertices.foreach_set('co',np.asarray(V,np.float32).ravel())
    F=np.asarray(F,np.int32)
    if N is not None:
        V_=np.asarray(V,float); N_=np.asarray(N,float); g=np.cross(V_[F[:,1]]-V_[F[:,0]],V_[F[:,2]]-V_[F[:,0]]); w=(g*N_[F].sum(1)).sum(1)<0; FLIP[name]=(int(w.sum()),len(F)); F=np.where(w[:,None],F[:,::-1],F).astype(np.int32)
    me.loops.add(F.size); me.loops.foreach_set('vertex_index',F.ravel()); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start',np.arange(0,F.size,3,dtype=np.int32)); me.update(calc_edges=True)
    if uv is not None:
        l=me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv',np.asarray(uv,np.float32)[F.ravel()].ravel())
    me.polygons.foreach_set('use_smooth',np.ones(len(F),bool))
    if N is not None: me.normals_split_custom_set_from_vertices(np.asarray(N,float).tolist())
    o=bpy.data.objects.new(name,me); (coll or bpy.context.scene.collection).objects.link(o)
    if mat: me.materials.append(MATS[mat] if isinstance(mat,str) else mat)
    return o
def decimate(V,F,ratio):
    o=mesh('_tmp',V,F); m=o.modifiers.new('d','DECIMATE'); m.ratio=ratio; m.use_collapse_triangulate=True
    e=o.evaluated_get(bpy.context.evaluated_depsgraph_get()); me=e.to_mesh(); me.calc_loop_triangles()
    v=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('co',v); f=np.empty(len(me.loop_triangles)*3,np.int32); me.loop_triangles.foreach_get('vertices',f)
    v=v.reshape(-1,3).astype(float); f=f.reshape(-1,3).astype(int); e.to_mesh_clear(); d=o.data; bpy.data.objects.remove(o); bpy.data.meshes.remove(d); return v,f
def cam_from(c,name='CAM_Ref'):
    cd=bpy.data.cameras.new(name); o=bpy.data.objects.new(name,cd); bpy.context.scene.collection.objects.link(o); cd.sensor_width=36; cd.lens=c.f/1280*36
    o.matrix_world=mathutils.Matrix([[c.r[i],c.u[i],-c.fw[i],c.p[i]] for i in range(3)]+[[0,0,0,1]]); return o
def cam_at(p,t,lens=50,name='CAM_Hero'):
    cd=bpy.data.cameras.new(name); o=bpy.data.objects.new(name,cd); bpy.context.scene.collection.objects.link(o); cd.lens=lens; o.location=p
    o.rotation_euler=(mathutils.Vector(t)-mathutils.Vector(p)).to_track_quat('-Z','Y').to_euler(); return o
def studio(dark=False):
    """soft daylight studio: gradient dome with horizon + big overhead softbox + rim strips"""
    w=bpy.data.worlds.new('WORLD_Studio'); bpy.context.scene.world=w; w.use_nodes=True; nt=w.node_tree; bg=nt.nodes['Background']
    tc=nt.nodes.new('ShaderNodeTexCoord'); sp=nt.nodes.new('ShaderNodeSeparateXYZ'); mr=nt.nodes.new('ShaderNodeMapRange'); mr.inputs[1].default_value=-1; r=nt.nodes.new('ShaderNodeValToRGB'); L=nt.links.new
    L(tc.outputs['Generated'],sp.inputs[0]); L(sp.outputs[2],mr.inputs[0]); L(mr.outputs[0],r.inputs[0]); L(r.outputs[0],bg.inputs[0]); bg.inputs[1].default_value=1.05 if not dark else .10
    e=r.color_ramp.elements; e[0].position=0; e[0].color=(.13,.13,.135,1); e[1].position=1; e[1].color=(.30,.42,.62,1)
    for p,c in ((.485,(.17,.175,.18,1)),(.505,(.23,.27,.30,1)),(.56,(.40,.46,.52,1)),(.62,(.80,.88,.97,1)),(.78,(.55,.68,.88,1))): q=e.new(p); q.color=c
    def area(n,loc,tgt,sx,sy,pw,col=(1,1,1)):
        l=bpy.data.lights.new(n,'AREA'); l.shape='RECTANGLE'; l.size=sx; l.size_y=sy; l.energy=pw; l.color=col; o=bpy.data.objects.new(n,l); bpy.context.scene.collection.objects.link(o); o.location=loc
        o.rotation_euler=(mathutils.Vector(tgt)-mathutils.Vector(loc)).to_track_quat('-Z','Y').to_euler(); return o
    k=1 if not dark else .35
    def panel(n,loc,tgt,sx,sy,st,col):
        """emissive softbox with feathered edges, so reflections fade like a real studio light"""
        me=bpy.data.meshes.new(n); me.from_pydata([(-sx/2,-sy/2,0),(sx/2,-sy/2,0),(sx/2,sy/2,0),(-sx/2,sy/2,0)],[],[(0,1,2,3)]); u=me.uv_layers.new(); 
        for q,c in enumerate(((0,0),(1,0),(1,1),(0,1))): u.data[q].uv=c
        o=bpy.data.objects.new(n,me); bpy.context.scene.collection.objects.link(o); o.location=loc; o.rotation_euler=(mathutils.Vector(tgt)-mathutils.Vector(loc)).to_track_quat('-Z','Y').to_euler(); o.visible_camera=False; o.visible_shadow=False
        m=bpy.data.materials.new('ENV_'+n); m.use_nodes=True; t=m.node_tree; t.nodes.clear(); N=t.nodes.new; out=N('ShaderNodeOutputMaterial'); mx=N('ShaderNodeMixShader'); tr=N('ShaderNodeBsdfTransparent'); em=N('ShaderNodeEmission'); em.inputs[0].default_value=(*col,1); em.inputs[1].default_value=st
        uv=N('ShaderNodeTexCoord'); se=N('ShaderNodeSeparateXYZ'); t.links.new(uv.outputs['UV'],se.inputs[0]); fs=[]
        for a,w in((0,.18),(1,.30)):
            p=N('ShaderNodeMath'); p.operation='PINGPONG'; p.inputs[1].default_value=.5; t.links.new(se.outputs[a],p.inputs[0]); r=N('ShaderNodeMapRange'); r.interpolation_type='SMOOTHSTEP'; r.inputs[2].default_value=w; t.links.new(p.outputs[0],r.inputs[0]); fs.append(r)
        mu=N('ShaderNodeMath'); mu.operation='MULTIPLY'; t.links.new(fs[0].outputs[0],mu.inputs[0]); t.links.new(fs[1].outputs[0],mu.inputs[1]); t.links.new(mu.outputs[0],mx.inputs[0]); t.links.new(tr.outputs[0],mx.inputs[1]); t.links.new(em.outputs[0],mx.inputs[2]); t.links.new(mx.outputs[0],out.inputs[0]); me.materials.append(m)
    panel('LGT_Key_Overhead',(.2,-.6,5.6),(0,0,.6),9.0,2.5,8.5*k,(1,.99,.975)); panel('LGT_Fill_Right',(-.4,-8.5,2.1),(0,0,.7),9,1.5,3.2*k,(.95,.98,1)); panel('LGT_Fill_Left',(.4,8.5,2.3),(0,0,.7),9,1.5,3.0*k,(.93,.97,1)); panel('LGT_Rim_Rear',(-8.5,.5,2.7),(0,0,.8),5,1.1,3.2*k,(1,1,1)); panel('LGT_Rim_Front',(8.5,-.5,2.5),(0,0,.8),5,1.0,2.6*k,(1,1,1))
    me=bpy.data.meshes.new('FLOOR'); me.from_pydata([(-40,-40,0),(40,-40,0),(40,40,0),(-40,40,0)],[],[(0,1,2,3)]); o=bpy.data.objects.new('ENV_Floor',me); bpy.context.scene.collection.objects.link(o)
    m=bpy.data.materials.new('ENV_Asphalt'); m.use_nodes=True; b=m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value=(.26,.27,.28,1); b.inputs['Roughness'].default_value=.42; me.materials.append(m)
def render(cam,path,w=960,h=540,spp=24,transparent=False,view='Khronos PBR Neutral',look='None',exposure=.0):
    sc=bpy.context.scene; sc.camera=cam; sc.render.engine='CYCLES'; c=sc.cycles; c.samples=spp; c.use_denoising=True; c.device='CPU'; c.max_bounces=8; c.transmission_bounces=8; c.transparent_max_bounces=8; c.caustics_refractive=False; c.caustics_reflective=False; c.use_adaptive_sampling=True
    sc.render.resolution_x=w; sc.render.resolution_y=h; sc.render.resolution_percentage=100; sc.render.filepath=path; sc.view_settings.view_transform=view
    try: sc.view_settings.look=look if view=='AgX' else 'None'
    except Exception: pass
    sc.view_settings.exposure=exposure; sc.render.film_transparent=transparent; sc.render.image_settings.file_format='PNG'; bpy.ops.render.render(write_still=True)
