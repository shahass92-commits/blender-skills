"""White electric fastback from the second reference video -> GLB.

Outlines are traced from the right-hand side view (1280x720 pixels, nose to the
right); U()/Z() convert those pixels to metres. No maker's badges are modelled.
"""
import math
import os
import sys

import bpy  # noqa: F401  (provides mathutils)
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vehiclelib as vl  # noqa: E402
from shapely.geometry import box  # noqa: E402

PPM, X0, GROUND = 240.0, 1192.0, 587.0


def U(x):
    return (X0 - x) / PPM


def Z(y):
    return (GROUND - y) / PPM


def P(*pts):
    return vl.poly([(U(x), Z(y)) for x, y in pts])


def L(*pts, w=4.0, **kw):
    return vl.stroke([(U(x), Z(y)) for x, y in pts], w / PPM, **kw)


vl.reset_scene()

paint = vl.material("MAT_Paint_PearlWhite", "#eceef1", metallic=0.18, roughness=0.28, coat=1.0)
black = vl.material("MAT_Trim_GlossBlack", "#0b0d10", metallic=0.2, roughness=0.14, coat=0.8)
matte = vl.material("MAT_Trim_MatteBlack", "#141518", roughness=0.7)
grey = vl.material("MAT_Trim_Graphite", "#3b3e43", metallic=0.55, roughness=0.4)
glass = vl.material("MAT_Glass_Tinted", "#0a1118", metallic=0.35, roughness=0.015, coat=1.0)
chrome = vl.material("MAT_Metal_Chrome", "#cdd2d8", metallic=1.0, roughness=0.18)
under = vl.material("MAT_Underbody", "#111214", roughness=0.85)
plate = vl.material("MAT_Plate_White", "#d9dbde", roughness=0.45)
led_white = vl.material("MAT_Light_White", "#ffffff", emission="#eef6ff", strength=2.0)
led_red = vl.material("MAT_Light_Red", "#a3060a", emission="#ff140f", strength=1.5)
tyre_m = vl.material("MAT_Tyre_Rubber", "#151618", roughness=0.86)
rim_silver = vl.material("MAT_Wheel_DiamondCut", "#c9ced4", metallic=1.0, roughness=0.24)
rim_black = vl.material("MAT_Wheel_GlossBlack", "#141519", metallic=0.7, roughness=0.3)
steel = vl.material("MAT_Metal_Steel", "#85888d", metallic=1.0, roughness=0.42)
yellow = vl.material("MAT_Caliper_Yellow", "#f0c012", metallic=0.3, roughness=0.3, coat=0.8)

# ----------------------------------------------------------------------- body shell
top_px = [(1192, 455), (1188, 430), (1180, 412), (1167, 399), (1140, 388), (1101, 377),
          (1076, 362), (1049, 350), (1004, 341), (954, 334), (899, 329), (854, 302), (799, 272), (731, 246),
          (685, 233), (640, 227), (560, 225), (489, 227), (398, 232), (353, 237), (307, 244), (270, 250),
          (253, 253), (200, 281), (157, 298), (120, 310), (110, 318), (105, 345)]
bot_px = [(1192, 515), (1181, 527), (1163, 539), (1122, 547), (1080, 545), (1000, 540), (600, 539),
          (400, 535), (240, 531), (194, 527), (140, 513), (118, 496), (105, 470)]
LEN = U(105)
FRONT_AXLE, REAR_AXLE = U(1010), U(300)
TYRE_R, ARCH_R = 0.372, 0.428

body = vl.Body(
    LEN,
    top=[(U(x), Z(y)) for x, y in top_px],
    bottom=[(U(x), Z(y)) for x, y in bot_px],
    plan=[(0, 0.74), (0.05, 0.825), (0.14, 0.885), (0.30, 0.918), (0.60, 0.940), (1.20, 0.945), (2.60, 0.952),
          (3.70, 0.945), (4.15, 0.915), (4.38, 0.875), (LEN, 0.815)],
    shrink=[(0, 0.04), (0.30, 0.018), (0.55, 0.0), (0.82, 0.0), (0.98, 0.032), (1.15, 0.10), (1.52, 0.265)],
    r_top=vl.Curve1D([(0, 0.05), (0.35, 0.07), (1.1, 0.17), (LEN, 0.17)]), r_bot=0.05, crown=0.028, smooth=True,
    arches=[(FRONT_AXLE, TYRE_R, ARCH_R), (REAR_AXLE, TYRE_R, ARCH_R)],
    bulges=[(FRONT_AXLE, 0.70, 0.66, 0.30, 0.024), (REAR_AXLE, 0.74, 0.70, 0.34, 0.032)],
)

root = vl.empty("EV_Fastback")
b_body, b_glass, b_trim, b_lights = (vl.Builder() for _ in range(4))
body.build(b_body, paint, under)
for axle in (FRONT_AXLE, REAR_AXLE):
    vl.arch_liner(b_trim, body, axle, TYRE_R, ARCH_R, 0.55, under)
vl.rounded_box(b_trim, (0, (FRONT_AXLE + REAR_AXLE) / 2 - LEN / 2, 0.40),
               (1.16, REAR_AXLE - FRONT_AXLE + 0.5, 0.38), under, bevel=0.04)
sil = body.silhouette(0.012)

# ----------------------------------------------------------------------- side detailing
dlo = P((298, 260), (330, 251), (398, 245), (489, 241), (600, 239), (660, 241), (720, 238), (862, 296),
        (918, 336), (800, 335), (700, 329), (600, 325), (489, 319), (398, 311), (348, 298), (316, 283))
side_glass = dlo.buffer(-2.5 / PPM).difference(L((466, 236), (456, 322), w=5.0))
chrome_arch = vl.ring((REAR_AXLE, Z(495)), 0.534, 0.516)
chrome_arch = chrome_arch.intersection(vl.unary_union([
    box(REAR_AXLE - 1, Z(474), REAR_AXLE, 2), box(REAR_AXLE, Z(548), REAR_AXLE + 1, 2)]))
chrome_strip = L((398, 472), (432, 486), (466, 496), (540, 511), (660, 516), (867, 520), w=5.5)
sill = P((400, 521), (620, 526), (874, 529), (874, 556), (400, 556))
seams = vl.unary_union([
    L((341, 299), (329, 350), (337, 396), (362, 430), w=1.5),
    L((593, 327), (600, 390), (601, 524), w=1.5),
    L((872, 338), (878, 362), (882, 386), (883, 410), (882, 445), (880, 478), (878, 510), (877, 540), w=1.8),
])
handles = [P((371, 351), (423, 354), (422, 362), (372, 359)), P((623, 365), (674, 368), (673, 376), (624, 373))]
rear_corner = P((104, 444), (119, 454), (143, 509), (134, 517), (105, 474))

for s in (1, -1):
    m = body.side_map(s)
    vl.patch(b_trim, dlo.intersection(sil), m, 0.005, black)
    vl.patch(b_glass, side_glass.intersection(sil), m, 0.0085, glass)
    vl.patch(b_trim, sill.intersection(sil), m, 0.0062, matte)
    vl.panel(b_trim, chrome_strip.intersection(sil), m, 0.009, chrome, chamfer=0.003)
    vl.patch(b_trim, chrome_arch.intersection(sil), m, 0.0072, chrome)
    vl.patch(b_trim, seams.intersection(sil), m, 0.0075, grey, grid=0.02)
    for h in handles:
        vl.patch(b_trim, h.buffer(1.3 / PPM), m, 0.0062, grey)
        vl.panel(b_body, h, m, 0.011, paint, chamfer=0.004)
    wrap = body.corner_map(s, 45, rear=True)
    tail = [(0.30, 1.092), (0.61, 1.092), (0.77, 0.978), (0.975, 0.855)]
    vl.patch(b_trim, vl.stroke(tail, 0.040), wrap, 0.0070, black, grid=0.02)
    vl.patch(b_lights, vl.stroke(tail, 0.022), wrap, 0.0105, led_red, grid=0.015)
    blade = [(0.850, 0.935), (0.775, 0.862), (0.610, 0.838)]
    vl.patch(b_trim, vl.stroke(blade, 0.040), wrap, 0.0074, black, grid=0.02)
    vl.patch(b_lights, vl.stroke(blade, 0.012), wrap, 0.0109, led_red, grid=0.015)
    vl.patch(b_trim, rear_corner.intersection(sil), m, 0.0066, black)

    # door mirror
    u_m = U(826)
    y_m = u_m - LEN / 2
    vl.cylinder(b_trim, (s * (body.w(u_m, 1.04) - 0.03), y_m, 1.045), (s * 1.02, y_m + 0.04, 1.095), 0.024,
                black)
    vl.ellipsoid(b_trim, (s * 1.065, y_m + 0.05, 1.125), (0.095, 0.135, 0.068), paint, 16, 32)
    vl.ellipsoid(b_lights, (s * 1.070, y_m - 0.080, 1.128), (0.078, 0.012, 0.011), led_white, 8, 24)
    vl.ellipsoid(b_glass, (s * 1.065, y_m + 0.115, 1.122), (0.070, 0.078, 0.046), glass, 10, 20)

# ----------------------------------------------------------------------- glazing seen from above
tm = body.top_map()


def roof_edge(u):
    return body.w(u, body.top(u))


def lid_shape(u0, u1, extra, nose_dip=0.0, tail_dip=0.0, half=None):
    us = [u0 + (u1 - u0) * i / 14 for i in range(15)]
    hw = half or (lambda u: roof_edge(u) + extra)
    pts = [(u, hw(u)) for u in us]
    pts.append((u1 + tail_dip, 0.0))
    pts += [(u, -hw(u)) for u in reversed(us)]
    pts.append((u0 - nose_dip, 0.0))
    return vl.poly(pts)


vl.patch(b_trim, lid_shape(1.28, 2.10, 0.020, nose_dip=0.085), tm, 0.0064, black)
vl.patch(b_glass, lid_shape(1.29, 2.09, 0.014, nose_dip=0.083), tm, 0.0100, glass)
vl.patch(b_glass, lid_shape(2.18, 3.55, -0.020), tm, 0.0100, glass)
vl.patch(b_trim, lid_shape(3.82, 4.39, 0.030, tail_dip=0.040), tm, 0.0064, black)
vl.patch(b_glass, lid_shape(3.87, 4.36, 0.008, tail_dip=0.037), tm, 0.0100, glass)
# rear roof spoiler: white cap over a gloss black lip
z_sp = body.top_z(3.82, 0)
vl.rounded_box(b_trim, (0, 3.90 - LEN / 2, z_sp - 0.012), (1.02, 0.24, 0.022), black, bevel=0.010)
vl.rounded_box(b_body, (0, 3.86 - LEN / 2, z_sp + 0.006), (0.96, 0.18, 0.018), paint, bevel=0.008)
# hood shut lines
for s in (1, -1):
    vl.patch(b_trim, vl.stroke([(0.34, s * 0.50), (0.70, s * 0.66), (1.17, s * 0.70)], 0.007), tm, 0.0058, grey)

# ----------------------------------------------------------------------- nose
fm = body.front_map()


def fpatch(builder, geom, off, mat, grid=0.025):
    vl.patch(builder, geom, fm, off, mat, grid)


fpatch(b_trim, vl.poly([(-0.47, 0.700), (0.47, 0.700), (0.47, 0.752), (-0.47, 0.752)]), 0.006, black)
fpatch(b_lights, vl.stroke([(-0.47, 0.712), (0.47, 0.712)], 0.010), 0.0095, led_white)
for s in (1, -1):
    # headlamp, corner intake and lip wrap round the nose, so project them diagonally
    cm = body.corner_map(s, 45)
    lamp = vl.poly([(0.315, 0.700), (0.50, 0.710), (0.67, 0.732), (0.85, 0.788), (1.015, 0.852),
                    (0.86, 0.846), (0.67, 0.810), (0.50, 0.775), (0.315, 0.750)])
    vl.patch(b_trim, lamp.buffer(0.006), cm, 0.0075, black, grid=0.025)
    vl.patch(b_glass, vl.poly([(0.52, 0.728), (0.67, 0.750), (0.82, 0.798), (0.66, 0.790), (0.52, 0.760)]),
             cm, 0.0100, glass, grid=0.02)
    vl.patch(b_lights, vl.stroke([(0.33, 0.737), (0.50, 0.757), (0.67, 0.791), (0.85, 0.831), (0.96, 0.846)],
                                 0.014), cm, 0.0115, led_white, grid=0.02)
    intake = vl.poly([(0.530, 0.530), (0.680, 0.635), (0.765, 0.455), (0.700, 0.345)])
    vl.patch(b_trim, intake, cm, 0.0085, black, grid=0.025)
    vl.patch(b_trim, vl.stroke([(0.600, 0.462), (0.740, 0.478)], 0.022), cm, 0.013, grey, grid=0.02)
    vl.patch(b_trim, vl.stroke([(0.350, 0.385), (0.520, 0.308), (0.702, 0.350)], 0.024), cm, 0.0095, black,
             grid=0.02)
    for v, z in ((0.34, 0.54), (0.50, 0.635)):
        fpatch(b_trim, vl.circle((s * v, z), 0.012, 14), 0.006, grey, grid=0.012)

fpatch(b_trim, vl.poly([(-0.50, 0.388), (0.50, 0.388), (0.600, 0.248), (-0.600, 0.248)]), 0.008, matte)
for z in (0.275, 0.305, 0.335, 0.363):
    half = 0.50 + (0.388 - z) * 0.70
    fpatch(b_trim, vl.stroke([(-half, z), (half, z)], 0.007), 0.0115, grey)
for i in range(-9, 10):
    fpatch(b_trim, vl.stroke([(i * 0.055, 0.252), (i * 0.047, 0.380)], 0.006), 0.0130, rim_black)
vl.panel(b_trim, vl.rounded_rect(-0.085, 0.272, 0.085, 0.362, 0.012), fm, 0.022, grey, chamfer=0.006)
vl.panel(b_trim, vl.poly([(-0.66, 0.252), (0.66, 0.252), (0.61, 0.212), (-0.61, 0.212)]), fm, 0.016, black,
         chamfer=0.006, grid=0.03)
vl.panel(b_body, vl.rounded_rect(-0.21, 0.452, 0.21, 0.578, 0.014), fm, 0.014, plate, chamfer=0.004)

# ----------------------------------------------------------------------- tail
rm = body.rear_map()


def rpatch(builder, geom, off, mat, grid=0.025):
    vl.patch(builder, geom, rm, off, mat, grid)


rpatch(b_trim, vl.stroke([(-0.46, 1.092), (0.46, 1.092)], 0.048), 0.0074, black)
rpatch(b_lights, vl.stroke([(-0.46, 1.092), (0.46, 1.092)], 0.022), 0.0110, led_red)
rpatch(b_trim, vl.stroke([(-0.62, 1.030), (-0.56, 0.730), (0.56, 0.730), (0.62, 1.030)], 0.008), 0.0055, grey)
rpatch(b_trim, vl.rounded_rect(-0.13, 0.672, 0.13, 0.692, 0.008), 0.007, matte)
valance = vl.poly([(-0.83, 0.545), (-0.57, 0.525), (-0.46, 0.475), (0.46, 0.475), (0.57, 0.525), (0.83, 0.545),
                   (0.79, 0.355), (-0.79, 0.355)])
vl.panel(b_trim, valance, rm, 0.014, black, chamfer=0.008, grid=0.03)
for s in (1, -1):
    rpatch(b_lights, vl.rounded_rect(s * 0.62 - 0.125, 0.480, s * 0.62 + 0.125, 0.505, 0.01), 0.018, led_red)
vl.panel(b_trim, vl.poly([(-0.72, 0.392), (0.72, 0.392), (0.62, 0.305), (-0.62, 0.305)]), rm, 0.030, chrome,
         chamfer=0.012, grid=0.03)
rpatch(b_trim, vl.poly([(-0.54, 0.350), (0.54, 0.350), (0.50, 0.305), (-0.50, 0.305)]), 0.033, matte)

# ----------------------------------------------------------------------- assemble
b_body.to_object("Body_Paint", root)
b_glass.to_object("Body_Glass", root)
b_trim.to_object("Body_Trim", root)
b_lights.to_object("Body_Lights", root)


# ----------------------------------------------------------------------- wheels
def car_wheel():
    tw, rim_r = 0.252, 0.287
    wheel, cal = vl.Builder(), vl.Builder()
    vl.tyre(wheel, TYRE_R, rim_r, tw, tyre_m)
    vl.rim_barrel(wheel, rim_r, tw, rim_silver, rim_black)
    face = tw / 2 - 0.022

    def blade(a0, a1, w0, w1, r0=0.065, r1=0.268, n=10):
        left, right = [], []
        for i in range(n + 1):
            t = i / n
            r = r0 + (r1 - r0) * t
            a = math.radians(a0 + (a1 - a0) * t ** 1.4)
            half = (w0 + (w1 - w0) * t) / 2
            c, sn = math.cos(a), math.sin(a)
            left.append((r * c - half * sn, r * sn + half * c))
            right.append((r * c + half * sn, r * sn - half * c))
        return vl.poly(left + right[::-1])

    dish = lambda r: -0.018 * max(0.0, 1 - r / 0.27) ** 2
    for k in range(5):
        base = 90 + 72 * k
        wide = blade(base - 3, base - 27, 0.042, 0.048)
        slim = blade(base + 12, base + 17, 0.030, 0.026)
        web = vl.poly([(0.06 * math.cos(math.radians(base - 2)), 0.06 * math.sin(math.radians(base - 2))),
                       (0.262 * math.cos(math.radians(base - 22)), 0.262 * math.sin(math.radians(base - 22))),
                       (0.262 * math.cos(math.radians(base + 14)), 0.262 * math.sin(math.radians(base + 14))),
                       (0.06 * math.cos(math.radians(base + 24)), 0.06 * math.sin(math.radians(base + 24)))])
        vl.extrude_disc(wheel, wide, face - 0.030, face, rim_silver, rim_black, grid=0.03, dish=dish)
        vl.extrude_disc(wheel, slim, face - 0.030, face - 0.002, rim_silver, rim_black, grid=0.03, dish=dish)
        inner = web.difference(vl.circle((0, 0), 0.12, 32))
        vl.extrude_disc(wheel, inner.difference(wide.buffer(0.012)).difference(slim.buffer(0.012))
                        .intersection(vl.circle((0, 0), 0.155, 48)),
                        face - 0.052, face - 0.040, rim_black, rim_black, grid=0.03)
    hub = vl.ring((0, 0), 0.098, 0.001)
    vl.extrude_disc(wheel, hub, face - 0.050, face - 0.014, rim_black, rim_black, grid=0.03)
    vl.extrude_disc(wheel, vl.ring((0, 0), rim_r - 0.014, rim_r - 0.030), face - 0.035, face - 0.004,
                    rim_black, rim_black, grid=0.035)
    vl.lathe(wheel, [(face - 0.014, 0.046), (face - 0.004, 0.038), (face - 0.002, 0.001)], rim_black, 36)
    vl.lathe(wheel, [(face - 0.0015, 0.024), (face + 0.001, 0.020), (face - 0.0015, 0.016)], chrome, 28)
    for k in range(5):
        a = math.radians(72 * k + 54)
        p = (face - 0.016, 0.068 * math.cos(a), 0.068 * math.sin(a))
        vl.cylinder(wheel, p, (p[0] + 0.008, p[1], p[2]), 0.011, steel, 12)
    vl.brake(wheel, cal, face - 0.092, 0.222, steel, rim_black, yellow, 148, 214)
    return wheel, cal


wheel_l, cal_l = car_wheel()
wheel_r, cal_r = vl.mirrored_x(wheel_l), vl.mirrored_x(cal_l)
# mirroring across x keeps the caliper toward the nose on both sides
TRACK = 0.812
shared = {}
for side, s, wb, cb in (("L", 1, wheel_l, cal_l), ("R", -1, wheel_r, cal_r)):
    for end, axle in (("F", FRONT_AXLE), ("R", REAR_AXLE)):
        pos = (s * TRACK, axle - LEN / 2, TYRE_R)
        for kind, builder in (("Wheel", wb), ("Caliper", cb)):
            name = f"{kind}_{end}{side}"
            if kind + side not in shared:
                ob = builder.to_object(name, root)
                ob.location = pos
                shared[kind + side] = ob.data
            else:
                ob = bpy.data.objects.new(name, shared[kind + side])
                bpy.context.scene.collection.objects.link(ob)
                ob.parent, ob.location = root, pos

out = os.path.abspath(sys.argv[-1] if sys.argv[-1].endswith(".glb") else
                      os.path.join(os.path.dirname(__file__), "..", "ev_fastback.glb"))
vl.export_glb(out, "EV_Fastback")
tris, lo, hi = vl.stats()
print(f"EXPORTED {out}\n  triangles={tris}  size(W,L,H)={tuple(round(v, 3) for v in (hi - lo))}  "
      f"min_z={lo.z:.4f}  bytes={os.path.getsize(out)}")
