"""CNIQ Logistics electric delivery van with roof drone -> GLB.

Outlines are traced from the side view of the reference turntable video
(1280x720 pixels); U()/Z() convert those pixels to metres.
"""
import math
import os
import sys

import bpy  # noqa: F401  (provides mathutils)
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vehiclelib as vl  # noqa: E402
from shapely.geometry import Polygon  # noqa: E402
from shapely.affinity import translate  # noqa: E402

PPM, X0, GROUND = 245.0, 115.0, 587.0


def U(x):
    return (x - X0) / PPM


def Z(y):
    return (GROUND - y) / PPM


def P(*pts):
    """Polygon from side-view pixel coordinates."""
    return vl.poly([(U(x), Z(y)) for x, y in pts])


def L(*pts, w=4.0, **kw):
    """Stroke (w in pixels) along side-view pixel coordinates."""
    return vl.stroke([(U(x), Z(y)) for x, y in pts], w / PPM, **kw)


def C(x, y, r):
    return vl.circle((U(x), Z(y)), r / PPM, 28)


def mirror_pts(pts):
    return vl.poly(pts), vl.poly([(-v, z) for v, z in pts])


vl.reset_scene()

# ----------------------------------------------------------------------- materials
paint = vl.material("MAT_Paint_PearlWhite", "#e9ebee", metallic=0.15, roughness=0.32, coat=1.0)
black = vl.material("MAT_Trim_GlossBlack", "#0d0f12", metallic=0.2, roughness=0.18, coat=0.6)
matte = vl.material("MAT_Trim_MatteBlack", "#17181b", roughness=0.7)
grey = vl.material("MAT_Trim_Graphite", "#3a3d42", metallic=0.55, roughness=0.42)
glass = vl.material("MAT_Glass_Tinted", "#26333d", metallic=0.6, roughness=0.06, coat=1.0)
blue = vl.material("MAT_Livery_Blue", "#1b5aa6", roughness=0.35, coat=0.6)
orange = vl.material("MAT_Livery_Orange", "#e9772a", roughness=0.35, coat=0.6)
under = vl.material("MAT_Underbody", "#121315", roughness=0.85)
led_white = vl.material("MAT_Light_White", "#ffffff", emission="#eef6ff", strength=2.2)
led_red = vl.material("MAT_Light_Red", "#a3060a", emission="#ff1a14", strength=1.4)
led_amber = vl.material("MAT_Light_Amber", "#e8860c", emission="#ff9a12", strength=1.3)
led_logo = vl.material("MAT_Light_LogoOrange", "#ff8a1e", emission="#ff7a12", strength=1.8)
led_green = vl.material("MAT_Light_Green", "#20d060", emission="#2bff77", strength=2.5)
led_blue = vl.material("MAT_Light_Blue", "#2a7cff", emission="#2f8bff", strength=2.5)
tyre_m = vl.material("MAT_Tyre_Rubber", "#17181a", roughness=0.86)
rim_m = vl.material("MAT_Wheel_Graphite", "#666a70", metallic=0.85, roughness=0.36)
rim_dark = vl.material("MAT_Wheel_Dark", "#222429", metallic=0.7, roughness=0.45)
steel = vl.material("MAT_Metal_Steel", "#8a8d92", metallic=1.0, roughness=0.4)

# ----------------------------------------------------------------------- body shell
top_px = [(115, 462), (118, 428), (130, 395), (158, 366), (181, 349), (187, 311), (202, 296), (250, 264),
          (300, 231), (346, 199), (382, 180), (409, 165), (455, 150), (500, 141), (546, 136), (600, 133),
          (660, 132), (760, 136), (850, 141), (930, 148), (1000, 158), (1055, 166), (1118, 168), (1140, 176),
          (1150, 232), (1155, 318), (1160, 392), (1173, 428), (1178, 500), (1170, 516)]
bot_px = [(115, 506), (130, 522), (150, 534), (172, 540), (200, 545), (380, 548), (600, 548), (860, 548),
          (925, 546), (1120, 540), (1142, 526), (1160, 515), (1178, 505)]
LEN = U(1178)
FRONT_AXLE, REAR_AXLE = U(268), U(1024)
TYRE_R, ARCH_R = 0.38, 0.432

body = vl.Body(
    LEN,
    top=[(U(x), Z(y)) for x, y in top_px],
    bottom=[(U(x), Z(y)) for x, y in bot_px],
    plan=[(0, 0.70), (0.06, 0.81), (0.16, 0.89), (0.40, 0.945), (0.75, 0.965), (2.5, 0.968),
          (3.8, 0.962), (4.12, 0.950), (LEN, 0.915)],
    shrink=[(0, 0.0), (1.05, 0.0), (1.32, 0.028), (1.86, 0.135)],
    r_top=0.13, r_bot=0.055, crown=0.018,
    arches=[(FRONT_AXLE, TYRE_R, ARCH_R), (REAR_AXLE, TYRE_R, ARCH_R)],
)

root = vl.empty("CNIQ_Van")
b_body, b_glass, b_livery, b_trim, b_lights = (vl.Builder() for _ in range(5))
body.build(b_body, paint, under)
for axle in (FRONT_AXLE, REAR_AXLE):
    vl.arch_liner(b_trim, body, axle, TYRE_R, ARCH_R, 0.55, under)
vl.rounded_box(b_trim, (0, (FRONT_AXLE + REAR_AXLE) / 2 - LEN / 2, 0.40),
               (1.18, REAR_AXLE - FRONT_AXLE + 0.55, 0.40), under, bevel=0.04)
sil = body.silhouette(0.012)

# ----------------------------------------------------------------------- side artwork
glazing = P((179, 348), (188, 311), (240, 272), (381, 180), (554, 158), (637, 154), (606, 219), (545, 252),
            (454, 299), (385, 307), (338, 312), (246, 329), (196, 346))
windows = [
    P((243, 275), (379, 184), (397, 183), (380, 236), (372, 296), (345, 294), (283, 285)),
    P((405, 182), (553, 163), (537, 247), (455, 293), (392, 299)),
    P((560, 162), (632, 159), (603, 214), (543, 247)),
]
accent = P((335, 309), (356, 315), (378, 355), (392, 367), (468, 408), (562, 452), (662, 455), (834, 447),
           (834, 474), (660, 476), (553, 473), (470, 431), (386, 385), (362, 361), (340, 322))
a_wedge = P((336, 311), (386, 303), (382, 340), (373, 362), (361, 341), (345, 318))
skirt = P((660, 468), (836, 462), (836, 500), (862, 542), (778, 542), (764, 526))

front_pod = P((117, 500), (119, 428), (131, 394), (159, 365), (199, 339), (250, 321), (335, 311), (351, 325),
              (372, 362), (403, 420), (419, 458), (406, 495), (385, 544), (140, 542), (119, 520))
rear_pod = P((824, 446), (908, 364), (956, 355), (1049, 354), (1096, 357), (1118, 369), (1162, 399),
             (1180, 441), (1177, 495), (1158, 526), (1122, 540), (1060, 546), (960, 547), (886, 545),
             (854, 534), (824, 500))


def arch_cut(axle, extra=0.006):
    return vl.circle((axle, TYRE_R), ARCH_R + extra, 72)


front_pod = front_pod.difference(arch_cut(FRONT_AXLE))
rear_pod = rear_pod.difference(arch_cut(REAR_AXLE))
arch_trim = vl.unary_union([vl.ring((a, TYRE_R), ARCH_R + 0.022, ARCH_R - 0.004)
                            for a in (FRONT_AXLE, REAR_AXLE)])

pillar = P((1112, 169), (1151, 172), (1143, 205), (1152, 300), (1164, 398), (1147, 388), (1122, 361),
           (1104, 354), (1122, 330), (1121, 228))
pillar_led = L((1140, 214), (1146, 300), (1154, 380), w=5)

stripe_orange = [
    P((806, 358), (842, 329), (871, 328), (1052, 328), (868, 338), (854, 343), (831, 359)),
    P((797, 363), (834, 363), (828, 368), (791, 368)),
    P((788, 370), (826, 370), (819, 376), (781, 376)),
    P((760, 396), (777, 381), (808, 381), (793, 396)),
    P((563, 397), (722, 388), (741, 388), (732, 395), (640, 399)),
    P((1065, 311), (1083, 280), (1122, 245), (1122, 267)),
]
stripe_blue = [
    P((736, 395), (776, 361), (792, 361), (753, 395)),
    P((670, 446), (722, 405), (798, 405), (842, 367), (868, 345), (940, 340), (1050, 337), (1122, 275),
      (1123, 332), (1108, 353), (956, 355), (908, 364), (893, 373), (830, 444)),
]

# livery lettering, laid out in (u, z)
badge_c = (U(745), Z(250))
badge = vl.ring(badge_c, 56 / PPM, 49 / PPM)
arrow_pts = [(U(x), Z(y)) for x, y in [(712, 246), (774, 223), (748, 284), (740, 254)]]
arrow = vl.stroke(arrow_pts, 6.5 / PPM, closed=True)
cniq = translate(vl.text_geom("CNIO", 62 / PPM, width=224 / PPM, spacing=0.09), U(821), Z(267))
q_tail = P((1006, 240), (1024, 240), (1047, 271), (1029, 271))
cniq = cniq.difference(q_tail.buffer(2.2 / PPM))
logistics = translate(vl.text_geom("LOGISTICS", 32 / PPM, width=222 / PPM, spacing=0.11), U(820), Z(305))
block_mid = (U(689) + U(1047)) / 2

seams = vl.unary_union([
    L((668, 134), (661, 300), (653, 444), w=2.6),
    L((668, 150), (792, 157), (806, 170), (806, 330), w=1.4),
    L((386, 316), (398, 366), w=2.0),
    L((383, 546), (404, 494), (419, 457), (402, 420), (373, 362), w=2.0),
])
front_vents = [P((426, 532), (446, 499), (499, 516), (485, 532)), P((545, 523), (558, 515), (592, 515), (598, 523))]
side_tech = [P((688, 480), (768, 481), (777, 488), (776, 520), (766, 526), (740, 524))]

for s in (1, -1):
    m = body.side_map(s)
    vl.patch(b_trim, glazing.intersection(sil), m, 0.005, black)
    for w in windows:
        vl.patch(b_glass, w.intersection(sil), m, 0.0098, glass)
    vl.patch(b_trim, accent.intersection(sil), m, 0.0064, black)
    vl.patch(b_trim, a_wedge.intersection(sil), m, 0.0078, black)
    vl.patch(b_trim, skirt.intersection(sil), m, 0.004, matte)
    vl.patch(b_trim, seams.intersection(sil), m, 0.0075, grey)
    vl.patch(b_trim, arch_trim.intersection(sil), m, 0.0045, matte)
    vl.patch(b_trim, pillar.intersection(sil), m, 0.0062, black)
    vl.patch(b_lights, pillar_led.intersection(sil), m, 0.0095, led_red)
    for g in stripe_blue:
        vl.patch(b_livery, g.intersection(sil), m, 0.004, blue)
    for g in stripe_orange:
        vl.patch(b_livery, g.intersection(sil), m, 0.0056, orange)

    art = [(badge, orange), (arrow, orange), (cniq, blue), (q_tail, orange), (logistics, orange)]
    for g, mat in art:
        if s < 0:  # right side: flip the block so it still reads left-to-right
            g = vl.mirror_a(g, block_mid)
        vl.patch(b_livery, g.intersection(sil), m, 0.0062, mat, grid=0.025)

    vl.panel(b_body, front_pod.intersection(sil), m, 0.022, paint, chamfer=0.016)
    vl.panel(b_body, rear_pod.intersection(sil), m, 0.026, paint, chamfer=0.018)

    for g in front_vents:
        vl.panel(b_trim, g, m, 0.006, matte, chamfer=0.004, side_mat=grey)
    for g in side_tech:
        vl.panel(b_trim, g, m, 0.012, grey, chamfer=0.006, side_mat=matte)
    # sill character line and rear-pod details
    vl.panel(b_trim, P((560, 536), (640, 522), (766, 528), (766, 541), (700, 545), (560, 545)), m, 0.012,
             paint, chamfer=0.006)
    vl.panel(b_lights, P((172, 430), (184, 416), (197, 415), (188, 429)), m, 0.028, led_amber, chamfer=0.004)
    vl.panel(b_lights, P((179, 357), (193, 348), (217, 349), (182, 370)), m, 0.027, black, chamfer=0.004)
    vl.patch(b_lights, L((183, 364), (196, 353), (212, 352), w=3), m, 0.0295, led_white)
    vl.panel(b_trim, C(363, 384, 8), m, 0.034, black, chamfer=0.006)
    vl.panel(b_trim, P((912, 409), (948, 408), (948, 415), (912, 416)), m, 0.031, black, chamfer=0.003)
    vl.panel(b_trim, P((900, 418), (908, 416), (906, 440), (899, 440)), m, 0.031, black, chamfer=0.003)
    vl.panel(b_trim, C(865, 508, 11), m, 0.030, grey, chamfer=0.005, side_mat=black)
    vl.panel(b_trim, C(833, 499, 4.5), m, 0.030, black, chamfer=0.002)
    vl.panel(b_trim, P((667, 402), (678, 401), (680, 427), (669, 428)), m, 0.012, black, chamfer=0.004)
    vl.panel(b_trim, P((714, 396), (746, 396), (746, 399), (714, 399)).buffer(1.5 / PPM), m, 0.007, grey,
             chamfer=0.002)

    # camera mirror on a short stalk
    u_m, z_m = U(384), Z(292)
    y_m = u_m - LEN / 2
    vl.cylinder(b_trim, (s * (body.w(u_m, z_m) - 0.02), y_m, z_m - 0.02), (s * 1.03, y_m + 0.03, z_m + 0.02),
                0.018, black)
    vl.rounded_box(b_trim, (s * 1.055, y_m + 0.035, z_m + 0.03), (0.075, 0.17, 0.095), black, bevel=0.03)

# ----------------------------------------------------------------------- windscreen & roof
def roof_edge(u, extra):
    return body.w(u, body.top(u)) + extra


def screen(u0, u1, extra, nose_dip):
    us = [u0 + (u1 - u0) * i / 14 for i in range(15)]
    pts = [(u, roof_edge(u, extra)) for u in us] + [(u, -roof_edge(u, extra)) for u in reversed(us)]
    pts.append((u0 - nose_dip, 0.0))
    return vl.poly(pts)


screen_frame = screen(U(206), U(421), 0.006, 0.02)
screen_glass = screen(U(236), U(406), -0.040, 0.02)
tm = body.top_map()
vl.patch(b_trim, screen_frame, tm, 0.006, black)
vl.patch(b_glass, screen_glass, tm, 0.010, glass)
# roof bar, rails, landing pad, sensor pods
def roof_block(u0, u1, v0, v1, h, mat, builder=b_trim, bevel=0.03):
    u_mid, v_mid = (u0 + u1) / 2, (v0 + v1) / 2
    z0, z1 = body.top_z(u0, v_mid), body.top_z(u1, v_mid)
    ang = math.atan2(z1 - z0, u1 - u0)
    vl.rounded_box(builder, (v_mid, u_mid - LEN / 2, body.top_z(u_mid, v_mid) + h / 2),
                   (v1 - v0, (u1 - u0) / math.cos(ang), h), mat, bevel=bevel,
                   matrix=Matrix.Rotation(ang, 3, "X"))


roof_block(U(468), U(578), -0.34, 0.34, 0.075, black)
roof_block(U(486), U(560), -0.28, 0.28, 0.092, grey)
for s in (1, -1):
    roof_block(U(935), U(1065), s * 0.56 - 0.045, s * 0.56 + 0.045, 0.055, black)
    roof_block(U(430), U(470), s * 0.55 - 0.05, s * 0.55 + 0.05, 0.035, black, bevel=0.012)
roof_block(2.02, 2.66, -0.34, 0.34, 0.038, matte, bevel=0.012)
roof_block(2.14, 2.54, -0.22, 0.22, 0.050, grey, bevel=0.012)

# small header logo above the windscreen (read from the front)
hdr = vl.text_geom("CNIO", 0.075, width=0.27, spacing=0.09)
hdr_tail = vl.poly([(0.232, 0.028), (0.252, 0.028), (0.278, -0.006), (0.258, -0.006)])
hdr_mark = vl.ring((-0.07, 0.038), 0.045, 0.034)
for g, mat in ((hdr.difference(hdr_tail.buffer(0.004)), blue), (hdr_tail, orange), (hdr_mark, orange)):
    # (x, y) of the lettering -> (u, v): top of the letters towards the tail
    from shapely.ops import transform
    g2 = transform(lambda x, y, z=None: ([U(424) + yy for yy in y], [xx - 0.10 for xx in x]), g)
    vl.patch(b_livery, g2, tm, 0.012, mat, grid=0.02)

# ----------------------------------------------------------------------- nose
fm = body.front_map()


def fpanel(builder, pts, h, mat, chamfer=0.012, **kw):
    vl.panel(builder, vl.poly(pts), fm, h, mat, chamfer=chamfer, grid=0.025, **kw)


def fpatch(builder, geom, off, mat, grid=0.02):
    vl.patch(builder, geom, fm, off, mat, grid)


hood = [(-0.66, 0.90), (0.66, 0.90), (0.80, 1.13), (0.66, 1.21), (-0.66, 1.21), (-0.80, 1.13)]
fpatch(b_trim, vl.poly(hood), 0.012, black)
for i, z in enumerate((0.985, 1.045, 1.105)):
    fpanel(b_trim, [(-0.44, z), (0.44, z), (0.46, z + 0.028), (-0.46, z + 0.028)], 0.030, matte, chamfer=0.006,
           side_mat=grey)

mask = [(-0.38, 0.93), (0.38, 0.93), (0.41, 0.84), (0.53, 0.72), (0.53, 0.55), (0.30, 0.40), (0.26, 0.40),
        (0.26, 0.26), (-0.26, 0.26), (-0.26, 0.40), (-0.30, 0.40), (-0.53, 0.55), (-0.53, 0.72), (-0.41, 0.84)]
mask_geom = vl.poly(mask).buffer(0.022, join_style="mitre")
vl.panel(b_trim, mask_geom, fm, 0.022, grey, chamfer=0.010, grid=0.025, side_mat=matte)
logo_z, logo_off = 0.66, 0.030
fpanel(b_trim, list(vl.circle((0, logo_z), 0.19, 40).exterior.coords)[:-1], 0.026, matte, chamfer=0.006)
fpatch(b_lights, vl.ring((0, logo_z), 0.180, 0.152), logo_off, led_logo)
nose_arrow = [(-0.085, logo_z + 0.000), (0.090, logo_z + 0.080), (0.008, logo_z - 0.098), (-0.010, logo_z - 0.018)]
# the viewer in front sees +v on the right, so the arrow points up and to the right
fpatch(b_lights, vl.stroke(nose_arrow, 0.020, closed=True), logo_off, led_logo, grid=0.012)

pod_pts = [(0.37, 0.93), (0.60, 0.955), (0.79, 0.91), (0.825, 0.70), (0.815, 0.28), (0.72, 0.215), (0.45, 0.22),
           (0.29, 0.30), (0.30, 0.40), (0.545, 0.55), (0.545, 0.725), (0.42, 0.85)]
for s in (1, -1):
    fpanel(b_body, [(s * v, z) for v, z in pod_pts], 0.045, paint, chamfer=0.028)
    # headlight housing, angular LED signature and projector
    fpanel(b_trim, [(s * v, z) for v, z in [(0.47, 0.955), (0.67, 0.945), (0.83, 1.14), (0.70, 1.255),
                                            (0.45, 1.07)]], 0.028, black, chamfer=0.012)
    fpatch(b_lights, vl.stroke([(s * 0.665, 1.232), (s * 0.492, 1.075), (s * 0.492, 1.022), (s * 0.545, 0.962)],
                               0.030), 0.034, led_white)
    # projector lenses
    for v, z, r, lift in ((0.645, 1.09, 0.055, 0.030), (0.665, 0.875, 0.062, 0.048)):
        u = body.front_u(s * v, z)
        y = u - lift - LEN / 2
        vl.cylinder(b_trim, (s * v, y + 0.05, z), (s * v, y - 0.012, z), r, black, 28)
        vl.lathe(b_trim, [(-0.022, r * 0.92), (-0.012, r * 0.92), (-0.012, r * 0.66), (-0.022, r * 0.66)], grey,
                 28, (s * v, y, z), axis="y", closed=True)
        vl.ellipsoid(b_glass, (s * v, y - 0.012, z), (r * 0.62, r * 0.36, r * 0.62), glass, 12, 24)
    # vertical daytime running lamps
    bar = vl.rounded_rect(s * 0.80 - 0.038, 0.33, s * 0.80 + 0.038, 0.66, 0.03)
    vl.panel(b_trim, bar.buffer(0.016), fm, 0.050, grey, base=0.0, chamfer=0.006, grid=0.02)
    fpatch(b_lights, bar, 0.0545, led_white)
    # parking sensors and pod side vent
    fpatch(b_trim, vl.circle((s * 0.66, 0.40), 0.012, 12), 0.050, matte)
    fpanel(b_trim, [(s * 0.545, 0.56), (s * 0.585, 0.58), (s * 0.585, 0.72), (s * 0.545, 0.74)], 0.040, matte,
           chamfer=0.006)

intake = [(-0.47, 0.300), (0.47, 0.300), (0.41, 0.225), (-0.41, 0.225)]
fpatch(b_trim, vl.poly(intake), 0.020, matte)
for i in range(-8, 9):
    fpatch(b_trim, vl.stroke([(i * 0.048 - 0.015, 0.233), (i * 0.048 + 0.015, 0.292)], 0.008), 0.026, grey)
fpanel(b_trim, [(-0.62, 0.222), (0.62, 0.222), (0.56, 0.190), (-0.56, 0.190)], 0.030, black, chamfer=0.008)

# ----------------------------------------------------------------------- tail
rm = body.rear_map()


def rpanel(builder, geom, h, mat, chamfer=0.01, **kw):
    vl.panel(builder, geom, rm, h, mat, chamfer=chamfer, grid=0.03, **kw)


def rpatch(builder, geom, off, mat, grid=0.025):
    vl.patch(builder, geom, rm, off, mat, grid)


frame = vl.poly([(-0.855, 0.74), (0.855, 0.74), (0.855, 1.43), (0.765, 1.74), (-0.765, 1.74), (-0.855, 1.43)])
rpatch(b_trim, frame, 0.006, black)
door = [(0.006, 0.765), (0.50, 0.765), (0.745, 1.07), (0.73, 1.55), (0.69, 1.685), (0.006, 1.685)]
for s in (1, -1):
    rpanel(b_body, vl.poly([(s * v, z) for v, z in door]), 0.018, paint, chamfer=0.010)
    tail = vl.stroke([(s * 0.775, 1.69), (s * 0.815, 1.50), (s * 0.815, 1.12), (s * 0.55, 0.805)], 0.062)
    rpanel(b_trim, tail, 0.030, black, chamfer=0.008)
    rpatch(b_lights, vl.stroke([(s * 0.773, 1.678), (s * 0.813, 1.50), (s * 0.813, 1.125), (s * 0.565, 0.827)],
                               0.013), 0.033, led_red, grid=0.015)
    rpanel(b_trim, vl.rounded_rect(s * 0.775 - 0.022, 1.20, s * 0.775 + 0.022, 1.42, 0.012), 0.030, grey,
           chamfer=0.004)
rpatch(b_trim, vl.stroke([(0, 0.765), (0, 1.69)], 0.010), 0.021, grey)
# slim LED line along the top edge, joining the two side lines
rpatch(b_trim, vl.stroke([(-0.775, 1.692), (0.775, 1.692)], 0.030), 0.030, black)
rpatch(b_lights, vl.stroke([(-0.773, 1.692), (0.773, 1.692)], 0.012), 0.034, led_red, grid=0.015)
rpatch(b_trim, vl.rounded_rect(-0.27, 1.700, 0.27, 1.755, 0.02), 0.012, black)
rpatch(b_lights, vl.rounded_rect(-0.22, 1.714, 0.22, 1.738, 0.01), 0.016, led_red)
rpatch(b_trim, vl.rounded_rect(-0.30, 0.955, -0.16, 1.000, 0.008), 0.024, steel)

bumper = vl.poly([(-0.875, 0.22), (-0.60, 0.18), (0.60, 0.18), (0.875, 0.22), (0.875, 0.735), (-0.875, 0.735)])
rpanel(b_trim, bumper, 0.024, matte, chamfer=0.020)
rpanel(b_trim, vl.rounded_rect(-0.62, 0.40, 0.62, 0.66, 0.05), 0.038, black, chamfer=0.012)
for s in (1, -1):
    rpatch(b_lights, vl.rounded_rect(s * 0.83 - 0.016, 0.42, s * 0.83 + 0.016, 0.62, 0.012), 0.028, led_red)
for v in (-0.40, -0.20, 0.0, 0.20, 0.40):
    u = body.rear_u(v, 0.27)
    vl.rounded_box(b_trim, (v, u - LEN / 2 + 0.01, 0.245), (0.028, 0.13, 0.13), black, bevel=0.008)

# rear part of the side that wraps into the black bumper
for s in (1, -1):
    vl.patch(b_trim, P((1163, 425), (1178, 440), (1178, 500), (1166, 512)).intersection(sil),
             body.side_map(s), 0.030, matte)

# ----------------------------------------------------------------------- open roof hatch
HATCH_U, HATCH_LEN = 3.02, 0.86
hinge = Vector((0, HATCH_U - LEN / 2, body.top_z(HATCH_U, 0) + 0.015))
b_hatch = vl.Builder()
lid = Polygon([(-0.40, 0.0), (0.40, 0.0), (0.45, 0.20), (0.45, HATCH_LEN - 0.22), (0.30, HATCH_LEN),
               (-0.30, HATCH_LEN), (-0.45, HATCH_LEN - 0.22), (-0.45, 0.20)])
lid_map = (lambda x, y, off: Vector((x, hinge.y + y, hinge.z + off))), Vector((0, 0, 1))
vl.panel(b_hatch, lid, lid_map, 0.038, paint, chamfer=0.020, grid=0.08)
vl.patch(b_hatch, lid, ((lid_map[0]), Vector((0, 0, -1))), 0.0, paint, grid=0.08)
vl.patch(b_hatch, lid.buffer(-0.17), ((lid_map[0]), Vector((0, 0, -1))), -0.003, grey, grid=0.08)
# dark cargo opening revealed under the lid
vl.patch(b_trim, vl.rounded_rect(HATCH_U + 0.04, -0.38, HATCH_U + HATCH_LEN - 0.08, 0.38, 0.08), tm, 0.007, under)

# ----------------------------------------------------------------------- assemble body objects
b_body.to_object("Body_Paint", root)
b_glass.to_object("Body_Glass", root)
b_livery.to_object("Body_Livery", root)
b_trim.to_object("Body_Trim", root)
b_lights.to_object("Body_Lights", root)
hatch = b_hatch.to_object("RoofHatch", root, origin=hinge)
hatch.rotation_euler.x = math.radians(33)


# ----------------------------------------------------------------------- wheels
def van_wheel():
    tw, rim_r = 0.265, 0.303
    wheel, cal = vl.Builder(), vl.Builder()
    vl.tyre(wheel, TYRE_R, rim_r, tw, tyre_m)
    vl.rim_barrel(wheel, rim_r, tw, rim_m, rim_dark)
    face = tw / 2 - 0.028
    spokes = []
    for k in range(6):
        a = math.radians(90 + 60 * k)

        def rot(r, t):
            return (r * math.cos(a) - t * math.sin(a), r * math.sin(a) + t * math.cos(a))

        spoke = vl.poly([rot(0.075, -0.052), rot(0.150, -0.036), rot(0.296, -0.098), rot(0.296, -0.036),
                         rot(0.222, 0.0), rot(0.296, 0.036), rot(0.296, 0.098), rot(0.150, 0.036),
                         rot(0.075, 0.052)])
        spokes.append(spoke)
    star = vl.unary_union(spokes + [vl.circle((0, 0), 0.105, 48), vl.ring((0, 0), rim_r - 0.012, rim_r - 0.046)])
    vl.extrude_disc(wheel, star, face - 0.045, face, rim_m, rim_dark, grid=0.035)
    vl.lathe(wheel, [(face, 0.072), (face + 0.012, 0.060), (face + 0.014, 0.001)], rim_dark, 40)
    vl.lathe(wheel, [(face + 0.015, 0.030), (face + 0.020, 0.022), (face + 0.015, 0.014)], steel, 28)
    for k in range(6):
        a = math.radians(60 * k)
        vl.cylinder(wheel, (face - 0.005, 0.082 * math.cos(a), 0.082 * math.sin(a)),
                    (face + 0.006, 0.082 * math.cos(a), 0.082 * math.sin(a)), 0.014, steel, 12)
    vl.brake(wheel, cal, face - 0.095, 0.215, steel, rim_dark, grey, 25, 80)
    return wheel, cal


wheel_l, cal_l = van_wheel()
wheel_r, cal_r = vl.mirrored_x(wheel_l), vl.mirrored_x(cal_l)
TRACK = 0.815
shared = {}
for side, s, wb, cb in (("L", 1, wheel_l, cal_l), ("R", -1, wheel_r, cal_r)):
    for end, axle in (("F", FRONT_AXLE), ("R", REAR_AXLE)):
        pos = (s * TRACK, axle - LEN / 2, TYRE_R)
        name = f"Wheel_{end}{side}"
        if side not in shared:
            ob = wb.to_object(name, root)
            ob.location = pos
            shared[side] = ob.data
            cal_mesh = cb.to_object(f"Caliper_{end}{side}", root)
            cal_mesh.location = pos
            shared["cal" + side] = cal_mesh.data
        else:
            for nm, data in ((name, shared[side]), (f"Caliper_{end}{side}", shared["cal" + side])):
                ob = vl.bpy.data.objects.new(nm, data)
                vl.bpy.context.scene.collection.objects.link(ob)
                ob.parent, ob.location = root, pos

# ----------------------------------------------------------------------- drone
DU = 2.34
pad_top = body.top_z(DU, 0) + 0.050
centre = Vector((0, DU - LEN / 2, pad_top + 0.200))
drone = vl.empty("Drone", centre, root)
d = vl.Builder()
dl = vl.Builder()


def off(x, y, z):
    return centre + Vector((x, y, z))


vl.ellipsoid(d, off(0, 0, 0), (0.15, 0.20, 0.062), black, 14, 32)
vl.ellipsoid(d, off(0, -0.01, 0.040), (0.115, 0.155, 0.045), paint, 12, 32)
vl.rounded_box(d, off(0, 0.02, -0.055), (0.17, 0.21, 0.045), grey, bevel=0.018)
HUBS = {"FL": (0.37, -0.31), "FR": (-0.37, -0.31), "RL": (0.37, 0.31), "RR": (-0.37, 0.31)}
for key, (x, y) in HUBS.items():
    vl.cylinder(d, off(x * 0.25, y * 0.25, 0.0), off(x, y, 0.028), 0.022, black, 14, radius1=0.016)
    vl.cylinder(d, off(x, y, 0.002), off(x, y, 0.072), 0.036, grey, 20)
    vl.cylinder(d, off(x, y, 0.072), off(x, y, 0.092), 0.012, steel, 12)
    lamp = led_green if key == "FL" else led_red if key.startswith("R") else led_blue
    vl.ellipsoid(dl, off(x, y, -0.008), (0.028, 0.028, 0.016), lamp, 8, 16)
for s in (1, -1):  # landing gear
    top_f, top_r = off(s * 0.08, -0.08, -0.05), off(s * 0.08, 0.10, -0.05)
    foot_f = Vector((s * 0.19, centre.y - 0.13, pad_top + 0.013))
    foot_r = Vector((s * 0.19, centre.y + 0.15, pad_top + 0.013))
    vl.cylinder(d, top_f, foot_f, 0.014, black, 12)
    vl.cylinder(d, top_r, foot_r, 0.014, black, 12)
    vl.cylinder(d, foot_f + Vector((0, -0.06, 0)), foot_r + Vector((0, 0.06, 0)), 0.014, black, 12)
vl.ellipsoid(d, off(0, -0.13, -0.085), (0.048, 0.048, 0.048), black, 12, 24)
vl.cylinder(d, off(0, -0.16, -0.085), off(0, -0.19, -0.085), 0.026, grey, 20)
vl.ellipsoid(dl, off(0, -0.19, -0.085), (0.017, 0.008, 0.017), glass, 8, 16)
# side name plates
for s in (1, -1):
    plate_map = (lambda x, z, o, s=s: Vector((s * (0.152 + o), centre.y + s * x, centre.z + z))), Vector((s, 0, 0))
    vl.patch(d, vl.rounded_rect(-0.095, -0.028, 0.095, 0.030, 0.012), plate_map, 0.0, paint)
    name = translate(vl.text_geom("CNIO", 0.034, width=0.12, spacing=0.09), -0.045, -0.015)
    tail_bit = vl.poly([(0.053, -0.002), (0.063, -0.002), (0.079, -0.018), (0.069, -0.018)])
    vl.patch(d, name.difference(tail_bit.buffer(0.002)), plate_map, 0.002, blue, grid=0.02)
    vl.patch(d, tail_bit, plate_map, 0.0025, orange)
    vl.patch(d, vl.ring((-0.070, 0.002), 0.019, 0.013), plate_map, 0.002, orange, grid=0.012)
d.to_object("Drone_Body", drone)
dl.to_object("Drone_Lights", drone)

for key, (x, y) in HUBS.items():
    hub = off(x, y, 0.096)
    p = vl.Builder()
    vl.cylinder(p, hub + Vector((0, 0, -0.008)), hub + Vector((0, 0, 0.010)), 0.020, black, 16)
    ang = math.radians({"FL": 25, "FR": -40, "RL": 70, "RR": 5}[key])
    for k in (0, math.pi):
        a = ang + k
        blade = []
        for r, w in ((0.018, 0.008), (0.06, 0.022), (0.14, 0.018), (0.215, 0.009)):
            blade.append((r, w))
        outline = [(r, w) for r, w in blade] + [(r, -w) for r, w in reversed(blade)]
        verts = [hub + Vector((r * math.cos(a) - w * math.sin(a), r * math.sin(a) + w * math.cos(a), w * 0.25))
                 for r, w in outline]
        p.add(verts, [list(range(len(verts)))], matte)
    p.to_object(f"Drone_Prop_{key}", drone, origin=hub)

# ----------------------------------------------------------------------- export
out = os.path.abspath(sys.argv[-1] if sys.argv[-1].endswith(".glb") else
                      os.path.join(os.path.dirname(__file__), "..", "cniq_logistics_van.glb"))
vl.export_glb(out, "CNIQ_Van")
tris, lo, hi = vl.stats()
print(f"EXPORTED {out}\n  triangles={tris}  size(W,L,H)={tuple(round(v, 3) for v in (hi - lo))}  "
      f"min_z={lo.z:.4f}  bytes={os.path.getsize(out)}")
