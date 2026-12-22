"""Shared modelling helpers for the vehicle builds (Blender 5.x, `bpy`).

Coordinates used by every build script:
    u = distance from the nose towards the tail (metres)
    v = lateral offset, +v is the vehicle's own left side
    z = height above the ground
Blender world = (v, u - length / 2, z), so the vehicle faces -Y and exports to
glTF / three.js facing +Z with Y up.
"""
import json
import math
import os

import bmesh
import bpy
from mathutils import Vector
from mathutils.geometry import tessellate_polygon
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

GRID = 0.04  # decal subdivision, metres


# --------------------------------------------------------------------------- basics
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def srgb(hex_str):
    def lin(c):
        c /= 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    h = hex_str.lstrip("#")
    return tuple(lin(int(h[i:i + 2], 16)) for i in (0, 2, 4)) + (1.0,)


def material(name, color, metallic=0.0, roughness=0.5, coat=0.0, emission=None, strength=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = srgb(color)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = roughness
    if coat:
        b.inputs["Coat Weight"].default_value = coat
        b.inputs["Coat Roughness"].default_value = 0.05
    if emission:
        b.inputs["Emission Color"].default_value = srgb(emission)
        b.inputs["Emission Strength"].default_value = strength
    return m


class Curve1D:
    """Monotone cubic (or linear) interpolation through (x, y) points."""

    def __init__(self, pts, smooth=False):
        pts = sorted(pts)
        self.x = [p[0] for p in pts]
        self.y = [p[1] for p in pts]
        self.m = None
        if smooth and len(pts) > 2:
            x, y = self.x, self.y
            d = [(y[i + 1] - y[i]) / max(x[i + 1] - x[i], 1e-9) for i in range(len(x) - 1)]
            m = [d[0]] + [0.0] * (len(x) - 2) + [d[-1]]
            for i in range(1, len(x) - 1):
                if d[i - 1] * d[i] > 0:
                    w1 = 2 * (x[i + 1] - x[i]) + (x[i] - x[i - 1])
                    w2 = (x[i + 1] - x[i]) + 2 * (x[i] - x[i - 1])
                    m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
            self.m = m

    def __call__(self, t):
        x, y = self.x, self.y
        if t <= x[0]:
            return y[0]
        if t >= x[-1]:
            return y[-1]
        lo, hi = 0, len(x) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if x[mid] <= t:
                lo = mid
            else:
                hi = mid
        h = max(x[hi] - x[lo], 1e-9)
        s = (t - x[lo]) / h
        if self.m is None:
            return y[lo] + (y[hi] - y[lo]) * s
        s2, s3 = s * s, s * s * s
        return ((2 * s3 - 3 * s2 + 1) * y[lo] + (s3 - 2 * s2 + s) * h * self.m[lo]
                + (-2 * s3 + 3 * s2) * y[hi] + (s3 - s2) * h * self.m[hi])


# --------------------------------------------------------------------------- mesh builder
class Builder:
    def __init__(self):
        self.verts, self.faces, self.fmats, self.mats = [], [], [], []

    def _mi(self, mat):
        if mat not in self.mats:
            self.mats.append(mat)
        return self.mats.index(mat)

    def add(self, verts, faces, mat):
        base = len(self.verts)
        mi = self._mi(mat)
        self.verts.extend(Vector(v) for v in verts)
        for f in faces:
            self.faces.append([base + i for i in f])
            self.fmats.append(mi)

    def to_object(self, name, parent=None, origin=(0, 0, 0), recalc=False, sharp=35, weld=1e-5):
        origin = Vector(origin)
        me = bpy.data.meshes.new(name)
        me.from_pydata([v - origin for v in self.verts], [], self.faces)
        for m in self.mats:
            me.materials.append(m)
        for poly, mi in zip(me.polygons, self.fmats):
            poly.material_index = mi
        bm = bmesh.new()
        bm.from_mesh(me)
        if weld:
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=weld)
        bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-6)
        if recalc:
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()
        me.validate()
        me.shade_smooth()
        me.set_sharp_from_angle(angle=math.radians(sharp))
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        ob.location = origin
        if parent:
            ob.parent = parent
            ob.location = origin - parent_world(parent)
        return ob


def parent_world(ob):
    p = Vector((0, 0, 0))
    while ob:
        p += ob.location
        ob = ob.parent
    return p


def empty(name, location=(0, 0, 0), parent=None):
    e = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(e)
    e.location = Vector(location)
    if parent:
        e.parent = parent
        e.location = Vector(location) - parent_world(parent)
    return e


# --------------------------------------------------------------------------- primitives
def lathe(builder, profile, mat, segments=64, center=(0, 0, 0), axis="x", closed=False):
    """Revolve [(axial, radius), ...] about an axis through `center`."""
    c = Vector(center)
    verts = []
    for a, r in profile:
        for s in range(segments):
            t = 2 * math.pi * s / segments
            p, q = r * math.cos(t), r * math.sin(t)
            off = {"x": (a, p, q), "y": (q, a, p), "z": (p, q, a)}[axis]
            verts.append(c + Vector(off))
    faces = []
    n = len(profile)
    rows = n if closed else n - 1
    for i in range(rows):
        j = (i + 1) % n
        for s in range(segments):
            k = (s + 1) % segments
            faces.append([i * segments + s, i * segments + k, j * segments + k, j * segments + s])
    builder.add(verts, faces, mat)


def cylinder(builder, p0, p1, radius, mat, segments=20, radius1=None):
    p0, p1 = Vector(p0), Vector(p1)
    d = (p1 - p0).normalized()
    a = d.orthogonal().normalized()
    b = d.cross(a)
    r1 = radius if radius1 is None else radius1
    verts = []
    for p, r in ((p0, radius), (p1, r1)):
        for s in range(segments):
            t = 2 * math.pi * s / segments
            verts.append(p + a * (r * math.cos(t)) + b * (r * math.sin(t)))
    faces = [[s, (s + 1) % segments, segments + (s + 1) % segments, segments + s] for s in range(segments)]
    faces.append(list(range(segments))[::-1])
    faces.append([segments + s for s in range(segments)])
    builder.add(verts, faces, mat)


def rounded_box(builder, center, size, mat, bevel=0.02, segments=3, matrix=None):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2]))
    if bevel:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=min(bevel, min(size) * 0.49),
                        segments=segments, profile=0.5, affect="EDGES")
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    c = Vector(center)
    verts = [c + (matrix @ v.co if matrix else v.co) for v in bm.verts]
    faces = [[v.index for v in f.verts] for f in bm.faces]
    bm.free()
    builder.add(verts, faces, mat)


def ellipsoid(builder, center, radii, mat, rings=16, segments=32):
    c = Vector(center)
    verts, faces = [], []
    for i in range(rings + 1):
        ph = math.pi * i / rings - math.pi / 2
        for s in range(segments):
            t = 2 * math.pi * s / segments
            verts.append(c + Vector((radii[0] * math.cos(ph) * math.cos(t),
                                     radii[1] * math.cos(ph) * math.sin(t),
                                     radii[2] * math.sin(ph))))
    for i in range(rings):
        for s in range(segments):
            k = (s + 1) % segments
            faces.append([i * segments + s, i * segments + k, (i + 1) * segments + k, (i + 1) * segments + s])
    builder.add(verts, faces, mat)


# --------------------------------------------------------------------------- 2D helpers
def poly(pts):
    return Polygon(pts).buffer(0)


def stroke(pts, width, closed=False, cap="flat"):
    line = LineString(pts + [pts[0]] if closed else pts)
    return line.buffer(width / 2, cap_style=cap, join_style="mitre", mitre_limit=2.0)


def circle(c, r, n=48):
    return Polygon([(c[0] + r * math.cos(2 * math.pi * i / n), c[1] + r * math.sin(2 * math.pi * i / n))
                    for i in range(n)])


def ring(c, r_outer, r_inner):
    return circle(c, r_outer).difference(circle(c, r_inner))


def rounded_rect(a0, b0, a1, b1, r):
    r = min(r, (a1 - a0) / 2 - 1e-4, (b1 - b0) / 2 - 1e-4)
    return box(a0 + r, b0 + r, a1 - r, b1 - r).buffer(r, quad_segs=6)


def mirror_a(geom, about=0.0):
    from shapely.affinity import scale
    return scale(geom, xfact=-1, yfact=1, origin=(about, 0))


def polygons_of(geom):
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    return [g for g in getattr(geom, "geoms", []) for g in polygons_of(g)]


def tessellate(geom, grid=GRID):
    """Split a shapely geometry on a grid and triangulate it -> (points2d, tris)."""
    pts, tris, index = [], [], {}

    def vid(p):
        k = (round(p[0], 5), round(p[1], 5))
        if k not in index:
            index[k] = len(pts)
            pts.append(k)
        return index[k]

    for pg in polygons_of(geom):
        a0, b0, a1, b1 = pg.bounds
        i0, i1 = math.floor(a0 / grid), math.ceil(a1 / grid)
        j0, j1 = math.floor(b0 / grid), math.ceil(b1 / grid)
        for i in range(i0, i1):
            strip = pg.intersection(box(i * grid, b0 - 1, (i + 1) * grid, b1 + 1))
            if strip.is_empty:
                continue
            for j in range(j0, j1):
                for cell in polygons_of(strip.intersection(box(a0 - 1, j * grid, a1 + 1, (j + 1) * grid))):
                    if cell.area < 1e-9:
                        continue
                    loops = [list(cell.exterior.coords)[:-1]]
                    loops += [list(h.coords)[:-1] for h in cell.interiors]
                    flat = [p for lp in loops for p in lp]
                    for t in tessellate_polygon([[Vector((p[0], p[1], 0)) for p in lp] for lp in loops]):
                        ids = [vid(flat[q]) for q in t]
                        if len(set(ids)) == 3:
                            tris.append(ids)
    return pts, tris


# --------------------------------------------------------------------------- lofted body
class Body:
    def __init__(self, length, top, bottom, plan, shrink, r_top, r_bot, crown=0.02,
                 arches=(), bulges=(), smooth=False):
        self.L = length
        self.top = Curve1D(top, smooth)
        self.base_bottom = Curve1D(bottom, smooth)
        self.plan = Curve1D(plan, True)
        self.shrink = Curve1D(shrink, smooth)
        self.r_top, self.r_bot, self.crown = r_top, r_bot, crown
        self.arches, self.bulges = list(arches), list(bulges)
        self._breaks = [p[0] for p in top] + [p[0] for p in bottom]

    def bottom(self, u):
        z = self.base_bottom(u)
        for uc, zc, r in self.arches:
            if abs(u - uc) < r:
                z = max(z, zc + math.sqrt(r * r - (u - uc) ** 2))
        return min(z, self.top(u) - 0.02)

    def radii(self, u):
        h = self.top(u) - self.bottom(u)
        r_top = self.r_top(u) if callable(self.r_top) else self.r_top
        return min(r_top, 0.45 * h), min(self.r_bot, 0.45 * h)

    def w(self, u, z):
        """Half width of the body side at (u, z)."""
        zt, zb = self.top(u), self.bottom(u)
        z = min(max(z, zb), zt)
        rt, rb = self.radii(u)
        val = self.plan(u) - self.shrink(z)
        for uc, zc, du, dz, amp in self.bulges:
            q = ((u - uc) / du) ** 2 + ((z - zc) / dz) ** 2
            if q < 1:
                val += amp * (1 - q) ** 2
        if z > zt - rt:
            d = z - (zt - rt)
            val -= rt - math.sqrt(max(rt * rt - d * d, 0))
        if z < zb + rb:
            d = (zb + rb) - z
            val -= rb - math.sqrt(max(rb * rb - d * d, 0))
        return max(val, 0.01)

    def section(self, u, n_arc=6, n_side=26, n_roof=8):
        zt, zb = self.top(u), self.bottom(u)
        rt, rb = self.radii(u)
        zs = [zb + rb * (1 - math.cos(math.pi / 2 * i / n_arc)) for i in range(n_arc)]
        zs += [zb + rb + (zt - rt - zb - rb) * i / n_side for i in range(n_side + 1)]
        zs += [zt - rt + rt * math.sin(math.pi / 2 * i / n_arc) for i in range(1, n_arc + 1)]
        side = [(self.w(u, z), z) for z in zs]
        wb, wt = side[0][0], side[-1][0]
        floor = [(wb * i / 4, zb) for i in range(4)]
        roof = [(wt * (1 - i / n_roof), zt + self.crown * (1 - (1 - i / n_roof) ** 2))
                for i in range(1, n_roof + 1)]
        return floor + side + roof

    def stations(self, step=0.025):
        us = {0.0, self.L}
        us.update(i * step for i in range(int(self.L / step) + 1))
        us.update(u for u in self._breaks if 0 <= u <= self.L)
        for uc, _, r in self.arches:
            for d in (0.0, 0.003, 0.012, 0.03, 0.055):
                us.update([uc - r + d, uc + r - d])
        out = []
        for u in sorted(us):
            if 0 <= u <= self.L and (not out or u - out[-1] > 0.0015):
                out.append(u)
        out[-1] = self.L
        return out

    def build(self, builder, paint, under):
        half = self.L / 2
        us = self.stations()
        rings = []
        for u in us:
            sec = self.section(u)
            full = sec + [(-v, z) for v, z in reversed(sec[1:-1])]
            rings.append([Vector((v, u - half, z)) for v, z in full])
        n = len(rings[0])
        for a, b in zip(rings, rings[1:]):
            for i in range(n):
                k = (i + 1) % n
                quad = [a[i], a[k], b[k], b[i]]
                # floor and the first step of the lower corner; choosing by index keeps the edge clean
                builder.add(quad, [[0, 1, 2, 3]], under if i < 5 or i >= n - 5 else paint)
        for r, rev in ((rings[0], False), (rings[-1], True)):
            tris = tessellate_polygon([[Vector((p.x, p.z, 0)) for p in r]])
            nrm_y = 1.0 if rev else -1.0
            faces = []
            for t in tris:
                a, b, c = (r[i] for i in t)
                faces.append(list(t) if (b - a).cross(c - a).y * nrm_y >= 0 else list(t)[::-1])
            builder.add(r, faces, paint)

    # ----- surface lookups -----
    def silhouette(self, inset=0.004):
        us = self.stations(0.02)
        pts = [(u, self.top(u)) for u in us] + [(u, self.bottom(u)) for u in reversed(us)]
        return Polygon(pts).buffer(0).buffer(-inset, join_style="mitre")

    def inside(self, u, v, z):
        zt = self.top(u)
        if z > zt:  # crowned upper surface
            wt = self.w(u, zt)
            return abs(v) <= wt and z <= zt + self.crown * (1 - (v / wt) ** 2) + 1e-4
        return z >= self.bottom(u) - 1e-4 and abs(v) <= self.w(u, z)

    def _end_u(self, v, z, start, step):
        u, prev = start, start
        for _ in range(int(self.L / abs(step)) + 2):
            if 0 <= u <= self.L and self.inside(u, v, z):
                lo, hi = prev, u
                for _ in range(14):
                    mid = (lo + hi) / 2
                    if self.inside(mid, v, z):
                        hi = mid
                    else:
                        lo = mid
                return hi
            prev = u
            u = min(max(u + step, 0), self.L)
        # outside the footprint: fall back to the closest width at this height
        if abs(v) > 0.05:
            return self._end_u(v * 0.97, z, start, step)
        return start

    def front_u(self, v, z):
        return self._end_u(v, z, 0.0, 0.012)

    def rear_u(self, v, z):
        return self._end_u(v, z, self.L, -0.012)

    def top_z(self, u, v):
        zt = self.top(u)
        wt = self.w(u, zt)
        if abs(v) <= wt:
            return zt + self.crown * (1 - (v / wt) ** 2)
        lo, hi = max(self.bottom(u), zt - max(self.radii(u)[0], 0.02) - 0.25), zt
        for _ in range(20):
            mid = (lo + hi) / 2
            if self.w(u, mid) >= abs(v):
                lo = mid
            else:
                hi = mid
        return lo

    # ----- mappers: (a, b, offset) -> point, plus outward direction -----
    # Offsets run along the surface normal, so decals stay clear of the paint even
    # where the body turns away from the projection direction.
    def _mapper(self, depth, point, outward, normal_from_slopes, h=0.004, limit=6.0):
        depth_cache, normal_cache = {}, {}

        def d(a, b):
            k = (round(a, 5), round(b, 5))
            if k not in depth_cache:
                depth_cache[k] = depth(a, b)
            return depth_cache[k]

        def f(a, b, off):
            k = (round(a, 5), round(b, 5))
            if k not in normal_cache:
                da = (d(a + h, b) - d(a - h, b)) / (2 * h)
                db = (d(a, b + h) - d(a, b - h)) / (2 * h)
                da = max(-limit, min(limit, da))
                db = max(-limit, min(limit, db))
                normal_cache[k] = Vector(normal_from_slopes(da, db)).normalized()
            return point(a, b, d(a, b)) + normal_cache[k] * off

        return f, Vector(outward)

    def side_map(self, s):
        half = self.L / 2
        return self._mapper(self.w, lambda u, z, v: Vector((s * v, u - half, z)), (s, 0, 0),
                            lambda dvu, dvz: (s, -dvu, -dvz), limit=2.0)

    def front_map(self):
        half = self.L / 2
        return self._mapper(self.front_u, lambda v, z, u: Vector((v, u - half, z)), (0, -1, 0),
                            lambda duv, duz: (duv, -1, duz))

    def rear_map(self):
        half = self.L / 2
        return self._mapper(self.rear_u, lambda v, z, u: Vector((v, u - half, z)), (0, 1, 0),
                            lambda duv, duz: (-duv, 1, -duz))

    def corner_map(self, s, angle, rear=False):
        """Project along a level direction `angle` degrees round from the nose (or tail) towards side `s`.

        (a, z): `a` is measured across that view from that end, about |v|cos(angle) + d sin(angle),
        where d is the distance in from the nose (or tail).
        """
        half, far = self.L / 2, 1.6
        t = math.radians(angle)
        end = 1.0 if rear else -1.0
        out = Vector((s * math.sin(t), end * math.cos(t), 0))
        across = Vector((s * math.cos(t), -end * math.sin(t), 0))
        nose = Vector((0, end * half, 0))

        def start(a, z):
            return nose + across * a + out * far + Vector((0, 0, z))

        def depth(a, z):
            o = start(a, z)

            def hit(d):
                p = o - out * d
                u = p.y + half
                return 0 <= u <= self.L and self.inside(u, p.x, z)

            d = 0.0
            while d < far + 1.5:
                if hit(d):
                    lo, hi = max(d - 0.012, 0.0), d
                    for _ in range(14):
                        mid = (lo + hi) / 2
                        lo, hi = (lo, mid) if hit(mid) else (mid, hi)
                    return hi
                d += 0.012
            raise ValueError(f"corner_map misses the body at a={a:.3f}, z={z:.3f}")

        return self._mapper(depth, lambda a, z, d: start(a, z) - out * d, out,
                            lambda da, dz: out + across * da + Vector((0, 0, dz)))

    def top_map(self):
        half = self.L / 2
        return self._mapper(self.top_z, lambda u, v, z: Vector((v, u - half, z)), (0, 0, 1),
                            lambda dzu, dzv: (-dzv, -dzu, 1), limit=3.0)


# --------------------------------------------------------------------------- surface patches
def refine(pts, tris, at, tol=0.0008, passes=4):
    """Split edges wherever the flat triangle would sag away from the curved surface.

    New midpoints are appended to `pts` in place.
    """
    for _ in range(passes):
        mids = {}

        def mid(i, j):
            k = (min(i, j), max(i, j))
            if k not in mids:
                a, b = pts[i], pts[j]
                m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                flat = (at(i) + at(j)) / 2
                if math.hypot(a[0] - b[0], a[1] - b[1]) > 0.006 and (at.point(m) - flat).length > tol:
                    pts.append(m)
                    mids[k] = len(pts) - 1
                else:
                    mids[k] = None
            return mids[k]

        out, changed = [], False
        for a, b, c in tris:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            n = sum(x is not None for x in (ab, bc, ca))
            if n == 0:
                out.append([a, b, c])
                continue
            changed = True
            if n == 3:
                out += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
            else:
                # rotate so the split edges are (a,b) and, if two, (b,c)
                while ab is None or (n == 2 and bc is None):
                    a, b, c, ab, bc, ca = b, c, a, bc, ca, ab
                if n == 1:
                    out += [[a, ab, c], [ab, b, c]]
                else:
                    out += [[a, ab, c], [ab, bc, c], [ab, b, bc]]
        tris = out
        if not changed:
            break
    return pts, tris


class _Sampler:
    def __init__(self, fn, pts, offset):
        self.fn, self.pts, self.offset, self.cache = fn, pts, offset, {}

    def __call__(self, i):
        return self.point(self.pts[i])

    def point(self, p):
        if p not in self.cache:
            self.cache[p] = self.fn(p[0], p[1], self.offset)
        return self.cache[p]


def patch(builder, geom, mapping, offset, mat, grid=GRID):
    """Conform a 2D polygon onto a body surface, lifted by `offset`."""
    fn, outward = mapping
    pts, tris = tessellate(geom, grid)
    pts = list(pts)
    sampler = _Sampler(fn, pts, offset)
    pts, tris = refine(pts, tris, sampler)
    verts = [fn(a, b, offset) for a, b in pts]
    faces = []
    for t in tris:
        p, q, r = (verts[i] for i in t)
        faces.append(t if (q - p).cross(r - p).dot(outward) >= 0 else t[::-1])
    builder.add(verts, faces, mat)


def panel(builder, geom, mapping, height, mat, base=0.0, chamfer=0.012, grid=GRID, side_mat=None):
    """A raised body panel: chamfered top plus side walls down to the surface."""
    fn, _ = mapping
    side_mat = side_mat or mat
    for pg in polygons_of(geom):
        inner = pg.buffer(-chamfer, join_style="mitre", mitre_limit=2.0) if chamfer else pg
        if inner.is_empty:
            inner, chamfer = pg, 0
        patch(builder, inner, mapping, base + height, mat, grid)
        low = base + max(height - chamfer * 0.7, 0)
        if chamfer:
            _ring_band(builder, pg.difference(inner), inner, fn, mapping[1], low, base + height, mat, grid)
        for loop in [pg.exterior] + list(pg.interiors):
            _wall(builder, pg, loop, fn, base, low, side_mat, grid)


def _ring_band(builder, band, inner, fn, outward, low, high, mat, grid):
    pts, tris = tessellate(band, grid)
    edge = inner.boundary
    verts = [fn(a, b, high if edge.distance(Point(a, b)) < 2e-4 else low) for a, b in pts]
    faces = []
    for t in tris:
        p, q, r = (verts[i] for i in t)
        faces.append(t if (q - p).cross(r - p).dot(outward) >= 0 else t[::-1])
    builder.add(verts, faces, mat)


def _wall(builder, pg, loop, fn, lo, hi, mat, grid):
    cs = list(loop.coords)
    for (a0, b0), (a1, b1) in zip(cs, cs[1:]):
        length = math.hypot(a1 - a0, b1 - b0)
        if length < 1e-6:
            continue
        steps = max(1, int(math.ceil(length / grid)))
        na, nb = (b1 - b0) / length, -(a1 - a0) / length
        ma, mb = (a0 + a1) / 2, (b0 + b1) / 2
        if pg.contains(Point(ma + na * 1e-3, mb + nb * 1e-3)):
            na, nb = -na, -nb
        for i in range(steps):
            t0, t1 = i / steps, (i + 1) / steps
            p0 = (a0 + (a1 - a0) * t0, b0 + (b1 - b0) * t0)
            p1 = (a0 + (a1 - a0) * t1, b0 + (b1 - b0) * t1)
            quad = [fn(*p0, lo), fn(*p1, lo), fn(*p1, hi), fn(*p0, hi)]
            nrm = (quad[2] - quad[0]).cross(quad[3] - quad[1])
            mid = ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
            want = fn(mid[0] + na * 0.01, mid[1] + nb * 0.01, hi) - fn(mid[0], mid[1], hi)
            builder.add(quad, [[0, 1, 2, 3] if nrm.dot(want) >= 0 else [3, 2, 1, 0]], mat)


# --------------------------------------------------------------------------- lettering
_LETTERS = None


def text_geom(string, cap_height, width=None, spacing=0.06):
    """Lettering as shapely geometry with its baseline-left corner at (0, 0)."""
    global _LETTERS
    if _LETTERS is None:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lettering.json")) as fh:
            _LETTERS = json.load(fh)["glyphs"]
    from shapely.affinity import scale, translate
    parts, x = [], 0.0
    for ch in string:
        g = _LETTERS[ch]
        shape = Polygon()
        for c in g["contours"]:
            shape = shape.symmetric_difference(Polygon(c).buffer(0))
        parts.append(translate(shape, x, 0))
        x += g["adv"] + spacing
    geom = unary_union(parts)
    a0, b0, a1, _ = geom.bounds
    geom = translate(geom, -a0, 0)
    sy = cap_height
    sx = (width / (a1 - a0)) if width else cap_height
    return scale(geom, sx, sy, origin=(0, 0))


# --------------------------------------------------------------------------- export
def export_glb(path, root_name):
    root = bpy.data.objects[root_name]
    bpy.ops.object.select_all(action="DESELECT")

    def select(ob):
        ob.select_set(True)
        for c in ob.children:
            select(c)

    select(root)
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True, export_yup=True,
                              export_apply=True, export_cameras=False, export_lights=False)


def stats():
    tris = 0
    lo, hi = Vector((1e9,) * 3), Vector((-1e9,) * 3)
    bpy.context.view_layer.update()
    for ob in bpy.context.scene.objects:
        if ob.type != "MESH":
            continue
        ob.data.calc_loop_triangles()
        tris += len(ob.data.loop_triangles)
        for v in ob.data.vertices:
            p = ob.matrix_world @ v.co
            lo = Vector(map(min, lo, p))
            hi = Vector(map(max, hi, p))
    return tris, lo, hi


# --------------------------------------------------------------------------- wheels
def mirrored_x(builder):
    out = Builder()
    out.verts = [Vector((-v.x, v.y, v.z)) for v in builder.verts]
    out.faces = [f[::-1] for f in builder.faces]
    out.fmats, out.mats = list(builder.fmats), list(builder.mats)
    return out


def extrude_disc(builder, geom, x_back, x_front, face_mat, side_mat, grid=0.03, dish=None):
    """Extrude a (y, z) wheel-plane shape along +x. `dish(r)` offsets x by radius."""
    dish = dish or (lambda r: 0.0)
    fn = lambda y, z, off: Vector((off + dish(math.hypot(y, z)), y, z))
    patch(builder, geom, (fn, Vector((1, 0, 0))), x_front, face_mat, grid)
    patch(builder, geom, (fn, Vector((-1, 0, 0))), x_back, side_mat, grid)
    for pg in polygons_of(geom):
        for loop in [pg.exterior] + list(pg.interiors):
            _wall(builder, pg, loop, fn, x_back, x_front, side_mat, grid)


def tyre(builder, radius, rim_r, width, mat, segments=72):
    hw, r = width / 2, radius
    prof = [(-hw + 0.03, rim_r), (-hw + 0.006, rim_r + 0.025), (-hw, (rim_r + r) / 2), (-hw + 0.006, r - 0.035),
            (-hw + 0.022, r - 0.011), (-hw + 0.045, r)]
    for x in (-width * 0.19, 0.0, width * 0.19):
        prof += [(x - 0.009, r), (x - 0.005, r - 0.011), (x + 0.005, r - 0.011), (x + 0.009, r)]
    prof += [(hw - 0.045, r), (hw - 0.022, r - 0.011), (hw - 0.006, r - 0.035), (hw, (rim_r + r) / 2),
             (hw - 0.006, rim_r + 0.025), (hw - 0.03, rim_r)]
    lathe(builder, prof, mat, segments)


def rim_barrel(builder, rim_r, width, lip_mat, barrel_mat, segments=72):
    hw = width / 2
    lathe(builder, [(hw - 0.028, rim_r + 0.004), (hw - 0.010, rim_r + 0.006), (hw - 0.004, rim_r - 0.006),
                    (hw - 0.012, rim_r - 0.020), (hw - 0.035, rim_r - 0.024)], lip_mat, segments)
    lathe(builder, [(hw - 0.035, rim_r - 0.024), (-hw + 0.04, rim_r - 0.04), (-hw + 0.035, rim_r + 0.002),
                    (hw - 0.028, rim_r + 0.004)], barrel_mat, segments)
    lathe(builder, [(-hw + 0.06, 0.001), (-hw + 0.06, rim_r - 0.04)], barrel_mat, segments)


def brake(disc_builder, caliper_builder, x, disc_r, disc_mat, hub_mat, caliper_mat, start_deg, end_deg):
    lathe(disc_builder, [(x - 0.012, 0.09), (x - 0.012, disc_r), (x + 0.012, disc_r), (x + 0.012, 0.09)], disc_mat)
    lathe(disc_builder, [(x + 0.012, 0.09), (x + 0.04, 0.085), (x + 0.04, 0.001)], hub_mat)
    pts = []
    n = 16
    for i in range(n + 1):
        t = math.radians(start_deg + (end_deg - start_deg) * i / n)
        pts.append((math.cos(t) * (disc_r + 0.025), math.sin(t) * (disc_r + 0.025)))
    for i in range(n, -1, -1):
        t = math.radians(start_deg + (end_deg - start_deg) * i / n)
        pts.append((math.cos(t) * (disc_r - 0.065), math.sin(t) * (disc_r - 0.065)))
    extrude_disc(caliper_builder, poly(pts), x - 0.035, x + 0.045, caliper_mat, caliper_mat)


def arch_liner(builder, body, uc, zc, radius, v_in, mat):
    """Dark wheel-well lining under a wheel arch, both sides."""
    half = body.L / 2
    n = 36
    for s in (1, -1):
        prev = None
        r = radius * 0.985
        path = [(uc - r * math.cos(math.pi * i / n), zc + r * math.sin(math.pi * i / n)) for i in range(n + 1)]
        # run the lining down both legs of the opening, to the bottom edge of the body
        path = ([(uc - r, body.base_bottom(uc - r) + 0.012)] + path
                + [(uc + r, body.base_bottom(uc + r) + 0.012)])
        for u, z in path:
            z = min(z, body.top(u) - 0.02)
            outer = Vector((s * max(body.w(u, z) - 0.025, v_in), u - half, z))
            inner = Vector((s * v_in, u - half, z))
            if prev:
                builder.add([prev[0], outer, inner, prev[1]], [[0, 1, 2, 3]], mat)
            prev = (outer, inner)
        pts = [Vector((s * v_in, u - half, z)) for u, z in path]
        builder.add(pts, [list(range(len(pts)))], mat)
