# EV Crossover: reference-matched vehicle example

A white electric crossover built in Blender from a reference video, using the `blender-director`, `vehicle-artist`, `materials` and `lighting` skills. The badge, plate and tyre lettering are generic; no real brand is shown.

![Front three-quarter view](previews/front.webp)

| Rear | Side |
|---|---|
| ![Rear three-quarter view](previews/rear.webp) | ![Side view](previews/side.webp) |
| ![Door mirror](previews/mirror.webp) | ![Alloy wheel and tyre](previews/wheel.webp) |

## Model

`SM_EV_Crossover.glb` (glTF 2.0 binary, textures embedded)

| | |
|---|---|
| Size | 4.71 m long, 1.52 m high, 2.18 m wide including mirrors |
| Geometry | 350,110 triangles, 78 objects, 36 materials |
| Orientation | Metres, faces -Y in Blender and +Z in glTF, wheels on the ground |
| Separate parts | Doors, bonnet, tailgate, glass, lamps, mirrors, interior, and each wheel, brake disc and caliper |

This is a hero asset for renders and product viewers. For real-time games, make LODs and collision first (`lod-pipeline`, `collision-proxy`).

Import it with **File > Import > glTF 2.0** in Blender.

## Rebuild from the scripts

```bash
pip install bpy numpy scipy scikit-image shapely matplotlib pymeshlab
cd examples/ev-crossover/scripts
python features.py                      # body surface and panel cuts -> panels.pkl
python export.py ../SM_EV_Crossover     # writes the .glb and .blend
python preview.py 960 f34 side rear     # optional studio previews
python audit.py ../SM_EV_Crossover.blend  # optional check for hidden back faces
```

`shape.py` holds the body profile curves, `features.py` the panel, lamp and window outlines, and `details.py` the lamps, mirrors, trim and interior.
