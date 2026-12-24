"""Energy Inside You: 28 s vertical 3D science Short, built and rendered in Blender Cycles.

Run:  blender -b -P scene.py -- --out frames/ [--scale 100] [--step 1] [--samples 48] [--frames 1-840]
Captions are added afterwards by captions.py (see render.sh).
"""
import math
import random
import sys

import os

import bpy
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))

FPS = 30
CYAN = (0.05, 0.75, 1.0, 1)
AMBER = (1.0, 0.45, 0.06, 1)
CHEST = Vector((0, 0, 1.25))
CELLS_Y, LATTICE_Y, PAIR_Y, TEXT_Y = 12.0, 22.0, 38.0, 42.0

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
opt = {"out": "//frames/", "scale": "100", "step": "1", "samples": "48", "frames": "1-840", "render": "1"}
for k, v in zip(argv[::2], argv[1::2]):
    opt[k.lstrip("-")] = v
rng = random.Random(11)


def f(sec):
    return int(round(sec * FPS)) + 1


# ---------------------------------------------------------------- scene
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.fps = FPS
sc.frame_start, sc.frame_end = [int(x) for x in opt["frames"].split("-")]
sc.frame_step = int(opt["step"])
sc.render.resolution_x, sc.render.resolution_y = 1080, 1920
sc.render.resolution_percentage = int(opt["scale"])
sc.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "OPTIX"
sc.cycles.device = "GPU"
sc.cycles.samples = int(opt["samples"])
sc.cycles.use_adaptive_sampling = True
sc.cycles.use_denoising = True
sc.cycles.denoiser = "OPTIX"
sc.cycles.max_bounces = 4
sc.cycles.transparent_max_bounces = 12
sc.cycles.volume_step_rate = 4.0
sc.cycles.volume_max_steps = 256
sc.render.use_persistent_data = True
sc.cycles.adaptive_threshold = 0.03
sc.render.use_motion_blur = True
sc.render.motion_blur_shutter = 0.45
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Punchy"
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGB"
sc.render.image_settings.compression = 30
sc.render.filepath = opt["out"]

world = bpy.data.worlds.new("World")
sc.world = world
world.use_nodes = True
wn = world.node_tree.nodes
wn["Background"].inputs["Color"].default_value = (0.004, 0.006, 0.014, 1)
wn["Background"].inputs["Strength"].default_value = 1.0
vol = wn.new("ShaderNodeVolumePrincipled")
vol.inputs["Density"].default_value = 0.006
vol.inputs["Anisotropy"].default_value = 0.55
vol.inputs["Color"].default_value = (0.7, 0.85, 1.0, 1)
world.node_tree.links.new(vol.outputs[0], wn["World Output"].inputs["Volume"])

# compositor bloom
sc.use_nodes = True
nt = sc.node_tree
rl, comp = nt.nodes["Render Layers"], nt.nodes["Composite"]
glare = nt.nodes.new("CompositorNodeGlare")
glare.glare_type = "FOG_GLOW"
glare.quality = "HIGH"
glare.threshold = 0.7
glare.size = 8
glare.mix = -0.55
lens = nt.nodes.new("CompositorNodeLensdist")
lens.use_fit = True
lens.inputs["Dispersion"].default_value = 0.012
nt.links.new(rl.outputs["Image"], glare.inputs["Image"])
nt.links.new(glare.outputs["Image"], lens.inputs["Image"])
nt.links.new(lens.outputs["Image"], comp.inputs["Image"])


# ---------------------------------------------------------------- helpers
def socket_key(sock, frame, value):
    sock.default_value = value
    sock.keyframe_insert("default_value", frame=frame)


def visible(obj, *ranges):
    """Render only inside the given (first, last) frame ranges."""
    obj.hide_render = True
    obj.keyframe_insert("hide_render", frame=0)
    for a, b in ranges:
        obj.hide_render = False
        obj.keyframe_insert("hide_render", frame=a)
        obj.hide_render = True
        obj.keyframe_insert("hide_render", frame=b + 1)
    for fc in obj.animation_data.action.fcurves:
        if fc.data_path == "hide_render":
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT"


def link(obj):
    sc.collection.objects.link(obj)
    return obj


def sphere_mesh(name, subdiv=3):
    import bmesh
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1.0)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


def obj(name, data, loc=(0, 0, 0), scale=1.0, mat=None):
    o = bpy.data.objects.new(name, data)
    o.location = loc
    o.scale = (scale,) * 3 if isinstance(scale, (int, float)) else scale
    if mat:
        o.data.materials.append(mat) if not o.data.materials else None
    return link(o)


def emission(name, color, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n = m.node_tree.nodes
    n.clear()
    out = n.new("ShaderNodeOutputMaterial")
    em = n.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = color
    em.inputs["Strength"].default_value = strength
    m.node_tree.links.new(em.outputs[0], out.inputs[0])
    return m


def shell(name, color, strength, power=2.5, base=0.0):
    """Glassy see-through shell: glows at grazing angles (fresnel rim), clear in the middle."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.blend_method = "BLEND"
    n, L = m.node_tree.nodes, m.node_tree.links
    n.clear()
    out = n.new("ShaderNodeOutputMaterial")
    lw = n.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.5
    pw = n.new("ShaderNodeMath"); pw.operation = "POWER"; pw.inputs[1].default_value = power
    add = n.new("ShaderNodeMath"); add.operation = "ADD"; add.inputs[1].default_value = base; add.use_clamp = True
    em = n.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = color
    em.inputs["Strength"].default_value = strength
    tr = n.new("ShaderNodeBsdfTransparent")
    mix = n.new("ShaderNodeMixShader")
    L.new(lw.outputs["Facing"], pw.inputs[0])
    L.new(pw.outputs[0], add.inputs[0])
    L.new(add.outputs[0], mix.inputs[0])
    L.new(tr.outputs[0], mix.inputs[1])
    L.new(em.outputs[0], mix.inputs[2])
    L.new(mix.outputs[0], out.inputs[0])
    return m


# ---------------------------------------------------------------- human silhouette (metaballs)
mb = bpy.data.metaballs.new("Body")
mb.resolution = 0.03
mb.render_resolution = 0.02
mb.threshold = 0.6


def capsule(a, b, r):
    a, b = Vector(a), Vector(b)
    e = mb.elements.new(type="CAPSULE")
    e.co = (a + b) / 2
    e.radius = r
    e.size_x = (b - a).length / 2
    e.rotation = Vector((1, 0, 0)).rotation_difference((b - a).normalized())


def ellipsoid(c, r, sx, sy, sz):
    e = mb.elements.new(type="ELLIPSOID")
    e.co = c
    e.radius = r
    e.size_x, e.size_y, e.size_z = sx, sy, sz


ball = mb.elements.new(type="BALL"); ball.co = (0, 0, 1.64); ball.radius = 0.17
capsule((0, 0.0, 1.45), (0, 0.0, 1.52), 0.1)
ellipsoid((0, 0, 1.24), 0.3, 0.95, 0.55, 1.0)
ellipsoid((0, 0, 0.98), 0.27, 0.95, 0.6, 0.75)
for s in (-1, 1):
    capsule((s * 0.2, 0, 1.38), (s * 0.27, 0.02, 1.1), 0.085)
    capsule((s * 0.27, 0.02, 1.1), (s * 0.31, -0.03, 0.83), 0.07)
    ball = mb.elements.new(type="BALL"); ball.co = (s * 0.32, -0.035, 0.77); ball.radius = 0.07
    capsule((s * 0.1, 0, 0.88), (s * 0.12, 0.01, 0.48), 0.12)
    capsule((s * 0.12, 0.01, 0.48), (s * 0.13, 0.03, 0.08), 0.095)
    capsule((s * 0.13, 0.0, 0.05), (s * 0.13, -0.1, 0.04), 0.06)

body_mat = bpy.data.materials.new("BodyMat")
body_mat.use_nodes = True
bn, bl = body_mat.node_tree.nodes, body_mat.node_tree.links
bsdf = bn["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.012, 0.014, 0.02, 1)
bsdf.inputs["Roughness"].default_value = 0.35
bsdf.inputs["Coat Weight"].default_value = 0.6
tc = bn.new("ShaderNodeTexCoord")
sub = bn.new("ShaderNodeVectorMath"); sub.operation = "DISTANCE"; sub.inputs[1].default_value = CHEST
mr = bn.new("ShaderNodeMapRange"); mr.inputs["From Min"].default_value = 0.0; mr.inputs["From Max"].default_value = 0.42
mr.inputs["To Min"].default_value = 1.0; mr.inputs["To Max"].default_value = 0.0
pw = bn.new("ShaderNodeMath"); pw.operation = "POWER"; pw.inputs[1].default_value = 2.2
noise = bn.new("ShaderNodeTexNoise"); noise.inputs["Scale"].default_value = 18
vein = bn.new("ShaderNodeMath"); vein.operation = "MULTIPLY"
bl.new(tc.outputs["Object"], sub.inputs[0])
bl.new(sub.outputs["Value"], mr.inputs["Value"])
bl.new(mr.outputs["Result"], pw.inputs[0])
bl.new(pw.outputs[0], vein.inputs[0])
bl.new(noise.outputs["Fac"], vein.inputs[1])
rim = bn.new("ShaderNodeLayerWeight"); rim.inputs["Blend"].default_value = 0.25
rimpow = bn.new("ShaderNodeMath"); rimpow.operation = "POWER"; rimpow.inputs[1].default_value = 4.0
bl.new(rim.outputs["Facing"], rimpow.inputs[0])
core_amt = bn.new("ShaderNodeMath"); core_amt.operation = "MULTIPLY"; core_amt.name = "CoreGain"
core_amt.inputs[1].default_value = 30.0
bl.new(vein.outputs[0], core_amt.inputs[0])
mixc = bn.new("ShaderNodeMix"); mixc.data_type = "RGBA"
mixc.inputs["A"].default_value = CYAN
mixc.inputs["B"].default_value = AMBER
bl.new(pw.outputs[0], mixc.inputs["Factor"])
rimg = bn.new("ShaderNodeMath"); rimg.operation = "MULTIPLY"; rimg.inputs[1].default_value = 0.5
bl.new(rimpow.outputs[0], rimg.inputs[0])
tot = bn.new("ShaderNodeMath"); tot.operation = "ADD"
bl.new(core_amt.outputs[0], tot.inputs[0])
bl.new(rimg.outputs[0], tot.inputs[1])
bl.new(mixc.outputs["Result"], bsdf.inputs["Emission Color"])
bl.new(tot.outputs[0], bsdf.inputs["Emission Strength"])
mb.materials.append(body_mat)
body = obj("Body", mb)
gain = core_amt.inputs[1]
for t, v in ((0, 6), (0.6, 18), (0.75, 9), (1.4, 22), (1.55, 10), (2.2, 28), (2.4, 14), (3.0, 40)):
    socket_key(gain, f(t), v)
for t, v in ((22.0, 10), (24.5, 28), (25.2, 16), (26.6, 30), (28, 24)):
    socket_key(gain, f(t), v)
for t, s in ((0, 1.0), (1.5, 1.012), (3.0, 1.0)):
    body.scale = (s, 1.0 + (s - 1) * 1.5, 1)
    body.keyframe_insert("scale", frame=f(t))
visible(body, (1, f(3.85)), (f(22.0), 900))

floor_mat = bpy.data.materials.new("Floor")
floor_mat.use_nodes = True
fb = floor_mat.node_tree.nodes["Principled BSDF"]
fb.inputs["Base Color"].default_value = (0.01, 0.012, 0.018, 1)
fb.inputs["Roughness"].default_value = 0.22
floor = obj("Floor", bpy.data.meshes.new("FloorMesh"), mat=floor_mat)
floor.data.from_pydata([(-12, -12, 0), (12, -12, 0), (12, 12, 0), (-12, 12, 0)], [], [(0, 1, 2, 3)])
floor.data.materials.append(floor_mat)
visible(floor, (1, f(3.85)), (f(22.0), 900))


def area(name, loc, color, power, size=1.5, aim=CHEST):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy, ld.color, ld.size = power, color[:3], size
    o = obj(name, ld, loc)
    d = Vector(aim) - Vector(loc)
    o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    o.visible_camera = False
    return o


for o in (area("RimCyan", (-1.3, 1.6, 2.0), CYAN, 600), area("RimAmber", (1.3, 1.5, 1.7), AMBER, 450),
          area("TopBeam", (0.0, 1.2, 4.5), (0.6, 0.85, 1.0, 1), 250, 0.6)):
    visible(o, (1, f(3.85)), (f(22.0), 900))

# ---------------------------------------------------------------- cells
cell_me = sphere_mesh("Cell", 4)
nuc_me = sphere_mesh("Nucleus", 3)
cell_mats = [shell("CellA", (0.1, 0.8, 0.9, 1), 3.0, 2.2, 0.03), shell("CellB", (0.25, 0.55, 1.0, 1), 3.0, 2.2, 0.03)]
nuc_mat = shell("CellNuc", AMBER, 4.0, 1.4, 0.15)
cell_me.materials.append(cell_mats[0])
nuc_me.materials.append(nuc_mat)
cells = []
for i in range(90):
    y = rng.uniform(CELLS_Y - 8, CELLS_Y + 7)
    ang = rng.uniform(0, math.tau)
    rad = rng.uniform(1.0, 4.5)
    r = rng.uniform(0.45, 0.95)
    rad = max(rad, r + 0.55)
    loc = (math.cos(ang) * rad, y, CHEST.z + math.sin(ang) * rad)
    c = obj(f"Cell{i}", cell_me, loc, (r, r * rng.uniform(0.85, 1.1), r * rng.uniform(0.8, 1.05)))
    c.material_slots[0].link = "OBJECT"
    c.material_slots[0].material = cell_mats[i % 2]
    n = obj(f"CellNucleus{i}", nuc_me, (loc[0] + rng.uniform(-0.15, 0.15) * r, loc[1], loc[2] + rng.uniform(-0.15, 0.15) * r), r * 0.32)
    cells += [c, n]
big = obj("BigCell", cell_me, (0, CELLS_Y + 8.5, CHEST.z), (2.6, 2.4, 2.4))
big.material_slots[0].link = "OBJECT"
big.material_slots[0].material = cell_mats[0]
cells.append(big)
for c in cells:
    visible(c, (f(3.2), f(6.4)))

# ---------------------------------------------------------------- atoms
proton = emission("Proton", AMBER, 7.0)
neutron_m = bpy.data.materials.new("Neutron")
neutron_m.use_nodes = True
nb = neutron_m.node_tree.nodes["Principled BSDF"]
nb.inputs["Base Color"].default_value = (0.55, 0.4, 0.3, 1)
nb.inputs["Emission Color"].default_value = (1.0, 0.6, 0.3, 1)
nb.inputs["Emission Strength"].default_value = 1.2
ball_me = sphere_mesh("Nucleon", 2)
cloud_me = sphere_mesh("Cloud", 4)
dot_mat = emission("Electron", (0.6, 0.95, 1.0, 1), 20.0)
ball_me.materials.append(proton)
spin = bpy.data.actions.new("Spin")
fc = spin.fcurves.new("rotation_euler", index=2)
fc.keyframe_points.insert(0, 0).interpolation = "LINEAR"
fc.keyframe_points.insert(840, math.tau * 6).interpolation = "LINEAR"
fc1 = spin.fcurves.new("rotation_euler", index=0)
fc1.keyframe_points.insert(0, 0).interpolation = "LINEAR"
fc1.keyframe_points.insert(840, math.tau * 2.3).interpolation = "LINEAR"


def atom(name, loc, r=0.42, detail=True, cloud_mat=None):
    root = obj(name, None, loc)
    root.empty_display_size = r
    parts = []
    nuc_pos = [(0, 0, 0)] + [tuple(rng.uniform(-1, 1) for _ in range(3)) for _ in range(9 if detail else 3)]
    for k, p in enumerate(nuc_pos):
        v = Vector(p)
        v = v.normalized() * 0.075 * r / 0.42 if v.length else v
        b = obj(f"{name}_n{k}", ball_me, v, 0.05 * r / 0.42)
        b.material_slots[0].link = "OBJECT"
        b.material_slots[0].material = proton if k % 2 == 0 else neutron_m
        b.parent = root
        parts.append(b)
    cloud = obj(f"{name}_cloud", None, (0, 0, 0))
    cloud.parent = root
    parts.append(cloud)
    for k, (s, m) in enumerate(((1.0, cloud_mat or cloud_mats[0]), (0.62, cloud_mats[1])) if detail else ((1.0, cloud_mat or cloud_mats[0]),)):
        sh = obj(f"{name}_shell{k}", cloud_me, (0, 0, 0), r * s)
        sh.material_slots[0].link = "OBJECT"
        sh.material_slots[0].material = m
        sh.parent = cloud
        parts.append(sh)
    if detail:
        spinner = obj(f"{name}_spin", None, (0, 0, 0))
        spinner.parent = cloud
        spinner.rotation_euler = (rng.uniform(0, 3), rng.uniform(0, 3), 0)
        spinner.animation_data_create().action = spin
        for k in range(6):
            a = math.tau * k / 6
            d = obj(f"{name}_e{k}", ball_me, (math.cos(a) * r * 0.8, math.sin(a) * r * 0.8, rng.uniform(-0.3, 0.3) * r), 0.018 * r / 0.42)
            d.material_slots[0].link = "OBJECT"
            d.material_slots[0].material = dot_mat
            d.parent = spinner
            parts.append(d)
        parts.append(spinner)
    return root, cloud, parts


cloud_mats = [shell("CloudOuter", CYAN, 2.2, 1.6, 0.04), shell("CloudInner", (0.3, 0.6, 1.0, 1), 1.4, 1.2, 0.02)]
cloud_me.materials.append(cloud_mats[0])
lattice = []
for iy in range(10):
    for ix, x in enumerate((-1.8, -0.6, 0.6, 1.8)):
        for iz, dz in enumerate((-1.8, -0.6, 0.6, 1.8)):
            if abs(x) < 1 and abs(dz) < 1 and iy > 6:
                continue
            root, _, parts = atom(f"L{iy}_{ix}_{iz}", (x, LATTICE_Y + iy * 1.25, CHEST.z + dz), 0.4, detail=False)
            lattice += [root] + parts
for o in lattice:
    if o.type != "EMPTY":
        visible(o, (f(4.4), f(7.4)))

pair_cloud = [shell("PairCloudA", CYAN, 2.6, 1.5, 0.05), shell("PairCloudB", CYAN, 2.6, 1.5, 0.05)]
A, A_cloud, A_parts = atom("AtomA", (-0.72, PAIR_Y, CHEST.z), 0.62, cloud_mat=pair_cloud[0])
B, B_cloud, B_parts = atom("AtomB", (2.4, PAIR_Y, CHEST.z), 0.62, cloud_mat=pair_cloud[1])
for o in A_parts + B_parts:
    if o.type != "EMPTY":
        visible(o, (f(5.6), f(15.2)))
# B approaches, the clouds squash and push back; nothing is released.
for t, x in ((5.6, 2.6), (7.0, 2.3), (9.0, 0.62), (9.35, 0.6), (10.6, 1.9), (12.0, 2.2)):
    B.location.x = x
    B.keyframe_insert("location", index=0, frame=f(t))
for cl, sgn in ((A_cloud, 1), (B_cloud, -1)):
    for t, sx in ((7.0, 1.0), (8.4, 1.0), (9.15, 0.78), (9.6, 0.8), (10.4, 1.06), (11.0, 1.0)):
        cl.scale = (sx, 1 / math.sqrt(sx), 1 / math.sqrt(sx))
        cl.keyframe_insert("scale", frame=f(t))
for m in pair_cloud:
    s = m.node_tree.nodes["Emission"].inputs["Strength"]
    for t, v in ((7.0, 2.6), (8.6, 3.0), (9.2, 9.0), (10.2, 4.0), (12.0, 2.6), (13.0, 0.6), (15.0, 0.0)):
        socket_key(s, f(t), v)
field_me = sphere_mesh("Field", 4)
field_mat = shell("Field", (0.4, 0.9, 1.0, 1), 0.0, 0.8, 0.0)
field = obj("Field", field_me, (-0.06, PAIR_Y, CHEST.z), (0.05, 0.55, 0.55))
field.data.materials.clear(); field.data.materials.append(field_mat)
fs = field_mat.node_tree.nodes["Emission"].inputs["Strength"]
for t, v in ((8.6, 0.0), (9.2, 12.0), (9.7, 6.0), (10.6, 0.0)):
    socket_key(fs, f(t), v)
for t, sx in ((8.6, 0.3), (9.2, 1.0), (10.4, 1.4)):
    field.scale = (0.05, 0.55 * sx, 0.55 * sx)
    field.keyframe_insert("scale", frame=f(t))
visible(field, (f(8.4), f(10.8)))
for name, loc, col in (("PairKeyA", (-2.0, PAIR_Y - 1.5, 2.6), CYAN), ("PairKeyB", (2.4, PAIR_Y - 1.0, 0.2), (0.4, 0.5, 1.0, 1))):
    ld = bpy.data.lights.new(name, "POINT"); ld.energy = 120; ld.color = col[:3]; ld.shadow_soft_size = 0.5
    visible(obj(name, ld, loc), (f(5.6), f(15.2)))

# ---------------------------------------------------------------- E = mc²
font = bpy.data.fonts.load(os.path.join(HERE, "..", "..", "assets", "fonts", "Inter-Bold.ttf"))
td = bpy.data.curves.new("Emc2", "FONT")
td.body = "E = mc\u00b2"
td.font = font
td.align_x, td.align_y = "CENTER", "CENTER"
td.size = 0.4
td.extrude = 0.08
td.bevel_depth = 0.012
text = obj("Emc2", td, (0, TEXT_Y, CHEST.z), 1.0)
text.rotation_euler = (math.radians(90), 0, 0)
text_mat = bpy.data.materials.new("TextMat")
text_mat.use_nodes = True
tb = text_mat.node_tree.nodes["Principled BSDF"]
tb.inputs["Base Color"].default_value = (0.2, 0.12, 0.05, 1)
tb.inputs["Metallic"].default_value = 0.8
tb.inputs["Roughness"].default_value = 0.25
tb.inputs["Emission Color"].default_value = AMBER
td.materials.append(text_mat)
ts = tb.inputs["Emission Strength"]
for t, v in ((12.0, 0.0), (12.6, 0.0), (12.7, 3.0), (12.8, 0.3), (13.2, 1.0), (13.3, 0.2), (13.5, 2.0), (14.6, 4.0), (14.93, 30.0), (15.1, 0.0)):
    socket_key(ts, f(t), v)
visible(text, (f(12.0), f(15.1)))
ld = bpy.data.lights.new("TextSpot", "SPOT"); ld.energy = 0; ld.color = AMBER[:3]; ld.spot_size = math.radians(35)
spot = obj("TextSpot", ld, (0, TEXT_Y - 0.5, CHEST.z + 3.5))
spot.rotation_euler = (math.radians(8), 0, 0)
for t, v in ((12.0, 0), (12.7, 400), (12.8, 50), (13.3, 300), (14.6, 800), (15.0, 0)):
    ld.energy = v
    ld.keyframe_insert("energy", frame=f(t))

# ---------------------------------------------------------------- 15 s drop: abstract energy waves
waves = []
burst = bpy.data.lights.new("Burst", "POINT"); burst.color = (1.0, 0.75, 0.45); burst.shadow_soft_size = 1.0
burst_o = obj("Burst", burst, (0, TEXT_Y, CHEST.z))
for t, v in ((14.9, 0), (15.0, 400), (15.6, 40), (18.0, 20), (20.5, 40), (21.9, 250), (22.0, 0)):
    burst.energy = v
    burst.keyframe_insert("energy", frame=f(t))
waves.append(burst_o)
for k in range(12):
    t0 = 15.0 + k * 0.58
    bpy.ops.mesh.primitive_torus_add(major_radius=1.0, minor_radius=0.025 if k % 3 else 0.05, major_segments=128, minor_segments=12)
    ring = bpy.context.active_object
    ring.name = f"Wave{k}"
    ring.location = (0, TEXT_Y + rng.uniform(-0.3, 0.3), CHEST.z)
    ring.rotation_euler = (math.radians(90 + rng.uniform(-25, 25)), math.radians(rng.uniform(-25, 25)), 0)
    m = emission(f"WaveMat{k}", CYAN if k % 2 else AMBER, 0.0)
    ring.data.materials.append(m)
    s = m.node_tree.nodes["Emission"].inputs["Strength"]
    socket_key(s, f(t0) - 1, 0.0)
    socket_key(s, f(t0), 60.0)
    socket_key(s, f(t0 + 1.6), 0.0)
    ring.scale = (0.1,) * 3
    ring.keyframe_insert("scale", frame=f(t0))
    ring.scale = (7.0,) * 3
    ring.keyframe_insert("scale", frame=f(t0 + 1.6))
    for c in ring.animation_data.action.fcurves:
        if c.data_path == "scale":
            for kp in c.keyframe_points:
                kp.interpolation = "EXPO"
                kp.easing = "EASE_OUT"
    visible(ring, (f(t0), f(t0 + 1.6)))
    waves.append(ring)
core_m = emission("Core", AMBER, 0.0)
core = obj("Core", sphere_mesh("CoreMesh", 4), (0, TEXT_Y, CHEST.z), 0.25)
core.data.materials.append(core_m)
cd = core.modifiers.new("Disp", "DISPLACE")
cd.texture = bpy.data.textures.new("CoreTex", "CLOUDS"); cd.texture.noise_scale = 0.3; cd.strength = 0.35
cs = core_m.node_tree.nodes["Emission"].inputs["Strength"]
for t, v in ((14.95, 0.0), (15.0, 80.0), (15.5, 12.0), (17.9, 30.0), (18.3, 10.0), (20.4, 30.0), (20.8, 10.0), (21.9, 40.0)):
    socket_key(cs, f(t), v)
for t, r in ((15.0, 0.6), (15.5, 0.3), (17.9, 0.45), (18.4, 0.28), (20.4, 0.45), (20.9, 0.28), (21.95, 0.1)):
    core.scale = (r,) * 3
    core.keyframe_insert("scale", frame=f(t))
core.rotation_mode = "XYZ"
core.keyframe_insert("rotation_euler", frame=f(15.0))
core.rotation_euler = (2.0, 1.2, 3.5)
core.keyframe_insert("rotation_euler", frame=f(22.0))
visible(core, (f(15.0), f(21.95)))
waves.append(core)
for k in range(12):  # three beats, each a burst of four rings flung out on different planes
    t0 = (15.0, 17.9, 20.4)[k // 4]
    bpy.ops.mesh.primitive_torus_add(major_radius=1.0, minor_radius=0.012, major_segments=128, minor_segments=8)
    ring = bpy.context.active_object
    ring.name = f"Pulse{k}"
    ring.location = (0, TEXT_Y, CHEST.z)
    ring.rotation_euler = (rng.uniform(0, math.pi), rng.uniform(0, math.pi), 0)
    m = emission(f"PulseMat{k}", AMBER if k % 2 else CYAN, 0.0)
    ring.data.materials.append(m)
    s_ = m.node_tree.nodes["Emission"].inputs["Strength"]
    for t, v in ((t0, 0.0), (t0 + 0.05, 45.0), (t0 + 1.3, 0.0)):
        socket_key(s_, f(t), v)
    for t, r in ((t0, 0.3), (t0 + 1.3, rng.uniform(4.0, 6.0))):
        ring.scale = (r,) * 3
        ring.keyframe_insert("scale", frame=f(t))
    for c in ring.animation_data.action.fcurves:
        if c.data_path == "scale":
            for kp in c.keyframe_points:
                kp.interpolation = "EXPO"; kp.easing = "EASE_OUT"
    visible(ring, (f(t0), f(t0 + 1.3)))
    waves.append(ring)
spark_mats = [emission("SparkA", AMBER, 40.0), emission("SparkC", CYAN, 40.0)]
for k in range(140):
    t0 = (15.0, 17.9, 20.4)[k % 3]
    d = Vector((rng.gauss(0, 1), rng.gauss(0, 0.6), rng.gauss(0, 1))).normalized()
    sp = obj(f"Spark{k}", ball_me, (0, TEXT_Y, CHEST.z), (0.012, 0.012, 0.012))
    sp.material_slots[0].link = "OBJECT"
    sp.material_slots[0].material = spark_mats[k % 2]
    sp.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    sp.scale = (0.012, 0.012, 0.16)
    sp.keyframe_insert("location", frame=f(t0))
    sp.location = Vector(sp.location) + d * rng.uniform(4, 9)
    sp.keyframe_insert("location", frame=f(t0 + 1.4))
    for c in sp.animation_data.action.fcurves:
        for kp in c.keyframe_points:
            kp.interpolation = "EXPO"; kp.easing = "EASE_OUT"
    visible(sp, (f(t0), f(t0 + 1.4)))
    waves.append(sp)
for o in waves:
    if o.type == "MESH":
        o.visible_volume_scatter = False  # emissive energy shapes must not flood the haze

# ---------------------------------------------------------------- camera (speed ramps + shake)
cam_d = bpy.data.cameras.new("Cam")
cam_d.lens = 30
cam_d.sensor_fit = "VERTICAL"
cam_d.sensor_height = 36
cam_d.clip_start = 0.02
cam_d.dof.use_dof = True
cam = obj("Cam", cam_d)
sc.camera = cam
target = obj("Target", None, CHEST)
cam_d.dof.focus_object = target
con = cam.constraints.new("TRACK_TO")
con.target = target
con.track_axis, con.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"
CAM = [  # (sec, camera xyz, target xyz, f-stop, interp-out)
    (0.0, (0.7, -4.4, 0.8), (0, 0, 1.1), 4.0, "BEZIER"),
    (3.0, (0.25, -3.1, 1.15), (0, 0, 1.24), 4.0, "BEZIER"),
    (3.9, (0.0, -0.6, 1.25), (0, 3, 1.25), 2.8, "BEZIER"),
    (5.3, (0.0, CELLS_Y + 6.0, 1.25), (0, CELLS_Y + 12, 1.25), 2.0, "BEZIER"),
    (6.4, (0.05, LATTICE_Y + 2.0, 1.3), (0, LATTICE_Y + 8, 1.25), 2.0, "BEZIER"),
    (7.0, (0.4, PAIR_Y - 3.6, 1.6), (0.3, PAIR_Y, 1.25), 2.8, "BEZIER"),
    (9.2, (-0.1, PAIR_Y - 2.7, 1.5), (-0.05, PAIR_Y, 1.25), 2.8, "BEZIER"),
    (11.97, (0.35, PAIR_Y - 3.3, 1.45), (0.3, PAIR_Y, 1.25), 2.8, "BEZIER"),  # last frame before the 12 s cut
    (12.01, (-0.5, TEXT_Y - 4.2, 1.15), (0, TEXT_Y, 1.25), 2.0, "BEZIER"),
    (14.95, (0.0, TEXT_Y - 2.9, 1.28), (0, TEXT_Y, 1.25), 2.0, "BEZIER"),
    (15.6, (0.0, TEXT_Y - 6.5, 1.25), (0, TEXT_Y, 1.25), 5.6, "BEZIER"),
    (21.98, (0.4, TEXT_Y - 8.0, 1.6), (0, TEXT_Y, 1.25), 5.6, "CONSTANT"),
    (22.0, (0.0, -0.42, 1.25), (0, 0, 1.24), 2.2, "BEZIER"),
    (24.0, (0.2, -2.6, 1.15), (0, 0, 1.15), 3.2, "BEZIER"),
    (28.0, (0.75, -5.6, 0.95), (0, 0, 1.0), 4.0, "BEZIER"),
]
for sec, cl, tl, fst, ip in CAM:
    fr = f(sec)
    cam.location, target.location = cl, tl
    cam_d.dof.aperture_fstop = fst
    cam.keyframe_insert("location", frame=fr)
    target.keyframe_insert("location", frame=fr)
    cam_d.dof.keyframe_insert("aperture_fstop", frame=fr)
for o in (cam, target):
    for c in o.animation_data.action.fcurves:
        for kp in c.keyframe_points:
            match = [row for row in CAM if f(row[0]) == int(kp.co.x)]
            kp.interpolation = match[0][4] if match else "BEZIER"
        # hard cuts: freeze the frame before a jump so motion blur does not smear across it
for cut in (12.0, 22.0):
    for o in (cam, target):
        for c in o.animation_data.action.fcurves:
            for kp in c.keyframe_points:
                if int(kp.co.x) == f(cut) - 1 or int(kp.co.x) == f(cut - 0.02):
                    kp.interpolation = "CONSTANT"
for c in cam.animation_data.action.fcurves:
    if c.data_path == "location":
        nz = c.modifiers.new("NOISE")
        nz.scale, nz.strength = 2.0, 0.22
        nz.use_restricted_range = True
        nz.frame_start, nz.frame_end = f(15.0), f(16.4)
        nz.blend_in, nz.blend_out = 1, 30
        nz2 = c.modifiers.new("NOISE")
        nz2.scale, nz2.strength = 3.0, 0.08
        nz2.use_restricted_range = True
        nz2.frame_start, nz2.frame_end = f(17.8), f(21.95)
        nz2.blend_in, nz2.blend_out = 2, 6

bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, "energy_inside_you.blend"), check_existing=False)
if opt["render"] == "1":
    bpy.ops.render.render(animation=True)
