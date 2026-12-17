"""Modular desk-frame kit for LuminaMaps (two printable parts).

The Desk Block ships as three prints that slot together without tools:

1. **City tile** (from ``mesh_generator``) — drops into the frame's pocket.
2. **Frame base** — a tray that holds the tile. Its front edge is chamfered
   into a sloped name-plate carrying the city name (raised or engraved), and
   its thick back wall hides a socket for the light arm.
3. **Light arm** — a post with a cantilevered cup on top that holds a round
   LED puck light over the map. A tenon at the bottom of the post plugs into
   the base's socket, so the kit packs flat for cheaper, safer shipping.

Both parts are exported **print-ready**: flat on Z=0 in an orientation that
needs no supports (the arm is exported upside-down, standing on the flat top
of its light cup). Everything is built from boolean-safe solids (manifold
engine), so the STLs are watertight.

Coordinate convention while building (assembled pose): the map tile is
centred at X=0, Y=0; -Y is the *front* (viewer side, where the name sits),
+Y is the back (where the arm stands).
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from functools import reduce

import numpy as np
import trimesh
from shapely import affinity
from shapely.geometry import Polygon, box

# PLA density for the gram estimates shown in the UI / business plan.
PLA_G_PER_CM3 = 1.24

LABEL_FONTS = {
    "Bold italic": {"weight": "bold", "style": "oblique"},
    "Bold": {"weight": "bold", "style": "normal"},
    "Regular": {"weight": "normal", "style": "normal"},
}


@dataclass
class FrameSpec:
    """All dimensions in millimetres."""

    map_w: float = 125.0              # tile X size
    map_l: float = 175.0              # tile Y size
    map_base_mm: float = 8.0          # tile base-plate thickness
    label: str = "San Francisco"
    label_font: str = "Bold italic"
    label_raised: bool = True         # raised letters (True) or engraved (False)
    label_depth: float = 1.0          # letter height above / depth into the chamfer
    # --- base tray ---
    fit_clearance: float = 0.4        # gap per side between tile and pocket
    floor: float = 3.0                # pocket floor thickness
    lip: float = 1.0                  # frame top sits this far above the tile's base top
    side_wall: float = 10.0
    back_wall: float = 22.0
    front_wall: float = 26.0          # deep front band = room for the chamfered name-plate
    chamfer_flat: float = 3.0         # flat strip kept between pocket and chamfer
    front_face_h: float = 3.0         # vertical front face left under the chamfer
    corner_r: float = 3.0
    push_hole_d: float = 25.0         # through-hole under the tile to push it out (0 = none)
    # --- light arm ---
    light_d: float = 70.0             # LED puck light diameter
    light_height: float = 130.0       # top of the arm above the frame top
    light_reach: float = 0.0          # extra forward reach of the cup beyond touching the post
    post_w: float = 36.0
    post_d: float = 14.0
    arm_t: float = 6.0                # thickness of the cup's top plate / arm
    cup_wall: float = 2.4
    cup_depth: float = 12.0           # how far the cup wall hangs below the arm plate
    cable_hole_d: float = 6.0         # hole through the cup top for a USB lead (0 = none)
    # --- tenon / socket joint ---
    tenon_shoulder: float = 3.0       # post shoulder that rests on the frame top
    joint_clearance: float = 0.2      # per side, tenon vs socket
    socket_floor: float = 2.0         # material left under the socket

    @property
    def pocket_w(self) -> float:
        return self.map_w + 2 * self.fit_clearance

    @property
    def pocket_l(self) -> float:
        return self.map_l + 2 * self.fit_clearance

    @property
    def frame_h(self) -> float:
        return self.floor + self.map_base_mm + self.lip

    @property
    def outer_w(self) -> float:
        return self.pocket_w + 2 * self.side_wall

    @property
    def y_front(self) -> float:
        return -self.pocket_l / 2 - self.front_wall

    @property
    def y_back(self) -> float:
        return self.pocket_l / 2 + self.back_wall

    @property
    def post_y(self) -> float:
        """Post centre: middle of the back wall."""
        return self.pocket_l / 2 + self.back_wall / 2

    @property
    def socket_size(self) -> tuple[float, float]:
        return (self.post_w - 2 * self.tenon_shoulder,
                self.post_d - 2 * self.tenon_shoulder)

    @property
    def socket_depth(self) -> float:
        return self.frame_h - self.socket_floor


@dataclass
class FramePart:
    name: str
    filename_suffix: str
    mesh: trimesh.Trimesh
    note: str = ""
    assembled: trimesh.Trimesh | None = field(default=None, repr=False)

    @property
    def dims_mm(self) -> tuple[float, float, float]:
        e = self.mesh.extents
        return (float(e[0]), float(e[1]), float(e[2]))

    @property
    def volume_cm3(self) -> float:
        return abs(float(self.mesh.volume)) / 1000.0

    @property
    def grams(self) -> float:
        """Solid-volume PLA mass (a slicer at 15-20% infill uses roughly half)."""
        return self.volume_cm3 * PLA_G_PER_CM3

    @property
    def watertight(self) -> bool:
        return bool(self.mesh.is_watertight)

    @property
    def triangles(self) -> int:
        return len(self.mesh.faces)

    def to_stl_bytes(self) -> bytes:
        return self.mesh.export(file_type="stl")


# ---------------------------------------------------------------------------
# Primitive helpers
# ---------------------------------------------------------------------------
def _bool(op: str, meshes: list[trimesh.Trimesh]) -> trimesh.Trimesh:
    fn = {"union": trimesh.boolean.union, "difference": trimesh.boolean.difference}[op]
    return fn(meshes, engine="manifold")


def _box(x0, x1, y0, y1, z0, z1) -> trimesh.Trimesh:
    b = trimesh.creation.box(extents=(x1 - x0, y1 - y0, z1 - z0))
    b.apply_translation(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    return b


def _cyl(r, z0, z1, x=0.0, y=0.0, sections=96) -> trimesh.Trimesh:
    c = trimesh.creation.cylinder(radius=r, height=z1 - z0, sections=sections)
    c.apply_translation((x, y, (z0 + z1) / 2))
    return c


def _prism_x(profile_yz: Polygon, x0: float, x1: float) -> trimesh.Trimesh:
    """Extrude a polygon drawn in the (Y, Z) plane along X from x0 to x1."""
    m = trimesh.creation.extrude_polygon(profile_yz, height=x1 - x0)
    # local (x, y, z) -> world (y, z, x): a cyclic permutation (det +1).
    rot = np.eye(4)
    rot[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    m.apply_transform(rot)
    m.apply_translation((x0, 0, 0))
    return m


def _hull_tenon(w, d, z_top, z_bot, chamfer=0.8) -> trimesh.Trimesh:
    """Rectangular peg with a chamfered tip so it finds the socket easily."""
    pts = []
    for (hw, hd, z) in ((w / 2, d / 2, z_top),
                        (w / 2, d / 2, z_bot + chamfer),
                        (w / 2 - chamfer, d / 2 - chamfer, z_bot)):
        for sx in (-1, 1):
            for sy in (-1, 1):
                pts.append((sx * hw, sy * hd, z))
    return trimesh.convex.convex_hull(np.array(pts))


# ---------------------------------------------------------------------------
# Text -> polygons (matplotlib's bundled DejaVu Sans, no system fonts needed)
# ---------------------------------------------------------------------------
def text_polygons(text: str, font: str = "Bold italic"):
    """Return a shapely (Multi)Polygon outline of ``text`` (1 unit = font size)."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    style = LABEL_FONTS.get(font, LABEL_FONTS["Bold"])
    prop = FontProperties(family="DejaVu Sans", **style)
    path = TextPath((0, 0), text, size=10.0, prop=prop)
    rings = [r for r in path.to_polygons(closed_only=True) if len(r) >= 3]
    polys = []
    for r in rings:
        p = Polygon(r)
        if not p.is_valid:
            p = p.buffer(0)
        if not p.is_empty and p.area > 1e-6:
            polys.append(p)
    if not polys:
        return None
    # Even-odd fill: XOR of all contours gives letters with their counters cut out.
    geom = reduce(lambda a, b: a.symmetric_difference(b), polys)
    return geom.buffer(0)


def _label_mesh(spec: FrameSpec, embed: float) -> trimesh.Trimesh | None:
    """Letters extruded normal to the chamfer face, positioned on it.

    ``embed`` is how far the solid extends *behind* the face (into the frame).
    For raised text the solid spans [-embed, +label_depth]; for engraving it
    spans [-label_depth, +embed] and is subtracted.
    """
    text = (spec.label or "").strip()
    if not text:
        return None
    geom = text_polygons(text, spec.label_font)
    if geom is None or geom.is_empty:
        return None

    a_y = -spec.pocket_l / 2 - spec.chamfer_flat
    a_z = spec.frame_h
    b_y = spec.y_front
    b_z = spec.front_face_h
    face_len = math.hypot(a_y - b_y, a_z - b_z)
    v = np.array([0.0, a_y - b_y, a_z - b_z]) / face_len     # up the slope
    n = np.cross([1.0, 0.0, 0.0], v)                         # out of the face
    centre = np.array([0.0, (a_y + b_y) / 2, (a_z + b_z) / 2])

    minx, miny, maxx, maxy = geom.bounds
    max_w = spec.outer_w - 2 * 8.0
    max_h = min(face_len - 2 * 2.5, 16.0)
    s = min(max_w / (maxx - minx), max_h / (maxy - miny))
    geom = affinity.translate(geom, -(minx + maxx) / 2, -(miny + maxy) / 2)
    geom = affinity.scale(geom, s, s, origin=(0, 0))
    # Drop slivers thinner than a nozzle would print.
    geom = geom.buffer(-0.15).buffer(0.15)

    if spec.label_raised:
        z0, z1 = -embed, spec.label_depth
    else:
        z0, z1 = -spec.label_depth, embed
    parts = []
    polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    for p in polys:
        if p.is_empty or p.area < 0.05:
            continue
        m = trimesh.creation.extrude_polygon(p, height=z1 - z0)
        m.apply_translation((0, 0, z0))
        parts.append(m)
    if not parts:
        return None
    letters = trimesh.util.concatenate(parts)
    tf = np.eye(4)
    tf[:3, 0] = [1.0, 0.0, 0.0]
    tf[:3, 1] = v
    tf[:3, 2] = n
    tf[:3, 3] = centre
    letters.apply_transform(tf)
    return letters


# ---------------------------------------------------------------------------
# Parts
# ---------------------------------------------------------------------------
def _frame_base_assembled(spec: FrameSpec) -> trimesh.Trimesh:
    H = spec.frame_h
    x_half = spec.outer_w / 2
    outline = box(-x_half, spec.y_front, x_half, spec.y_back)
    if spec.corner_r > 0:
        outline = outline.buffer(-spec.corner_r).buffer(spec.corner_r, quad_segs=8)
    body = trimesh.creation.extrude_polygon(outline, height=H)

    # Chamfered name-plate: cut away everything above the slope line from the
    # back of the flat strip (top) down to the low front face.
    a = np.array([-spec.pocket_l / 2 - spec.chamfer_flat, H])
    b = np.array([spec.y_front, spec.front_face_h])
    d = b - a
    p0, p1 = a - 0.05 * d, b + 0.3 * d
    wedge = Polygon([tuple(p0), tuple(p1), (p1[0], H + 20), (p0[0], H + 20)])
    cutters = [_prism_x(wedge, -x_half - 5, x_half + 5)]

    # Tile pocket.
    cutters.append(_box(-spec.pocket_w / 2, spec.pocket_w / 2,
                        -spec.pocket_l / 2, spec.pocket_l / 2,
                        spec.floor, H + 1))
    # Push-out hole.
    if spec.push_hole_d > 0:
        cutters.append(_cyl(spec.push_hole_d / 2, -1, spec.floor + 1))
    # Light-arm socket in the back wall.
    sw, sd = spec.socket_size
    cutters.append(_box(-sw / 2, sw / 2, spec.post_y - sd / 2, spec.post_y + sd / 2,
                        H - spec.socket_depth, H + 1))
    # Lead-in chamfer at the socket mouth (0.6 mm) so the tenon drops in.
    mouth = trimesh.convex.convex_hull(np.array([
        (sx * (sw / 2 + o), spec.post_y + sy * (sd / 2 + o), z)
        for (o, z) in ((0.0, H - 0.6), (0.6, H + 0.01), (0.6, H + 1))
        for sx in (-1, 1) for sy in (-1, 1)
    ]))
    cutters.append(mouth)

    frame = _bool("difference", [body] + cutters)

    letters = _label_mesh(spec, embed=0.6)
    if letters is not None:
        frame = _bool("union" if spec.label_raised else "difference", [frame, letters])
    return frame


def _light_arm_assembled(spec: FrameSpec) -> trimesh.Trimesh:
    """Arm in assembled pose with Z=0 at the frame top."""
    top = spec.light_height
    pw, pd, py = spec.post_w, spec.post_d, spec.post_y
    r_in = spec.light_d / 2 + 0.3
    r_out = r_in + spec.cup_wall
    # Cup centre: its rear edge overlaps the post's front face by 2 mm.
    cy = (py - pd / 2) + 2.0 - r_out - spec.light_reach

    post = _box(-pw / 2, pw / 2, py - pd / 2, py + pd / 2, 0, top)
    arm = _box(-pw / 2, pw / 2, cy, py + pd / 2, top - spec.arm_t, top)
    head = _cyl(r_out, top - spec.arm_t - spec.cup_depth, top, y=cy)
    tenon_w, tenon_d = (s - 2 * spec.joint_clearance for s in spec.socket_size)
    tenon = _hull_tenon(tenon_w, tenon_d, 0.5, -(spec.socket_depth - 0.5))
    tenon.apply_translation((0, py, 0))

    solid = _bool("union", [post, arm, head, tenon])
    cutters = [_cyl(r_in, top - spec.arm_t - spec.cup_depth - 1, top - spec.arm_t, y=cy)]
    if spec.cable_hole_d > 0:
        cutters.append(_cyl(spec.cable_hole_d / 2, top - spec.arm_t - 1, top + 1, y=cy,
                            sections=32))
    return _bool("difference", [solid] + cutters)


def build_frame_kit(spec: FrameSpec) -> list[FramePart]:
    """Return [frame base, light arm] as print-ready parts."""
    base_asm = _frame_base_assembled(spec)
    base = base_asm.copy()
    base.apply_translation((0, 0, -base.bounds[0][2]))

    arm_asm = _light_arm_assembled(spec)
    # Print pose: flip upside-down so the flat top of the light cup sits on the
    # bed; post, cup wall and tenon then all grow straight up (no supports).
    arm = arm_asm.copy()
    arm.apply_transform(trimesh.transformations.rotation_matrix(math.pi, (1, 0, 0)))
    lo, hi = arm.bounds
    arm.apply_translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))

    arm_asm_world = arm_asm.copy()
    arm_asm_world.apply_translation((0, 0, spec.frame_h))

    label = f'"{spec.label}" {"raised" if spec.label_raised else "engraved"}' \
        if spec.label.strip() else "no label"
    return [
        FramePart(
            name="Frame base", filename_suffix="frame_base", mesh=base,
            note=f"Print upright, no supports. Name-plate: {label}.",
            assembled=base_asm,
        ),
        FramePart(
            name="Light arm", filename_suffix="light_arm", mesh=arm,
            note=f"Exported upside-down (print as-is, no supports). Fits a "
                 f"{spec.light_d:g} mm puck light; tenon plugs into the base socket.",
            assembled=arm_asm_world,
        ),
    ]


def assembly_preview_png(spec: FrameSpec, parts: list[FramePart],
                         tile: trimesh.Trimesh | None = None) -> bytes:
    """Small isometric render of the assembled kit (matplotlib, no GPU)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(111, projection="3d")
    light = np.array([0.4, -0.7, 0.6])
    light /= np.linalg.norm(light)

    tris, cols = [], []

    def draw(m, rgb):
        # Collected into ONE Poly3DCollection so faces depth-sort across parts.
        if m is None or len(m.faces) == 0:
            return
        shade = 0.45 + 0.55 * np.clip(m.face_normals @ light, 0, 1)
        tris.append(m.triangles)
        cols.append(np.clip(np.outer(shade, rgb), 0, 1))

    for p in parts:
        draw(p.assembled, np.array([0.22, 0.22, 0.24]))
    if tile is not None and len(tile.faces):
        t = tile.copy()
        if len(t.faces) > 60000:
            # Keep the preview snappy: show the tile as its outline block.
            lo, hi = t.bounds
            t = _box(lo[0], hi[0], lo[1], hi[1], 0, spec.map_base_mm + 2)
        t.apply_translation((0, 0, spec.floor))
        draw(t, np.array([0.95, 0.95, 0.93]))
    # Light puck (visual only).
    r_in = spec.light_d / 2
    cy = (spec.post_y - spec.post_d / 2) + 2.0 - (r_in + 0.3 + spec.cup_wall) - spec.light_reach
    puck = _cyl(r_in, spec.frame_h + spec.light_height - spec.arm_t - spec.cup_depth - 4,
                spec.frame_h + spec.light_height - spec.arm_t, y=cy, sections=48)
    draw(puck, np.array([1.0, 0.98, 0.85]))
    ax.add_collection3d(Poly3DCollection(np.vstack(tris), facecolors=np.vstack(cols),
                                         edgecolors="none", linewidths=0))

    allb = np.vstack([p.assembled.bounds for p in parts])
    lo, hi = allb.min(axis=0), allb.max(axis=0)
    span = (hi - lo).max()
    mid = (hi + lo) / 2
    ax.set_xlim(mid[0] - span / 2, mid[0] + span / 2)
    ax.set_ylim(mid[1] - span / 2, mid[1] + span / 2)
    ax.set_zlim(0, span)
    ax.view_init(elev=22, azim=-62)
    ax.set_axis_off()
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()
