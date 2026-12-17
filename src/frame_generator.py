"""Modular desk-frame kit for LuminaMaps (Desk Block), built from the shop's
own V2 frame design.

The kit is three prints that slot together without tools:

1. **City tile** (from ``mesh_generator``): 125 x 175 mm, 8 mm base. It
   drops into the frame's pocket and sits flush with the frame top.
2. **Frame base** (``assets/frame/desk_base_blank.stl``): a 150.4 x 200.4 x
   14.35 mm tray. Its front edge is a 63.4 degree chamfer that carries the
   city name, engraved (as in the original "Seattle" design) or raised. The
   back wall has a 50.8 x 8.9 mm slot with three square locating pins for
   the arm.
3. **Light arm** (``assets/frame/desk_light_arm.stl``): an L-shaped bracket
   whose post slides into that slot (0.3 mm clearance per side) over the
   pins, with a 69.85 mm disc over the map centre for an LED puck light.

The base asset is the original design with its "Seattle" engraving filled
back to a clean chamfer, so each order's name is engraved fresh at the same
depth, letter height and position. The arm is used exactly as designed; it
is exported flipped onto the flat top of its disc so it prints with no
supports. All STLs are watertight (manifold boolean engine).

Coordinates (assembled pose, as the design files are modelled): the tile is
centred at X=0, Y=0; -Y is the front (name side) and +Y the back (arm side).
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from functools import lru_cache, reduce
from pathlib import Path

import numpy as np
import trimesh
from shapely import affinity
from shapely.geometry import Polygon

ASSET_DIR = Path(__file__).parent / "assets" / "frame"
BASE_ASSET = ASSET_DIR / "desk_base_blank.stl"
ARM_ASSET = ASSET_DIR / "desk_light_arm.stl"

# PLA density for the gram estimates shown in the UI / business plan.
PLA_G_PER_CM3 = 1.24

# --- Geometry of the V2 design (measured from the design files) -------------
DESIGN_MAP_MM = (125.0, 175.0)     # tile pocket, X x Y
POCKET_FLOOR_Z = 6.35              # pocket floor; 8 mm tile base sits flush with the top
FRAME_TOP_Z = 14.35
# Front chamfer in the (Y, Z) plane: bottom edge -> top edge (then a fillet).
CHAMFER_A = (-100.2, 1.65)
CHAMFER_B = (-94.67, 12.71)
# Original "Seattle" lettering: centre along the slope, letter-box height,
# engraving depth.
LABEL_CENTER_S = 6.82              # mm from the chamfer's bottom edge, along the slope
LABEL_HEIGHT = 10.4                # letter-box height along the slope
LABEL_DEPTH = 1.2                  # engraving depth (or raised height)
LABEL_MAX_W = 128.0                # keep clear of the rounded corners
LIGHT_DISC_D = 69.85               # light disc on the arm
LIGHT_DISC_BOTTOM_Z = 115.0        # underside of the disc (assembled pose)

LABEL_FONTS = {
    "Bold": {"weight": "bold", "style": "normal"},
    "Bold italic": {"weight": "bold", "style": "oblique"},
    "Regular": {"weight": "normal", "style": "normal"},
}


@dataclass
class FrameSpec:
    label: str = "Seattle"
    label_font: str = "Bold"
    label_raised: bool = False        # engraved (as designed) or raised
    label_depth: float = LABEL_DEPTH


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


def fits_tile(tile_w_mm: float, tile_h_mm: float) -> bool:
    """The V2 frame is made for the Desk Block tile only."""
    return (abs(tile_w_mm - DESIGN_MAP_MM[0]) < 0.5 and abs(tile_h_mm - DESIGN_MAP_MM[1]) < 0.5)


# ---------------------------------------------------------------------------
# Assets
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _load_asset(path: str) -> trimesh.Trimesh:
    m = trimesh.load(path, force="mesh")
    if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
        raise RuntimeError(f"Frame design file is missing or empty: {path}")
    return m


def _asset(path: Path) -> trimesh.Trimesh:
    return _load_asset(str(path)).copy()


# ---------------------------------------------------------------------------
# Small helpers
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
    rot = np.eye(4)
    rot[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]   # local (x,y,z) -> world (y,z,x)
    m.apply_transform(rot)
    m.apply_translation((x0, 0, 0))
    return m


# ---------------------------------------------------------------------------
# Text -> polygons (matplotlib's bundled DejaVu Sans, no system fonts needed)
# ---------------------------------------------------------------------------
def text_polygons(text: str, font: str = "Bold"):
    """Return a shapely (Multi)Polygon outline of ``text`` (arbitrary units)."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    style = LABEL_FONTS.get(font, LABEL_FONTS["Bold"])
    prop = FontProperties(family="DejaVu Sans", **style)
    path = TextPath((0, 0), text, size=10.0, prop=prop)
    polys = []
    for r in path.to_polygons(closed_only=True):
        if len(r) < 3:
            continue
        p = Polygon(r)
        if not p.is_valid:
            p = p.buffer(0)
        if not p.is_empty and p.area > 1e-6:
            polys.append(p)
    if not polys:
        return None
    # Even-odd fill: XOR of all contours gives letters with their counters cut out.
    return reduce(lambda a, b: a.symmetric_difference(b), polys).buffer(0)


def _label_mesh(spec: FrameSpec, embed: float = 0.6) -> trimesh.Trimesh | None:
    """Letters extruded normal to the front chamfer, centred where the design
    places its name. Raised: spans [-embed, +depth] about the face (unioned);
    engraved: spans [-depth, +embed] (subtracted)."""
    text = (spec.label or "").strip()
    if not text:
        return None
    geom = text_polygons(text, spec.label_font)
    if geom is None or geom.is_empty:
        return None

    a = np.array(CHAMFER_A)
    b = np.array(CHAMFER_B)
    slope = b - a
    slope_len = float(np.linalg.norm(slope))
    v2 = slope / slope_len                                  # up the slope (Y, Z)
    v = np.array([0.0, v2[0], v2[1]])
    n = np.cross([1.0, 0.0, 0.0], v)                        # out of the face
    centre2 = a + v2 * LABEL_CENTER_S
    centre = np.array([0.0, centre2[0], centre2[1]])

    minx, miny, maxx, maxy = geom.bounds
    s = min(LABEL_HEIGHT / (maxy - miny), LABEL_MAX_W / (maxx - minx))
    geom = affinity.translate(geom, -(minx + maxx) / 2, -(miny + maxy) / 2)
    geom = affinity.scale(geom, s, s, origin=(0, 0))
    geom = geom.buffer(-0.15).buffer(0.15)                  # drop unprintable slivers

    depth = spec.label_depth
    z0, z1 = (-embed, depth) if spec.label_raised else (-depth, embed)
    parts = []
    for p in (list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]):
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
def _frame_base(spec: FrameSpec) -> trimesh.Trimesh:
    base = _asset(BASE_ASSET)
    letters = _label_mesh(spec)
    if letters is not None:
        base = _bool("union" if spec.label_raised else "difference", [base, letters])
    return base


def build_frame_kit(spec: FrameSpec) -> list[FramePart]:
    """Return [frame base, light arm] as print-ready parts."""
    base_asm = _frame_base(spec)
    base = base_asm.copy()
    base.apply_translation((0, 0, -base.bounds[0][2]))

    arm_asm = _asset(ARM_ASSET)
    # Print pose: flip upside-down onto the flat top of the light disc; the
    # gusset, post and pin holes then all grow upward (no supports).
    arm = arm_asm.copy()
    arm.apply_transform(trimesh.transformations.rotation_matrix(math.pi, (1, 0, 0)))
    lo, hi = arm.bounds
    arm.apply_translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))

    style = "raised" if spec.label_raised else "engraved"
    label = f'"{spec.label.strip()}" {style}' if spec.label.strip() else "no name"
    return [
        FramePart(
            name="Frame base", filename_suffix="frame_base", mesh=base,
            note=f"Print upright, no supports. Front chamfer: {label}.",
            assembled=base_asm,
        ),
        FramePart(
            name="Light arm", filename_suffix="light_arm", mesh=arm,
            note="Exported upside-down on the flat top of the light disc (no supports). "
                 "The post slides into the back slot over the three pins.",
            assembled=arm_asm,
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

    def draw(m, rgb, max_edge=8.0):
        # Collected into ONE Poly3DCollection so faces depth-sort across parts;
        # big faces are subdivided so the painter's sort stays correct.
        if m is None or len(m.faces) == 0:
            return
        if len(m.faces) < 60000:
            vtx, fcs = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=max_edge)
            m = trimesh.Trimesh(vtx, fcs, process=False)
        shade = 0.45 + 0.55 * np.clip(m.face_normals @ light, 0, 1)
        tris.append(m.triangles)
        cols.append(np.clip(np.outer(shade, rgb), 0, 1))

    for p in parts:
        draw(p.assembled, np.array([0.22, 0.22, 0.24]))
    if tile is not None and len(tile.faces):
        t = tile.copy()
        if len(t.faces) > 60000:
            lo, hi = t.bounds   # keep the preview snappy: tile as its outline block
            t = _box(lo[0], hi[0], lo[1], hi[1], 0, 10.0)
        t.apply_translation((0, 0, POCKET_FLOOR_Z))
        draw(t, np.array([0.95, 0.95, 0.93]))
    puck = _cyl(LIGHT_DISC_D / 2 - 5, LIGHT_DISC_BOTTOM_Z - 12, LIGHT_DISC_BOTTOM_Z, sections=48)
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
