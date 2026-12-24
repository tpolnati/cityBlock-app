"""3D mesh generation + STL export for LuminaMaps (Step 2).

All ``trimesh`` work lives here. Consumes millimetre-space ``TileGeom`` objects
from ``geometry_processor`` and produces watertight, manifold-friendly STL
meshes, one per printed tile.

Construction per tile
----------------------
* Solid rectangular **base plate**: bottom flush at Z=0, top at Z=base_mm.
* **Buildings**: extruded prisms, slightly embedded into the base for a solid
  weld, rising from the base top.
* **Parks**: a thin raised pad on the base top (subtle land texture).
* **Water / roads**: carved as recessed channels into the base top via boolean
  difference (the "negative space"), with a graceful fallback if the boolean
  engine struggles on pathological geometry.
* Everything is centred at X=0, Y=0 and the bottom sits flush at Z=0.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field

import mapbox_earcut as earcut
import manifold3d
import numpy as np
import trimesh

from src import float_guard, landmark_models, roofs
from src.geometry_processor import LandmarkRecord, TileGeom
from src.terrain import TileTerrain

# Depth (mm) of carved water/road channels, capped relative to base thickness.
CARVE_MAX_MM = 1.2
# How far (mm) buildings/parks sink into the base top to guarantee a solid weld.
EMBED_MM = 0.2
# Hair-thin steps left by the weld are collapsed: two surfaces a rounding error
# apart would otherwise share edges, which slicers report as non-manifold.
SLIVER_MM = 0.002
# Half-size and corners of the bead that fuses solids touching along a bare edge.
BEAD_MM = 0.025
BEAD_CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
# Thin raised park layer thickness (mm).
PARK_MAX_MM = 0.2
# Raised-road ribbon thickness (mm).
ROAD_RAISE_MM = 0.4
# Densify draped layers to this edge length (mm) so long roads follow the terrain
# instead of jumping between sparse vertices.
DRAPE_SEGMENT_MM = 1.5
# Accurate bridge: deck clearance above what it crosses, deck thickness, spacing
# between support piers along the span, and pier column footprint (mm).
BRIDGE_CLEARANCE_MM = 2.2
BRIDGE_DECK_MM = 0.9
BRIDGE_PIER_SPACING_MM = 16.0
BRIDGE_PIER_SIZE_MM = 1.6
# Integrated print supports: no downward-facing deck span is left unsupported by
# more than this, filled with thin snippable posts (small cubes) to the surface.
SUPPORT_MAX_SPAN_MM = 8.0
SUPPORT_POST_MM = 0.9
# Bridge superstructure (rendered by OSM bridge:structure) — towers, cables, arch.
BRIDGE_TOWER_RISE_MM = 9.0       # tower height above the deck
BRIDGE_TOWER_SIZE_MM = 2.0       # tower footprint (along the deck)
BRIDGE_CABLE_R_MM = 0.5          # main suspension cable radius
BRIDGE_HANGER_R_MM = 0.3         # vertical hanger / spandrel radius
BRIDGE_ARCH_R_MM = 0.9           # arch rib radius
SUSPENSION_STRUCTURES = {"suspension", "cable_stayed", "cable-stayed", "cablestayed"}
ARCH_STRUCTURES = {"arch", "tied_arch", "tied-arch", "through_arch", "viaduct_arch"}


@dataclass
class TileMesh:
    """A finished tile mesh plus a few stats for the UI."""

    name: str
    mesh: trimesh.Trimesh
    # Human-readable note per landmark that got a detailed downloaded model.
    model_sources: list[str] = field(default_factory=list)
    anchored: int = 0                       # floating spots given a column
    floating: int = 0                       # floating spots that couldn't be fixed

    @property
    def triangles(self) -> int:
        return len(self.mesh.faces)

    @property
    def watertight(self) -> bool:
        return bool(self.mesh.is_watertight)

    @property
    def dims_mm(self) -> tuple[float, float, float]:
        ext = self.mesh.extents
        return (float(ext[0]), float(ext[1]), float(ext[2]))

    def to_stl_bytes(self) -> bytes:
        return self.mesh.export(file_type="stl")


# ---------------------------------------------------------------------------
# Polygon -> mesh helpers
# ---------------------------------------------------------------------------
def _iter_polys(geom):
    """Yield individual shapely Polygons from any (Multi)Polygon / collection."""
    if geom is None or geom.is_empty:
        return
    gtype = geom.geom_type
    if gtype == "Polygon":
        yield geom
    elif gtype in ("MultiPolygon", "GeometryCollection"):
        for g in geom.geoms:
            yield from _iter_polys(g)


def _prism_arrays(poly, height: float, z0: float):
    """(vertices, faces) of one closed prism, or None if it can't be triangulated.

    Side walls are built from the edges the triangulation uses exactly once, so
    the caps and walls always share the same outline and the solid is closed.
    """
    rings = [np.asarray(r.coords)[:-1, :2] for r in (poly.exterior, *poly.interiors)]
    rings = [np.round(r, 7) for r in rings if len(r) >= 3]   # weld near-duplicate nodes
    xy, inverse = np.unique(np.vstack(rings), axis=0, return_inverse=True)
    tris = earcut.triangulate_float64(
        np.vstack(rings), np.cumsum([len(r) for r in rings]).astype(np.uint32)
    ).reshape(-1, 3)
    tris = inverse.reshape(-1)[tris].astype(np.int64)

    # Drop only collapsed triangles. Flat ones (three collinear nodes) must stay:
    # they connect the outline, and removing them would open a hairline gap.
    tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])]
    if len(tris) == 0:
        return None
    a, b, c = xy[tris[:, 0]], xy[tris[:, 1]], xy[tris[:, 2]]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    if area.sum() < 0:                                    # earcut winds all one way
        tris = tris[:, ::-1]

    n = len(xy)
    edges = tris[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    forward = edges[:, 0] * n + edges[:, 1]
    backward = edges[:, 1] * n + edges[:, 0]
    rim = edges[~np.isin(forward, backward)]
    p, q = rim[:, 0], rim[:, 1]
    faces = np.vstack([
        tris[:, ::-1],                                    # bottom, facing down
        tris + n,                                         # top, facing up
        np.column_stack([p, q, q + n]),
        np.column_stack([p, q + n, p + n]),
    ])
    verts = np.vstack([
        np.column_stack([xy, np.full(n, z0)]),
        np.column_stack([xy, np.full(n, z0 + height)]),
    ])
    return verts, faces


def _extrude(geom, height: float, z0: float = 0.0):
    """Extrude a (Multi)Polygon to a given height, optionally lifted to ``z0``.

    Returns a single ``Trimesh`` or ``None``. Individual polygon failures are
    skipped so one bad ring can't sink the tile. The arrays are assembled
    directly: one Trimesh object per building was most of the build time.
    """
    if height <= 0:
        return None
    verts, faces, offset = [], [], 0
    for poly in _iter_polys(geom):
        if poly.area <= 0:
            continue
        # Heal self-touching rings (skipped for clean footprints, i.e. nearly all).
        for clean in _iter_polys(poly if poly.is_valid else poly.buffer(0)):
            if clean.area <= 0:
                continue
            try:
                prism = _prism_arrays(clean, height, z0)
            except Exception:            # noqa: BLE001 - degenerate triangulation
                continue
            if prism is None:
                continue
            verts.append(prism[0])
            faces.append(prism[1] + offset)
            offset += len(prism[0])
    if not verts:
        return None
    return trimesh.Trimesh(np.vstack(verts), np.vstack(faces), process=False)


def _base_plate(width_mm: float, height_mm: float, thickness_mm: float) -> trimesh.Trimesh:
    """Solid centred base box: bottom at Z=0, top at Z=thickness."""
    plate = trimesh.creation.box(extents=[width_mm, height_mm, thickness_mm])
    plate.apply_translation([0.0, 0.0, thickness_mm / 2.0])
    return plate


def _carve(base: trimesh.Trimesh, cutter_geom, depth: float, top_z: float):
    """Subtract recessed channels (cutter extruded down from ``top_z``) from base.

    Returns (mesh, carved?). On any boolean failure, returns the untouched base
    so the tile still exports.
    """
    if cutter_geom is None or depth <= 0:
        return base, False
    cutter = _extrude(cutter_geom, depth)
    if cutter is None:
        return base, False
    cutter.apply_translation([0.0, 0.0, top_z - depth])
    try:
        result = trimesh.boolean.difference([base, cutter])
        if result is None or result.is_empty or len(result.faces) == 0:
            return base, False
        return result, True
    except Exception:                    # noqa: BLE001 - boolean engine hiccup
        return base, False


# ---------------------------------------------------------------------------
# Terrain
# ---------------------------------------------------------------------------
def _terrain_solid(tt: TileTerrain) -> trimesh.Trimesh | None:
    """Build a watertight terrain slab: heightmap top, flat bottom at Z=0."""
    gx, gy, z = tt.gx_mm, tt.gy_mm, tt.z_mm
    ny, nx = z.shape
    xx, yy = np.meshgrid(gx, gy)

    top = np.column_stack([xx.ravel(), yy.ravel(), z.ravel()])
    bot = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(nx * ny)])
    verts = np.vstack([top, bot])
    n = nx * ny

    def ti(j, i):        # top vertex index
        return j * nx + i

    def bi(j, i):        # bottom vertex index
        return n + j * nx + i

    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a, b, c, d = ti(j, i), ti(j, i + 1), ti(j + 1, i + 1), ti(j + 1, i)
            faces += [[a, b, c], [a, c, d]]                       # top (up)
            a2, b2, c2, d2 = bi(j, i), bi(j, i + 1), bi(j + 1, i + 1), bi(j + 1, i)
            faces += [[a2, c2, b2], [a2, d2, c2]]                 # bottom (down)
    for i in range(nx - 1):                                       # south / north skirts
        faces += [[ti(0, i), bi(0, i), bi(0, i + 1)], [ti(0, i), bi(0, i + 1), ti(0, i + 1)]]
        faces += [[ti(ny - 1, i + 1), bi(ny - 1, i + 1), bi(ny - 1, i)],
                  [ti(ny - 1, i + 1), bi(ny - 1, i), ti(ny - 1, i)]]
    for j in range(ny - 1):                                       # west / east skirts
        faces += [[ti(j + 1, 0), bi(j + 1, 0), bi(j, 0)], [ti(j + 1, 0), bi(j, 0), ti(j, 0)]]
        faces += [[ti(j, nx - 1), bi(j, nx - 1), bi(j + 1, nx - 1)],
                  [ti(j, nx - 1), bi(j + 1, nx - 1), ti(j + 1, nx - 1)]]

    try:
        mesh = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces), process=True)
        mesh.merge_vertices()
        mesh.fix_normals()
        return mesh if not mesh.is_empty else None
    except Exception:  # noqa: BLE001
        return None


def _boundary_edges(faces: np.ndarray):
    """Edges that belong to exactly one triangle (the polygon boundary)."""
    from collections import defaultdict

    count = defaultdict(int)
    order = {}
    for tri in faces:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            key = (a, b) if a < b else (b, a)
            count[key] += 1
            order.setdefault(key, (a, b))
    return [order[k] for k, c in count.items() if c == 1]


def _drape_layer(geom, sampler, z_offset: float, thickness: float,
                 seg_len: float = DRAPE_SEGMENT_MM) -> trimesh.Trimesh | None:
    """A thin slab that follows the terrain surface (for water / roads / parks).

    The polygon is densified (``segmentize``) before triangulating so the surface
    is sampled at fine intervals along long features — otherwise a road with
    sparse vertices (e.g. an interstate) drapes as flat planes that jump between
    vertices instead of following the ground.
    """
    meshes = []
    for poly in _iter_polys(geom):
        if poly.area <= 0:
            continue
        poly = poly.buffer(0)
        for clean in _iter_polys(poly):
            if seg_len and seg_len > 0:
                try:
                    clean = clean.segmentize(seg_len)
                except Exception:  # noqa: BLE001 - shapely <2 or degenerate ring
                    pass
            try:
                v2d, tris = trimesh.creation.triangulate_polygon(clean, engine="earcut")
            except Exception:  # noqa: BLE001
                continue
            if len(tris) == 0 or len(v2d) == 0:
                continue
            base_z = np.array([sampler(x, y) + z_offset for x, y in v2d])
            top = np.column_stack([v2d[:, 0], v2d[:, 1], base_z + thickness])
            bot = np.column_stack([v2d[:, 0], v2d[:, 1], base_z - EMBED_MM])   # sunk in, so it fuses
            m = len(v2d)
            verts = np.vstack([top, bot])
            faces = [[a, b, c] for a, b, c in tris]                       # top
            faces += [[c + m, b + m, a + m] for a, b, c in tris]          # bottom
            for a, b in _boundary_edges(np.asarray(tris)):               # sides
                faces += [[a, b, b + m], [a, b + m, a + m]]
            try:
                mesh = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces), process=True)
                if not mesh.is_empty and len(mesh.faces):
                    mesh.fix_normals()           # the weld needs every face pointing out
                    meshes.append(mesh)
            except Exception:  # noqa: BLE001
                continue
    if not meshes:
        return None
    return trimesh.util.concatenate(meshes)


def _bridge_column(p, ang, gs, deck_bottom, along, cross):
    """A vertical box from local ground up into the deck (pier / abutment / post)."""
    top = deck_bottom + EMBED_MM
    if top - gs <= 0.1:
        return None
    # Footing: deep enough to stand on the bed of any water carved into the base.
    bottom = gs - CARVE_MAX_MM - EMBED_MM
    h = top - bottom
    col = trimesh.creation.box(extents=[along, cross, h])
    col.apply_transform(trimesh.transformations.rotation_matrix(ang, [0, 0, 1]))
    col.apply_translation([p.x, p.y, bottom + h / 2.0])
    return col


def _cyl(p1, p2, r):
    """A thin cylinder between two 3-D points (hanger / spandrel)."""
    try:
        return trimesh.creation.cylinder(radius=r, segment=[p1, p2], sections=8)
    except Exception:  # noqa: BLE001 - degenerate/zero-length segment
        return None


def _tube(points, r, sections=8):
    """A single watertight tube swept through a polyline (cable / arch rib).

    Built as one closed body so chained segments don't leave non-manifold joints
    the way many separate cylinders would after vertex merging.
    """
    pts = np.asarray([p for p in points], dtype=float)
    if len(pts) < 2:
        return None
    seg = np.diff(pts, axis=0)
    tang = np.zeros_like(pts)
    tang[1:-1] = seg[:-1] + seg[1:]
    tang[0], tang[-1] = seg[0], seg[-1]
    up = np.array([0.0, 0.0, 1.0])

    ring = []
    for P, T in zip(pts, tang):
        tn = np.linalg.norm(T)
        T = T / tn if tn > 1e-9 else np.array([1.0, 0.0, 0.0])
        n1 = np.cross(T, up)
        if np.linalg.norm(n1) < 1e-6:
            n1 = np.cross(T, np.array([1.0, 0.0, 0.0]))
        n1 /= (np.linalg.norm(n1) or 1.0)
        n2 = np.cross(T, n1)
        n2 /= (np.linalg.norm(n2) or 1.0)
        for k in range(sections):
            a = 2 * math.pi * k / sections
            ring.append(P + r * (math.cos(a) * n1 + math.sin(a) * n2))
    verts = list(ring)
    faces = []
    S = sections
    for i in range(len(pts) - 1):
        for k in range(S):
            a, b = i * S + k, i * S + (k + 1) % S
            c, d = (i + 1) * S + k, (i + 1) * S + (k + 1) % S
            faces += [[a, b, d], [a, d, c]]
    c0 = len(verts); verts.append(pts[0])
    for k in range(S):
        faces.append([c0, (k + 1) % S, k])
    cN = len(verts); verts.append(pts[-1]); base = (len(pts) - 1) * S
    for k in range(S):
        faces.append([cN, base + k, base + (k + 1) % S])
    try:
        m = trimesh.Trimesh(vertices=np.asarray(verts), faces=np.asarray(faces), process=True)
        m.merge_vertices(); m.fix_normals()
        return m if not m.is_empty else None
    except Exception:  # noqa: BLE001
        return None


def _perp(ang):
    """Unit vector perpendicular to a heading (across the deck)."""
    return (-math.sin(ang), math.cos(ang))


def _deck_and_supports(line_mm, width_mm, ground_fn, add_supports, deck_bottom, deck_top, ang,
                       min_feature_mm=0.1):
    """The shared substructure: deck slab + piers/abutments + print supports."""
    post_sz = max(SUPPORT_POST_MM, min_feature_mm)
    length = line_mm.length
    meshes = []
    ribbon = line_mm.buffer(width_mm / 2.0, cap_style=2, join_style=1)
    deck = _extrude(ribbon, deck_top - deck_bottom, z0=deck_bottom)
    if deck is not None:
        meshes.append(deck)

    # A hair inside the deck outline, so the solids overlap instead of sharing an edge.
    inset = BRIDGE_PIER_SIZE_MM / 2.0 + 0.02
    usable = max(0.0, length - 2.0 * inset)
    n = max(1, int(round(usable / BRIDGE_PIER_SPACING_MM)))
    pier_ds = [inset + usable * k / n for k in range(n + 1)]
    for k, d in enumerate(pier_ds):
        p = line_mm.interpolate(d)
        cross = width_mm - 0.04 if (k == 0 or k == n) else BRIDGE_PIER_SIZE_MM
        col = _bridge_column(p, ang, ground_fn(p.x, p.y), deck_bottom, BRIDGE_PIER_SIZE_MM, cross)
        if col is not None:
            meshes.append(col)

    if add_supports:
        for a, b in zip(pier_ds, pier_ds[1:]):
            gap = b - a
            sub = max(1, int(math.ceil(gap / SUPPORT_MAX_SPAN_MM)))
            for j in range(1, sub):
                p = line_mm.interpolate(a + gap * j / sub)
                col = _bridge_column(p, ang, ground_fn(p.x, p.y), deck_bottom, post_sz, post_sz)
                if col is not None:
                    meshes.append(col)
    return meshes


def _suspension_superstructure(line_mm, width_mm, ground_fn, deck_top, ang, min_feature_mm=0.1):
    """Two towers + draped main cables + vertical hangers (e.g. the Golden Gate)."""
    cable_r = max(BRIDGE_CABLE_R_MM, min_feature_mm / 2.0)
    hanger_r = max(BRIDGE_HANGER_R_MM, min_feature_mm / 2.0)
    length = line_mm.length
    px, py = _perp(ang)
    half = width_mm / 2.0
    f1, f2 = 0.22, 0.78                       # tower positions along the span
    tower_top = deck_top + BRIDGE_TOWER_RISE_MM
    main_sag = BRIDGE_TOWER_RISE_MM * 0.62    # cable dip between towers
    meshes = []

    # Towers straddling the deck at f1 / f2.
    for f in (f1, f2):
        p = line_mm.interpolate(length * f)
        gs = ground_fn(p.x, p.y)
        col = _bridge_column(p, ang, gs, tower_top, BRIDGE_TOWER_SIZE_MM, width_mm - 0.04)
        if col is not None:
            meshes.append(col)

    def cable_z(s):
        if s <= f1:
            return deck_top + (tower_top - deck_top) * (s / f1)
        if s >= f2:
            return deck_top + (tower_top - deck_top) * ((1 - s) / (1 - f2))
        t = (s - f1) / (f2 - f1)
        return tower_top - main_sag * (1 - (2 * t - 1) ** 2)

    steps = max(24, int(length / 3))
    for side in (+1, -1):
        pts = []
        for k in range(steps + 1):
            s = k / steps
            p = line_mm.interpolate(length * s)
            pts.append([p.x + px * side * half, p.y + py * side * half, cable_z(s)])
        cable = _tube(pts, cable_r)
        if cable is not None:
            meshes.append(cable)
        # hangers from the cable down to the deck edge, between the towers.
        for k in range(steps + 1):
            s = k / steps
            if f1 < s < f2 and k % 2 == 0 and pts[k][2] - deck_top > 0.6:
                h = _cyl(pts[k], [pts[k][0], pts[k][1], deck_top], hanger_r)
                if h is not None:
                    meshes.append(h)
    return meshes


def _arch_superstructure(line_mm, width_mm, ground_fn, deck_bottom, deck_top, ang, min_feature_mm=0.1):
    """A curved arch rib below the deck, springing from the banks, plus spandrels."""
    arch_r = max(BRIDGE_ARCH_R_MM, min_feature_mm / 2.0)
    hanger_r = max(BRIDGE_HANGER_R_MM, min_feature_mm / 2.0)
    length = line_mm.length
    px, py = _perp(ang)
    half = width_mm / 2.0 * 0.8
    end_g = max(ground_fn(*line_mm.coords[0]), ground_fn(*line_mm.coords[-1]))
    crown = deck_bottom - 0.2                 # arch peak just under the deck
    rise = max(0.0, crown - end_g)
    if rise < 1.0:
        return []
    meshes = []
    steps = max(20, int(length / 3))
    for side in (+1, -1):
        pts = []
        for k in range(steps + 1):
            s = k / steps
            p = line_mm.interpolate(length * s)
            z = end_g + rise * math.sin(math.pi * s)
            pts.append([p.x + px * side * half, p.y + py * side * half, z])
        rib = _tube(pts, arch_r)
        if rib is not None:
            meshes.append(rib)
        # spandrel columns from the arch up to the deck.
        for k in range(steps + 1):
            if 0 < k < steps and k % 3 == 0 and deck_bottom - pts[k][2] > 0.6:
                col = _cyl(pts[k], [pts[k][0], pts[k][1], deck_bottom + EMBED_MM], hanger_r)
                if col is not None:
                    meshes.append(col)
    return meshes


def _build_bridge(line_mm, width_mm: float, ground_fn, add_supports: bool = True,
                  structure=None, min_feature_mm: float = 0.1):
    """Build a bridge from its centreline, rendered by ``bridge:structure``.

    All types share a flat deck held at a clearance above what it crosses (set to
    the higher abutment end so it meets the approach roads), with piers/abutments
    and print supports. On top of that:
      * suspension / cable-stayed -> two towers, draped main cables, hangers;
      * arch -> a curved arch rib under the deck with spandrel columns;
      * otherwise -> a beam/trestle bridge (deck on piers).

    A deck narrower than ``min_feature_mm`` is skipped (unprintable), and thin
    elements (posts, cables, hangers, ribs) are floored to that thickness.
    """
    coords = list(line_mm.coords)
    if len(coords) < 2 or width_mm < min_feature_mm:
        return []

    ang = float(np.arctan2(coords[-1][1] - coords[0][1], coords[-1][0] - coords[0][0]))
    end_ground = max(ground_fn(*coords[0]), ground_fn(*coords[-1]))
    deck_bottom = end_ground + BRIDGE_CLEARANCE_MM
    deck_top = deck_bottom + BRIDGE_DECK_MM

    meshes = _deck_and_supports(line_mm, width_mm, ground_fn, add_supports,
                                deck_bottom, deck_top, ang, min_feature_mm)
    s = (structure or "").strip().lower()
    try:
        if s in SUSPENSION_STRUCTURES:
            meshes += _suspension_superstructure(line_mm, width_mm, ground_fn, deck_top, ang, min_feature_mm)
        elif s in ARCH_STRUCTURES:
            meshes += _arch_superstructure(line_mm, width_mm, ground_fn, deck_bottom, deck_top, ang, min_feature_mm)
    except Exception:  # noqa: BLE001 - superstructure is best-effort; keep the deck
        pass
    return meshes


# ---------------------------------------------------------------------------
# Tile assembly
# ---------------------------------------------------------------------------
def _build_landmark(lm: LandmarkRecord, ground: float, clip, *,
                    fetch_models: bool, sketchfab_token: str | None):
    """Return (meshes, source_note). Tries a detailed downloaded model, else
    falls back to the walls and roofs described by the map data."""
    # 1) Detailed model injection (Wikidata/Commons -> Sketchfab).
    if fetch_models and (lm.qid or (lm.name and sketchfab_token)):
        try:
            model, source = landmark_models.fetch_landmark_mesh(lm.qid, lm.name, sketchfab_token)
        except Exception:                # noqa: BLE001
            model, source = None, None
        if model is not None:
            placed = landmark_models.fit_model(
                model,
                centroid_mm=lm.centroid_mm,
                target_height_mm=lm.target_height_mm,
                base_top_mm=ground,
                embed_mm=EMBED_MM,
                max_footprint_mm=lm.max_footprint_mm * 1.25,
                vertical_x=lm.vertical_x,
            )
            if placed is not None and len(placed.faces) > 0:
                return [placed], f"{lm.name or lm.qid}: {source}"

    # 2) No model: the building's own walls and roofs from the map data.
    meshes = []
    piece_roofs = lm.piece_roofs or [None] * len(lm.wall_pieces)
    for piece, roof in zip(lm.wall_pieces, piece_roofs):
        meshes.extend(_build_piece(piece, roof, ground, clip))
    return meshes, None


def _build_piece(piece, roof, ground: float, clip) -> list[trimesh.Trimesh]:
    """One building piece (z_bottom, z_top, footprint), with its roof if it has one."""
    z_bottom, z_top, geom = piece
    if z_top <= z_bottom:
        return []
    z0, top = ground + z_bottom - EMBED_MM, ground + z_top
    if roof is not None:
        eaves = top - roof.rise_mm
        shaped = roofs.build_roofed(roof.whole, z0, eaves, top, roof.shape, _prism_arrays,
                                    direction=roof.direction, across=roof.across, clip=clip)
        if shaped:
            return shaped
    flat = _extrude(geom, top - z0, z0=z0)
    return [flat] if flat is not None else []


def build_tile(tile: TileGeom, *, carve_water: bool = True, engrave_roads: bool = False,
               add_supports: bool = True, min_feature_mm: float = 0.1,
               fetch_models: bool = False, sketchfab_token: str | None = None) -> TileMesh:
    """Assemble a single printable tile mesh from its prepared geometry."""
    base_t = tile.base_mm
    terrain: TileTerrain | None = tile.terrain
    parts: list[trimesh.Trimesh] = []
    sources: list[str] = []

    # Ground height under a point: the terrain surface when terrain is on,
    # otherwise the flat base-plate top. Features are draped onto this.
    def ground(x: float, y: float) -> float:
        return terrain.sample(x, y) if terrain is not None else base_t

    def centroid_ground(geom) -> float:
        c = geom.centroid
        return ground(float(c.x), float(c.y))

    def raised(geom, thickness: float):
        """A raised feature (road/bridge/park) sitting on the surface."""
        if geom is None:
            return None
        if terrain is not None:
            return _drape_layer(geom, terrain.sample, 0.0, thickness)
        return _extrude(geom, thickness + EMBED_MM, z0=base_t - EMBED_MM)

    # --- Base: terrain solid, or a flat plate (water/roads optionally carved) ---
    base = None
    if terrain is not None:
        base = _terrain_solid(terrain)
    if base is None:
        terrain = None                           # terrain failed -> flat fallback
        base = _base_plate(tile.size_w_mm, tile.size_h_mm, base_t)
        cutters = []
        if carve_water and tile.water is not None:
            cutters.append(tile.water)
        if engrave_roads and tile.roads is not None:
            cutters.append(tile.roads)
        if cutters:
            from shapely.ops import unary_union

            depth = min(CARVE_MAX_MM, base_t * 0.6)
            base, _ = _carve(base, unary_union(cutters), depth, base_t)
    parts.append(base)

    # --- Water (drape on terrain; carved into a flat base above) ---------------
    if terrain is not None and tile.water is not None:
        dm = _drape_layer(tile.water, terrain.sample, 0.0, 0.4)
        if dm is not None:
            parts.append(dm)

    # --- Parks: thin raised pad -----------------------------------------------
    pm = raised(tile.parks, min(PARK_MAX_MM, base_t * 0.4 if terrain is None else PARK_MAX_MM))
    if pm is not None:
        parts.append(pm)

    # --- Roads: raised ribbons (unless engraved into a flat base) --------------
    if not (engrave_roads and terrain is None):
        rm = raised(tile.roads, ROAD_RAISE_MM)
        if rm is not None:
            parts.append(rm)

    # --- Bridges: elevated spans (short overpasses were kept flush in the roads) -
    for line_mm, width_mm, structure in tile.bridges:
        parts.extend(_build_bridge(line_mm, width_mm, ground, add_supports=add_supports,
                                   structure=structure, min_feature_mm=min_feature_mm))

    # --- Bulk buildings (draped onto the ground) ------------------------------
    for height_mm, geom in tile.building_bins:
        g0 = centroid_ground(geom)
        bm = _extrude(geom, height_mm + EMBED_MM, z0=g0 - EMBED_MM)
        if bm is not None:
            parts.append(bm)

    # --- Roofed buildings and 3D parts: stacked z_bottom..z_top ----------------
    clip = (tile.size_w_mm / 2.0, tile.size_h_mm / 2.0)
    detail_roofs = tile.detail_roofs or [None] * len(tile.detail_buildings)
    for piece, roof in zip(tile.detail_buildings, detail_roofs):
        parts.extend(_build_piece(piece, roof, centroid_ground(piece[2]), clip))

    # --- Named landmarks: detailed model injection or procedural fallback ------
    for lm in tile.landmarks:
        g0 = ground(lm.centroid_mm[0], lm.centroid_mm[1])
        meshes, source = _build_landmark(
            lm, g0, clip, fetch_models=fetch_models, sketchfab_token=sketchfab_token)
        parts.extend(meshes)
        if source:
            sources.append(source)

    # --- Combine into one solid, then make sure nothing starts in mid-air ------
    mesh, fixed, left = _combine(parts, clip)
    _finalize(mesh)
    return TileMesh(name=tile.name, mesh=mesh, model_sources=sources,
                    anchored=fixed, floating=left)


def _combine(parts: list[trimesh.Trimesh], clip: tuple[float, float]) -> tuple[trimesh.Trimesh, int, int]:
    """Weld every part and anchor floating regions -> (mesh, n_anchored, n_left).

    Parts that aren't closed (some downloaded models) can't be welded; they are
    kept as they are, but still checked for floating regions.
    """
    solids, loose = [], []
    for part in parts:
        solid = float_guard.to_manifold(part)
        if solid is not None:
            solids.append(solid)
            continue
        for body in part.split(only_watertight=False):
            solid = float_guard.to_manifold(body)
            if solid is not None:
                solids.append(solid)
            else:
                loose.append(body)
    if not solids:
        return trimesh.util.concatenate(parts), 0, 0
    whole = manifold3d.Manifold.batch_boolean(solids, manifold3d.OpType.Add)
    whole = _trim(whole, clip)                   # bridges can poke past the tile edge
    whole, fixed, left = float_guard.anchor(whole, loose, _prism_arrays, floor_z=EMBED_MM)
    whole = _trim(whole, clip)
    mesh = _exportable(whole, clip)
    return (trimesh.util.concatenate([mesh, *loose]) if loose else mesh), fixed, left


def _exportable(solid, clip: tuple[float, float]) -> trimesh.Trimesh:
    """The solid as a mesh that is still closed after STL's rounding.

    STL keeps about seven digits, which can fold hair-thin triangles and make
    separate edges coincide, so the rounding is done here and checked here.
    Where solids only touch along a bare edge (two buildings meeting at a
    corner), a 0.05 mm bead fuses them.
    """
    mesh = None
    for _ in range(6):
        solid = solid.simplify(SLIVER_MM)
        raw = float_guard.to_trimesh(solid)
        verts, index = np.unique(np.round(raw.vertices, 4), axis=0, return_inverse=True)
        faces = index.reshape(-1)[raw.faces]
        faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
        mesh = trimesh.Trimesh(verts, faces, process=False)
        if mesh.is_volume:
            break
        edges, count = np.unique(np.sort(mesh.edges, axis=1), axis=0, return_counts=True)
        bare = verts[edges[count != 2]]
        if len(bare) == 0:
            break
        beads = [manifold3d.Manifold.hull_points(
            (ends[:, None, :] + BEAD_MM * BEAD_CORNERS[None]).reshape(-1, 3)) for ends in bare]
        solid = _trim(manifold3d.Manifold.batch_boolean([solid, *beads], manifold3d.OpType.Add), clip)
    return mesh


def _trim(solid, clip: tuple[float, float]):
    """Cut a solid to the tile outline (half sizes in X and Y)."""
    x0, y0, _, x1, y1, _ = solid.bounding_box()
    for normal, reach, half in (((1, 0, 0), -x0, clip[0]), ((-1, 0, 0), x1, clip[0]),
                                ((0, 1, 0), -y0, clip[1]), ((0, -1, 0), y1, clip[1])):
        if reach > half:
            solid = solid.trim_by_plane(normal, -float(half))
    return solid


def _finalize(mesh: trimesh.Trimesh) -> None:
    """Guarantee the mesh is centred in XY and flush at Z=0."""
    # Centre X/Y on the origin; drop the bottom to exactly Z=0.
    minx, miny, minz = mesh.bounds[0]
    maxx, maxy, _ = mesh.bounds[1]
    cx = (minx + maxx) / 2.0
    cy = (miny + maxy) / 2.0
    if max(abs(cx), abs(cy), abs(minz)) > 1e-3:
        mesh.apply_translation([-cx, -cy, -minz])


def build_all(tiles: list[TileGeom], *, carve_water: bool = True, engrave_roads: bool = False,
              add_supports: bool = True, min_feature_mm: float = 0.1,
              fetch_models: bool = False, sketchfab_token: str | None = None) -> list[TileMesh]:
    """Build every tile in a preset (1 tile normally, 4 for the Tier-3 mega map)."""
    if fetch_models:
        _prefetch_models(tiles, sketchfab_token)
    return [
        build_tile(t, carve_water=carve_water, engrave_roads=engrave_roads,
                   add_supports=add_supports, min_feature_mm=min_feature_mm,
                   fetch_models=fetch_models, sketchfab_token=sketchfab_token)
        for t in tiles
    ]


def _prefetch_models(tiles: list[TileGeom], sketchfab_token: str | None,
                     workers: int = 6) -> None:
    """Download every landmark's detailed model in parallel (was one by one).

    ``fetch_landmark_mesh`` is cached, so the serial build that follows just
    reads the results. Each worker thread is attached to the current Streamlit
    script context so caching works from inside the pool.
    """
    from concurrent.futures import ThreadPoolExecutor

    keys = {(lm.qid, lm.name) for t in tiles for lm in t.landmarks
            if lm.qid or (lm.name and sketchfab_token)}
    if len(keys) < 2:
        return
    try:
        from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
        ctx = get_script_run_ctx()
    except Exception:  # noqa: BLE001 - outside Streamlit
        add_script_run_ctx, ctx = None, None

    def one(key):
        if ctx is not None:
            import threading
            add_script_run_ctx(threading.current_thread(), ctx)
        try:
            landmark_models.fetch_landmark_mesh(key[0], key[1], sketchfab_token)
        except Exception:  # noqa: BLE001 - the build falls back per landmark
            pass

    with ThreadPoolExecutor(max_workers=min(workers, len(keys))) as pool:
        list(pool.map(one, sorted(keys, key=str)))
