"""Roof shapes for LuminaMaps.

OSM's "Simple 3D Buildings" tags describe a roof with ``roof:shape``,
``roof:height`` and ``roof:direction`` / ``roof:orientation``. ``build_roofed``
turns a footprint plus those values into ONE closed solid, walls and roof
together: the footprint is extruded to the ridge height and the roof planes are
cut away, so a roof always ends exactly at the building's real walls.

Domes and onions are curved, so they are built as a separate cap on the walls.
Everything is in tile millimetres.
"""

from __future__ import annotations

import math

import manifold3d
import numpy as np
import shapely
import trimesh

# OSM spelling -> the builder that draws it. Anything else prints flat.
SHAPE_ALIASES = {
    "gabled": "gabled", "pitched": "gabled", "saltbox": "gabled", "gable": "gabled",
    "cross_gabled": "gabled", "crosspitched": "gabled", "side_hipped": "half-hipped",
    "hipped": "hipped", "hip": "hipped", "half-hipped": "half-hipped",
    "half_hipped": "half-hipped", "pyramidal": "pyramidal", "pyramid": "pyramidal",
    "cone": "pyramidal", "conical": "pyramidal", "spire": "pyramidal",
    "skillion": "skillion", "shed": "skillion", "lean_to": "skillion",
    "mansard": "mansard", "gambrel": "gambrel", "round": "round", "barrel": "round",
    "dome": "dome", "onion": "onion",
}
SUPPORTED_SHAPES = set(SHAPE_ALIASES)

RECT_FILL = 0.72                   # footprint / bounding-rectangle area to count as a rectangle
LAYER_MM = 0.2                     # step height for roofs on irregular footprints


def footprint_frame(poly):
    """(centre, long-axis unit vector, half length, half width, rectangularity)."""
    rect = poly.minimum_rotated_rectangle
    if rect.geom_type != "Polygon":
        return None
    c = np.asarray(rect.exterior.coords)[:4]
    e0, e1 = c[1] - c[0], c[2] - c[1]
    l0, l1 = np.linalg.norm(e0), np.linalg.norm(e1)
    if min(l0, l1) <= 1e-9:
        return None
    axis, a, b = (e0 / l0, l0 / 2, l1 / 2) if l0 >= l1 else (e1 / l1, l1 / 2, l0 / 2)
    return c.mean(axis=0), axis, a, b, poly.area / rect.area


def _exterior_xy(poly):
    """Return the exterior ring of a (Multi)Polygon's largest part as an (N,2) array."""
    if poly is None or poly.is_empty:
        return None
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    if poly.geom_type != "Polygon":
        return None
    coords = np.asarray(poly.exterior.coords)[:-1]   # drop closing dup
    return coords if len(coords) >= 3 else None


def _dome_roof(poly, z0: float, height: float, onion: bool = False) -> trimesh.Trimesh | None:
    """Dome (optionally an onion with a pointed tip).

    Stretches to a roughly square or round footprint; on a long building it
    stays circular and sits in the middle, as real domes do.
    """
    ring = _exterior_xy(poly)
    if ring is None:
        return None
    minx, miny = ring.min(axis=0)
    maxx, maxy = ring.max(axis=0)
    cx, cy = (minx + maxx) / 2.0, (miny + maxy) / 2.0
    rx, ry = max((maxx - minx) / 2.0, 1e-3), max((maxy - miny) / 2.0, 1e-3)
    if max(rx, ry) > 1.25 * min(rx, ry):
        circle = shapely.maximum_inscribed_circle(poly)
        (cx, cy), _ = np.asarray(circle.coords)
        rx = ry = max(circle.length, 1e-3)

    rings, segs = 10, 24
    verts, faces = [], []
    # Latitude rings, excluding the exact top (which would be a degenerate ring).
    for i in range(rings):
        t = i / rings                        # 0 at base -> nearly 1 near top
        if onion:                            # bulge out then pinch to a point
            r = np.cos(t * np.pi / 2) * (1.0 + 0.35 * np.sin(t * np.pi))
            z = z0 + height * (t ** 0.7)
        else:
            r = np.cos(t * np.pi / 2)
            z = z0 + height * np.sin(t * np.pi / 2)
        for j in range(segs):
            a = 2 * np.pi * j / segs
            verts.append([cx + rx * r * np.cos(a), cy + ry * r * np.sin(a), z])
    apex = len(verts)
    verts.append([cx, cy, z0 + height])      # single apex vertex
    for i in range(rings - 1):               # quads between successive rings
        for j in range(segs):
            a = i * segs + j
            b = i * segs + (j + 1) % segs
            c = (i + 1) * segs + j
            d = (i + 1) * segs + (j + 1) % segs
            faces.extend([[a, b, d], [a, d, c]])
    last = (rings - 1) * segs                 # top ring -> apex
    for j in range(segs):
        faces.append([last + j, last + (j + 1) % segs, apex])
    base_c = len(verts)                       # flat base disk -> closed solid
    verts.append([cx, cy, z0])
    for j in range(segs):
        faces.append([base_c, (j + 1) % segs, j])
    return _finish(np.asarray(verts, dtype=float), faces)


def _finish(verts, faces) -> trimesh.Trimesh | None:
    """Build, clean and validate a roof mesh."""
    try:
        m = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces), process=True)
        if m.is_empty or len(m.faces) == 0:
            return None
        m.merge_vertices()
        m.fix_normals()
        return m
    except Exception:  # noqa: BLE001
        return None


def _to_trimesh(solid) -> trimesh.Trimesh | None:
    out = solid.to_mesh()
    if len(out.tri_verts) == 0:
        return None
    return trimesh.Trimesh(np.asarray(out.vert_properties, dtype=float)[:, :3],
                           np.asarray(out.tri_verts), process=False)


def _planes(poly, shape, frame, eaves, rise, direction, across):
    """Roof planes as (gx, gy, c): the roof keeps z <= c + gx*x + gy*y."""
    centre, axis, a, b, _ = frame
    if shape != "skillion":
        if direction is not None:
            # roof:direction is the compass way a slope faces: the ridge runs across it.
            d = math.radians(direction)
            faces = np.array([math.sin(d), math.cos(d)])
            if abs(faces @ axis) > 0.707:
                across = True
        if across:
            axis, a, b = np.array([-axis[1], axis[0]]), b, a
    side = np.array([-axis[1], axis[0]])

    def slope(outward, reach, start, drop, run):
        """Plane at ``start + drop`` height falling to ``start`` over ``run`` at the wall."""
        g = -outward * (drop / run)
        return g[0], g[1], start + drop * reach / run - g @ centre

    if shape == "skillion":
        if direction is not None:
            d = math.radians(direction)
            down = np.array([math.sin(d), math.cos(d)])
        else:
            down = side
        along = shapely.get_coordinates(poly.exterior) @ down
        g = -down * (rise / (along.max() - along.min()))
        return [(g[0], g[1], eaves + rise * along.max() / (along.max() - along.min()))]
    sides, ends = (side, -side), (axis, -axis)
    out = []
    if shape in ("gabled", "hipped", "half-hipped", "pyramidal"):
        out += [slope(o, b, eaves, rise, b) for o in sides]
    if shape == "hipped":
        out += [slope(o, a, eaves, rise, min(a, b)) for o in ends]
    elif shape == "pyramidal":
        out += [slope(o, a, eaves, rise, a) for o in ends]
    elif shape == "half-hipped":
        out += [slope(o, a, eaves + rise / 2, rise / 2, min(a, b) / 2) for o in ends]
    elif shape == "mansard":
        out += [slope(o, r, eaves, rise, 0.35 * min(a, b)) for o, r in
                ((side, b), (-side, b), (axis, a), (-axis, a))]
    elif shape == "gambrel":
        for o in sides:
            out.append(slope(o, b, eaves, 0.65 * rise, 0.3 * b))
            g = -o * (0.35 * rise / (0.7 * b))
            out.append((g[0], g[1], eaves + rise - g @ centre))
    elif shape == "round":
        for k in range(1, 8):                        # tangents of a half ellipse
            t = math.pi * k / 8
            g = -side * (rise * math.cos(t) / (b * math.sin(t)))
            out.append((g[0], g[1], eaves + rise / math.sin(t) - g @ centre))
    return out


def _convex_apex_planes(poly, eaves, rise):
    """One plane per wall, all meeting at a point (cones, octagonal spires)."""
    ring = np.asarray(shapely.simplify(poly.convex_hull, math.sqrt(poly.area) * 0.01).exterior.coords)
    apex = np.asarray(poly.centroid.coords[0])
    out = []
    for p, q in zip(ring[:-1], ring[1:]):
        n = np.array([q[1] - p[1], p[0] - q[0]])
        n = n / (np.linalg.norm(n) or 1.0)
        reach = (p - apex) @ n
        if reach < 0:
            n, reach = -n, -reach
        if reach > 1e-6:
            g = -n * (rise / reach)
            out.append((g[0], g[1], eaves + rise - g @ apex))
    return out


def _stepped(poly, prism, z0, eaves, rise):
    """Slopes in from every wall, in print-layer steps: for L, U and odd footprints."""
    inradius = shapely.maximum_inscribed_circle(poly).length
    steps = int(min(max(round(rise / LAYER_MM), 2), 14))
    # Widest point of the building sets the peak; ease in until the top step is real.
    for ease in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7):
        if poly.buffer(-inradius * ease * (steps - 1) / steps, join_style=2).area > 0.05:
            break
    inradius *= ease
    solids = [prism(poly, z0, eaves + rise / steps)]
    for i in range(1, steps):
        inner = poly.buffer(-inradius * i / steps, join_style=2)
        for piece in getattr(inner, "geoms", [inner]):
            if piece.area > 0.01:
                solids.append(prism(piece, z0, eaves + rise * (i + 1) / steps))
    out = solids[0]
    for solid in solids[1:]:
        out = out + solid
    return _to_trimesh(out)


def build_roofed(poly, z0: float, eaves: float, top: float, shape: str, prism_arrays, *,
                 direction: float | None = None, across: bool = False,
                 clip: tuple[float, float] | None = None) -> list[trimesh.Trimesh] | None:
    """Walls + roof for one Polygon, from ``z0`` up to ``top``. None = print it flat.

    ``prism_arrays(poly, height, z0)`` returns (vertices, faces) of a prism.
    ``clip``: tile half-sizes. Pass the WHOLE footprint and let this trim it, so
    a roof cut by a tile edge continues seamlessly on the next tile.
    """
    meshes = _whole_roofed(poly, z0, eaves, top, shape, prism_arrays, direction, across)
    if meshes is None or clip is None:
        return meshes
    out = []
    for m in meshes:
        reach = np.abs(m.bounds[:, :2]).max(axis=0)     # an onion can bulge past its walls
        if reach[0] <= clip[0] and reach[1] <= clip[1]:
            out.append(m)
            continue
        solid = manifold3d.Manifold(manifold3d.Mesh(np.ascontiguousarray(m.vertices, dtype=np.float32),
                                                    np.ascontiguousarray(m.faces, dtype=np.uint32)))
        for normal, half in (((1, 0, 0), clip[0]), ((-1, 0, 0), clip[0]),
                             ((0, 1, 0), clip[1]), ((0, -1, 0), clip[1])):
            solid = solid.trim_by_plane(normal, -float(half))
        cut = _to_trimesh(solid)
        if cut is not None:
            out.append(cut)
    return out or None


def _whole_roofed(poly, z0, eaves, top, shape, prism_arrays, direction, across):
    kind = SHAPE_ALIASES.get(str(shape or "").strip().lower())
    rise = top - eaves
    if kind is None or rise <= 0 or eaves <= z0:
        return None

    def prism(geom, lo, hi):
        v, f = prism_arrays(geom, hi - lo, lo)
        return manifold3d.Manifold(manifold3d.Mesh(np.ascontiguousarray(v, dtype=np.float32),
                                                   np.ascontiguousarray(f, dtype=np.uint32)))
    try:
        frame = footprint_frame(poly)
        if frame is None:
            return None
        if kind in ("dome", "onion"):
            walls = _to_trimesh(prism(poly, z0, eaves))
            cap = _dome_roof(poly, eaves - 0.05, rise + 0.05, onion=kind == "onion")
            return [walls, cap] if walls is not None and cap is not None else None
        courtyards = sum(shapely.Polygon(h).area for h in poly.interiors)
        rectangular = frame[4] >= RECT_FILL and courtyards < 0.03 * poly.area
        if kind == "pyramidal" and courtyards < 0.03 * poly.area and poly.area >= 0.9 * poly.convex_hull.area:
            planes = _convex_apex_planes(poly, eaves, rise)
        elif rectangular or kind == "skillion":
            planes = _planes(poly, kind, frame, eaves, rise, direction, across)
        else:
            mesh = _stepped(poly, prism, z0, eaves, rise)
            return [mesh] if mesh is not None else None
        solid = prism(poly, z0, top)
        for gx, gy, c in planes:
            k = math.sqrt(gx * gx + gy * gy + 1.0)
            solid = solid.trim_by_plane((float(gx / k), float(gy / k), -1.0 / k), float(-c / k))
        mesh = _to_trimesh(solid)
        return [mesh] if mesh is not None else None
    except Exception:  # noqa: BLE001 - odd footprint: the caller prints it flat
        return None
