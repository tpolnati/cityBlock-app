"""Last step before export: nothing in the model may start in mid-air.

Slicers warn about "floating regions" when a layer contains an island that has
nothing under it. The finished solid is checked the same way: wherever a surface
faces down, the slice just above it is compared with the slice just below. Every
island found gets a column of its own shape down to whatever solid is beneath.
"""

from __future__ import annotations

import manifold3d
import numpy as np
import shapely
import trimesh
from shapely.geometry import Polygon

STEP_MM = 0.1                      # finer than any usual layer height
SPECK_MM = 0.04                    # islands thinner than twice this never get extruded
MIN_COLUMN_MM = 0.8                # two nozzle widths: thinner columns snap or vanish
OVERLAP_MM = 0.2                   # how far a column runs into what it joins


def solid_from(vertices, faces):
    """A manifold3d solid, or None if the surface isn't closed."""
    try:
        solid = manifold3d.Manifold(manifold3d.Mesh64(
            np.ascontiguousarray(vertices, dtype=np.float64),
            np.ascontiguousarray(faces, dtype=np.uint64)))
    except manifold3d.ManifoldError:
        return None
    return solid if solid.status() == manifold3d.Error.NoError and not solid.is_empty() else None


def to_manifold(mesh: trimesh.Trimesh):
    """The mesh as a manifold3d solid, or None if it isn't closed."""
    return solid_from(mesh.vertices, mesh.faces) if mesh.is_volume else None


def to_trimesh(solid) -> trimesh.Trimesh:
    out = solid.to_mesh64()
    return trimesh.Trimesh(np.asarray(out.vert_properties)[:, :3], np.asarray(out.tri_verts), process=False)


def _region(cross_section):
    """A manifold3d cross-section as a shapely geometry."""
    out = []
    for part in cross_section.decompose():            # one outline each, plus its holes
        rings = sorted((r for r in part.to_polygons() if len(r) >= 3), key=lambda r: -Polygon(r).area)
        if rings:
            out.append(Polygon(rings[0], rings[1:]))
    if out and all(p.is_valid for p in out):
        return shapely.multipolygons(out)
    return shapely.union_all(shapely.make_valid(np.array(out, dtype=object))) if out else Polygon()


def _loose_region(mesh: trimesh.Trimesh, z: float):
    """Best-effort slice of a mesh that isn't closed (some downloaded models)."""
    segments = trimesh.intersections.mesh_plane(mesh, [0, 0, 1], [0, 0, z])
    if len(segments) == 0:
        return Polygon()
    lines = shapely.linestrings(np.round(segments[:, :, :2], 4))
    return shapely.union_all(shapely.get_parts(shapely.polygonize(lines[shapely.length(lines) > 0])))


def _undersides(mesh: trimesh.Trimesh) -> np.ndarray:
    """Points where a downward-facing surface could be the start of an island.

    Only the lowest corner of each such face matters, and only if no edge leads
    further down from it: otherwise it hangs on something already checked.
    """
    faces, v = mesh.faces, mesh.vertices
    down = mesh.face_normals[:, 2] < -0.02
    if not down.any():
        return np.empty((0, 3))
    tri = faces[down]
    flat = np.ptp(v[tri][:, :, 2], axis=1) < 1e-3
    edges = mesh.edges_unique
    za, zb = v[edges[:, 0], 2], v[edges[:, 1], 2]
    has_lower = np.zeros(len(v), dtype=bool)
    has_lower[edges[za > zb + 1e-3, 0]] = True
    has_lower[edges[zb > za + 1e-3, 1]] = True
    lowest = tri[np.arange(len(tri)), np.argmin(v[tri][:, :, 2], axis=1)]
    tips = v[np.unique(lowest[~has_lower[lowest]])]
    # Flat undersides are always checked: they may join a wall only at a corner.
    return np.vstack([tips, v[tri[flat]].mean(axis=1)])


def _column(piece, z_top: float, solid, prism, floor_z: float):
    """A column shaped like ``piece`` from ``z_top`` down to the solid beneath it."""
    shape = piece
    if piece.buffer(-MIN_COLUMN_MM / 2).is_empty:
        shape = piece.buffer(MIN_COLUMN_MM / 2 - min(shapely.maximum_inscribed_circle(piece).length,
                                                      MIN_COLUMN_MM / 2), quad_segs=2)
    shape = shape.simplify(0.01)
    if shape.geom_type != "Polygon" or shape.area <= 0:
        shape = piece.convex_hull.buffer(0.05)
    whole = prism(shape, floor_z, z_top)
    if whole is None:
        return None
    bottom = floor_z
    best = floor_z
    for part in (whole ^ solid).decompose():
        top = part.bounding_box()[5]
        if best < top < z_top - 0.05 and part.slice(top - 0.02).area() >= 0.5 * shape.area:
            best = top
    if best > floor_z:
        bottom = max(floor_z, best - OVERLAP_MM)
    return prism(shape, bottom, z_top + OVERLAP_MM)


def _find_islands(solid, loose: list[trimesh.Trimesh]):
    """[(polygon, z)] of every region that starts with nothing under it."""
    points = [_undersides(to_trimesh(solid))] + [_undersides(m) for m in loose]
    points = np.vstack(points)
    points = points[points[:, 2] > STEP_MM]            # the bottom face sits on the bed
    levels = np.ceil(points[:, 2] / STEP_MM - 0.5).astype(int)      # first slice above the point
    # A thin tip can take a few slices to grow wide enough to print.
    levels = np.concatenate([levels, levels + 1, levels + 2, levels + 3])
    points = np.tile(points, (4, 1))
    cache: dict[int, object] = {}

    def slice_at(k: int):
        if k not in cache:
            z = (k + 0.5) * STEP_MM
            parts = [_region(solid.slice(z))] + [_loose_region(m, z) for m in loose]
            region = shapely.union_all(parts) if len(parts) > 1 else parts[0]
            # Specks too thin to extrude hold nothing up, so they don't count.
            bits = shapely.get_parts(region)
            tiny = shapely.area(bits) < 0.5
            tiny[tiny] = shapely.is_empty(shapely.buffer(bits[tiny], -SPECK_MM))
            cache[k] = shapely.union_all(bits[~tiny]) if tiny.any() else region
        return cache[k]

    found = []
    for k in np.unique(levels):
        here = points[levels == k]
        above = shapely.get_parts(slice_at(int(k)))
        if len(above) == 0:
            continue
        near = shapely.STRtree(above).query(shapely.points(here[:, :2]), predicate="dwithin", distance=0.6)[1]
        # Layers of 0.1, 0.2 and 0.3 mm: the slicer compares with a slice that far below.
        belows = [slice_at(int(k) - n) for n in (1, 2, 3) if k >= n]
        for below in belows:
            shapely.prepare(below)
        for region in above[np.unique(near)]:
            # Lobes joined only by a hair count as separate, as they do in a slicer.
            for core in shapely.get_parts(region.buffer(-SPECK_MM)):
                if core.is_empty or all(below.intersects(core) for below in belows):
                    continue
                piece = core.buffer(SPECK_MM, join_style=2)
                if any(below.intersection(piece).area < 1e-4 for below in belows):
                    found.append((piece, (int(k) + 0.5) * STEP_MM))
        for old in [c for c in cache if c < k - 3]:
            del cache[old]
    return found


def anchor(solid, loose: list[trimesh.Trimesh], prism_arrays, floor_z: float, passes: int = 3):
    """Give every floating region a base. Returns (solid, n_fixed, n_left).

    ``prism_arrays(poly, height, z0)`` returns (vertices, faces); ``floor_z`` is a
    height that lies inside the base plate everywhere.
    """
    def prism(poly, lo, hi):
        arrays = prism_arrays(poly, hi - lo, lo) if hi > lo else None
        return solid_from(*arrays) if arrays is not None else None

    fixed = 0
    islands = _find_islands(solid, loose)
    for _ in range(passes):
        if not islands:
            break
        columns = [c for piece, z in islands if (c := _column(piece, z, solid, prism, floor_z)) is not None]
        if not columns:
            break
        solid = manifold3d.Manifold.batch_boolean([solid, *columns], manifold3d.OpType.Add)
        fixed += len(columns)
        islands = _find_islands(solid, loose)
    return solid, fixed, len(islands)
