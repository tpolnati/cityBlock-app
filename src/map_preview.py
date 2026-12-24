"""Fast 2D preview of the fetched layers, drawn as SVG.

Layer paths are built once per download; switching product only moves the crop
outline. Tiny shapes are skipped here to keep the picture light. That affects
the preview only: every footprint still goes into the printed model.
"""

from __future__ import annotations

import numpy as np
import shapely

from src.geometry_processor import (
    ROAD_CLASS_RANK,
    ROAD_WIDTH_M,
    pier_polygon,
    project_center,
    sea_polygon,
)

VIEW = 1000.0                      # SVG units across the fetched square
COLORS = {"park": "#2f5746", "water": "#2c5f8a", "road": "#5b6875",
          "building": "#c9d2da", "attraction": "#f0b84a"}


def _path(geoms, to_view, *, closed: bool, min_area: float = 0.0) -> str:
    """One SVG path string for many geometries (already in metres)."""
    geoms = shapely.get_parts(np.asarray(geoms, dtype=object))
    if closed:
        geoms = geoms[shapely.get_type_id(geoms) == 3]
        geoms = geoms[shapely.area(geoms) >= min_area]
        geoms = shapely.get_rings(geoms)
    else:
        geoms = geoms[np.isin(shapely.get_type_id(geoms), (1, 2))]
    if len(geoms) == 0:
        return ""
    xy, idx = shapely.get_coordinates(geoms, return_index=True)
    text = [f"{x:g},{y:g}" for x, y in np.round(to_view(xy), 1).tolist()]
    starts = np.flatnonzero(np.r_[True, idx[1:] != idx[:-1]]).tolist() + [len(text)]
    end = "Z" if closed else ""
    return "".join("M" + " ".join(text[a:b]) + end for a, b in zip(starts, starts[1:]))


def build_layers(md) -> str:
    """SVG markup for every layer, without the product crop."""
    cx, cy = project_center(md.center_latlon, md.utm_crs)
    r = md.radius_m
    unit = 2 * r / VIEW                                # metres per SVG unit

    def to_view(xy):
        return np.column_stack([(xy[:, 0] - cx + r) / unit, (r - (xy[:, 1] - cy)) / unit])

    def prepped(gdf):
        if gdf is None or gdf.empty:
            return np.array([], dtype=object)
        g = np.asarray(gdf.geometry.values, dtype=object)
        g = g[shapely.intersects(g, shapely.box(cx - r, cy - r, cx + r, cy + r))]
        return shapely.simplify(g, unit * 0.4)

    out = []
    for gdf, kind in ((md.parks, "park"), (md.water, "water")):
        g = prepped(gdf)
        out.append(f'<path d="{_path(g, to_view, closed=True)}" fill="{COLORS[kind]}"/>')
        if kind == "water":
            out.append(f'<path d="{_path(g, to_view, closed=False)}" fill="none" '
                       f'stroke="{COLORS[kind]}" stroke-width="{max(8 / unit, 1.5):.1f}"/>')
    sea, piers = sea_polygon(md), pier_polygon(md)
    for geom, colour in ((sea, COLORS["water"]), (piers, COLORS["road"])):
        if geom is not None:
            d = _path(np.array([geom], dtype=object), to_view, closed=True)
            out.append(f'<path d="{d}" fill="{colour}" fill-rule="evenodd"/>')
    if md.roads is not None and not md.roads.empty and "highway" in md.roads:
        cls = md.roads["highway"].map(lambda v: v[0] if isinstance(v, list) else v)
        for name in sorted(set(cls.dropna()), key=lambda k: ROAD_CLASS_RANK.get(k, 0)):
            d = _path(prepped(md.roads[cls == name]), to_view, closed=False)
            width = max(ROAD_WIDTH_M.get(name, 6.0) / unit * 0.8, 0.6)
            out.append(f'<path d="{d}" fill="none" stroke="{COLORS["road"]}" '
                       f'stroke-width="{width:.1f}" stroke-linecap="round"/>')
    d = _path(prepped(md.buildings), to_view, closed=True, min_area=(unit * 0.7) ** 2)
    out.append(f'<path d="{d}" fill="{COLORS["building"]}" fill-rule="evenodd"/>')
    g = prepped(md.attractions)
    if len(g):
        pts = to_view(shapely.get_coordinates(shapely.centroid(g)))
        out += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{COLORS["attraction"]}"/>'
                for x, y in pts]
    return "".join(out)


def compose(layers: str, size_mm: tuple[float, float], tiles: tuple[int, int]) -> str:
    """Full SVG: layers, with everything outside the product's crop dimmed."""
    aspect = size_mm[0] / size_mm[1]
    w, h = (VIEW, VIEW / aspect) if aspect >= 1 else (VIEW * aspect, VIEW)
    x, y = (VIEW - w) / 2, (VIEW - h) / 2
    cuts = "".join(f'<path d="M{x + w * i / tiles[0]:.1f},{y:.1f}v{h:.1f}"/>' for i in range(1, tiles[0]))
    cuts += "".join(f'<path d="M{x:.1f},{y + h * j / tiles[1]:.1f}h{w:.1f}"/>' for j in range(1, tiles[1]))
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-6 -6 {VIEW + 12:g} {VIEW + 12:g}">'
        f'<defs><clipPath id="v"><rect width="{VIEW:g}" height="{VIEW:g}"/></clipPath></defs>'
        f'<g clip-path="url(#v)">{layers}'
        f'<path fill="#1a222b" fill-opacity=".78" fill-rule="evenodd" '
        f'd="M0,0H{VIEW:g}V{VIEW:g}H0ZM{x:.1f},{y:.1f}h{w:.1f}v{h:.1f}h-{w:.1f}Z"/></g>'
        f'<g fill="none" stroke="#fff" stroke-width="2.5"><rect x="{x:.1f}" y="{y:.1f}" '
        f'width="{w:.1f}" height="{h:.1f}"/><g stroke-dasharray="10 8">{cuts}</g></g></svg>'
    )
