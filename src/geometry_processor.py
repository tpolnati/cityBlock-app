"""2D geometry processing for LuminaMaps (Step 2 + landmark detail).

Pure ``shapely`` / ``geopandas`` operations. Turns the raw, projected OSM layers
(in UTM metres, from ``osm_fetcher``) into clean, millimetre-space geometry ready
for extrusion by ``mesh_generator``.

Landmark / detail handling
--------------------------
Ordinary buildings are unioned by height bin and extruded as simple prisms — fast
and clean. But major attractions (Burj Khalifa, cathedrals, towers…) must be
recognisable in the print, so they get special treatment:

* ``building:part`` polygons (the OSM "Simple 3D Buildings" scheme) are extruded
  individually using their own ``height`` + ``min_height`` — this reproduces the
  stacked setbacks and tapering spire that make a skyscraper identifiable.
* Landmark buildings are detected from tags (``tourism``/``historic``/
  ``man_made``/``wikidata``…, notable ``building`` values, or sheer height) and
  are kept at full footprint fidelity (little/no simplification) and never merged
  into neighbours.
* A **Landmark emphasis** multiplier lets these features tower above the urban
  fabric so they visually pop.

The ``Detail Level`` chosen in the UI selects how aggressively to apply the above.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.affinity import scale as shp_scale
from shapely.affinity import translate as shp_translate
from shapely.geometry import box
from shapely.ops import unary_union

from src import roofs, terrain as terrain_mod
from src.osm_fetcher import MapData

# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------
LEVEL_HEIGHT_M = 3.0            # 1 building level == 3 metres (per brief)
MAX_REAL_HEIGHT_M = 900.0       # taller than any building: treat the tag as a typo
HEIGHT_BIN_MM = 0.1            # height rounding (half a print layer) for footprint unioning
MIN_BUILDING_MM = 0.4            # floor on printed building height (mm)
MIN_PART_MM = 0.2            # floor on printed thickness of a single 3D part
DEFAULT_MAX_HEIGHT_MM = 50.0     # printable ceiling for the tallest feature (0 = off)
DEFAULT_TERRAIN_EXAGG = 2.0      # vertical exaggeration for terrain relief
DEFAULT_TERRAIN_CAP_MM = 25.0    # max printed terrain relief above the base (0 = off)
TERRAIN_TILE_RES = 48            # per-tile terrain heightmap resolution

# A building counts as a landmark (recognisable attraction) if it carries any of
# these tags, has a notable building value, or is simply very tall.
LANDMARK_TAG_KEYS = ("tourism", "historic", "wikidata", "wikipedia")
LANDMARK_BUILDING_VALUES = {
    "cathedral", "church", "mosque", "temple", "synagogue", "chapel", "basilica",
    "stadium", "tower", "castle", "monument", "government", "palace",
    "train_station", "transportation", "museum", "city_hall", "skyscraper",
}
LANDMARK_NAMED_HEIGHT_M = 60.0    # a *named* building this tall is a landmark
LANDMARK_ANY_HEIGHT_M = 120.0     # anything this tall is a landmark regardless
LANDMARK_MANMADE = {"tower", "monument", "obelisk", "statue", "lighthouse", "campanile"}

# Standalone attractions (statues/monuments that aren't buildings), when OSM has
# no height: (height, footprint radius) in metres.
MONUMENT_SIZE_M = {
    "tower": (30.0, 4.0), "lighthouse": (25.0, 4.0), "obelisk": (25.0, 2.5),
    "communications_tower": (60.0, 4.0), "campanile": (30.0, 4.0),
    "monument": (15.0, 4.0), "statue": (8.0, 2.0), "memorial": (6.0, 2.0),
    "artwork": (4.0, 1.5), "other": (8.0, 3.0),
}
MONUMENT_MAX_AREA_M2 = 8000.0     # skip huge attraction areas (theme parks etc.)
# Attractions with nothing standing up to print.
FLAT_MEMORIALS = {"plaque", "blue_plaque", "stolperstein", "bench", "stone", "plate", "pavement plaque"}
FLAT_ARTWORK = {"mural", "graffiti", "mosaic", "painting", "azulejo", "tilework", "relief", "stencil"}
NOTABLE_MONUMENT_M = (30.0, 6.0)  # a monument famous enough to have a Wikidata entry

# Heights for buildings OSM has no height for, used when no similar neighbour
# has one either (metres).
TYPICAL_HEIGHT_M = {
    "garage": 3.0, "garages": 3.0, "shed": 2.7, "carport": 2.7, "hut": 2.7, "kiosk": 3.0,
    "roof": 4.5, "greenhouse": 3.5, "service": 3.0, "toilets": 3.0, "container": 2.7,
    "house": 7.0, "detached": 7.0, "semidetached_house": 7.5, "terrace": 8.5,
    "bungalow": 5.0, "cabin": 4.5, "farm": 7.0, "barn": 8.0,
    "apartments": 15.0, "residential": 11.0, "dormitory": 14.0, "hotel": 20.0,
    "office": 18.0, "commercial": 11.0, "retail": 6.5, "supermarket": 7.0,
    "industrial": 9.0, "warehouse": 9.0, "school": 10.0, "university": 14.0,
    "hospital": 18.0, "church": 15.0, "chapel": 9.0, "cathedral": 30.0, "mosque": 14.0,
    "temple": 12.0, "synagogue": 12.0, "stadium": 25.0, "train_station": 13.0,
}
SMALL_BUILDINGS = {"garage", "garages", "shed", "carport", "hut", "kiosk", "roof",
                   "greenhouse", "service", "toilets", "container"}
NEIGHBOUR_RADIUS_M = 200.0        # how far to look for buildings with a real height
# Building types that nearly always have a pitched roof, for "Mapped and typical".
PITCHED_TYPES = {"house", "detached", "semidetached_house", "bungalow", "cabin", "farm",
                 "barn", "church", "chapel"}
ROOF_MODES = ("Mapped and typical", "Mapped only", "Flat")
DEFAULT_ROOF_MODE = ROOF_MODES[0]
MIN_ROOF_MM = 0.3                 # flatter than this can't be seen in a print
# Spires, masts and pinnacles thinner than this are widened so a nozzle can lay
# them down instead of the slicer dropping them.
MIN_SPIRE_MM = 0.8
LANE_WIDTH_M = 3.3
DEFAULT_MIN_FEATURE_MM = 0.1      # thinner printed features are removed (unprintable)

# Detail Level presets. ``use_parts`` enables Simple-3D-Buildings detail;
# ``simplify_*`` are shapely tolerances in metres (0 = no simplification).
DETAIL_LEVELS: dict[str, dict] = {
    "Standard": {
        "use_parts": False, "landmarks": False,
        "simplify_bulk": 0.30, "simplify_detail": 0.30,
        "blurb": "Fastest. Flat-topped buildings, no landmark detail.",
    },
    "High": {
        "use_parts": True, "landmarks": True,
        "simplify_bulk": 0.20, "simplify_detail": 0.05,
        "blurb": "Sharp landmarks, with skyscraper setbacks. Right for most maps.",
    },
    "Maximum": {
        "use_parts": True, "landmarks": True,
        "simplify_bulk": 0.10, "simplify_detail": 0.0,
        "blurb": "Every outline point kept. Largest files.",
    },
}
DEFAULT_DETAIL_LEVEL = "High"

# Road widths by OSM highway class (full width, metres).
ROAD_WIDTH_M = {
    "motorway": 16.0, "motorway_link": 10.0,
    "trunk": 14.0, "trunk_link": 9.0, "primary": 12.0, "primary_link": 8.0,
    "secondary": 10.0, "secondary_link": 7.0,
    "tertiary": 8.0, "tertiary_link": 6.0, "residential": 6.0, "unclassified": 6.0,
    "living_street": 5.0, "service": 4.0, "pedestrian": 4.0, "road": 6.0,
}
ROAD_WIDTH_DEFAULT_M = 6.0

# Importance rank per highway class (higher = bigger road). Anything not listed
# (footway/path/track/cycleway/steps…) is a "super small road" and is dropped.
ROAD_CLASS_RANK = {
    "motorway": 5, "motorway_link": 5, "trunk": 5, "trunk_link": 5,
    "primary": 4, "primary_link": 4, "secondary": 4, "secondary_link": 4,
    "tertiary": 3, "tertiary_link": 3,
    "residential": 2, "unclassified": 2, "road": 2,
    "living_street": 1, "service": 1, "pedestrian": 1,
}
# "Road detail" presets -> minimum rank kept.
ROAD_DETAIL_LEVELS = {
    "Major roads only": 3,          # motorway..tertiary
    "Major + residential": 2,       # + residential/unclassified   (default)
    "All roads (incl. service)": 1,  # + service/living_street/pedestrian
}
DEFAULT_ROAD_DETAIL = "Major + residential"
BRIDGE_MIN_RANK = 2                  # ignore bridges on tiny/service-only ways
BRIDGE_MIN_ELEVATED_M = 60.0         # shorter bridges (overpasses) stay flush road

WATERWAY_WIDTH_M = {
    "river": 14.0, "canal": 10.0, "stream": 4.0, "dock": 12.0, "riverbank": 16.0,
}
WATERWAY_WIDTH_DEFAULT_M = 6.0


# ---------------------------------------------------------------------------
# A named landmark, grouped for detailed-model injection (built per tile)
# ---------------------------------------------------------------------------
@dataclass
class LandmarkRecord:
    """One landmark we'll try to render with a detailed downloaded model.

    All geometry is in tile millimetre space. If no model is found, the caller
    falls back to ``wall_pieces`` (extruded footprints) plus an optional
    procedural ``roof``.
    """

    key: str
    name: str | None
    qid: str | None
    centroid_mm: tuple[float, float]
    target_height_mm: float                 # full printed height (for model scaling)
    max_footprint_mm: float                 # real footprint extent (clamps model width)
    vertical_x: float                       # printed height / true-scale height
    footprint_mm: object                    # shapely geometry (union of the group)
    wall_pieces: list[tuple[float, float, object]] = field(default_factory=list)
    # One entry per wall piece: a RoofSpec, or None for a flat top.
    piece_roofs: list = field(default_factory=list)


@dataclass
class RoofSpec:
    """How to shape the top of one piece (see ``roofs.build_roofed``)."""

    shape: str
    rise_mm: float                          # printed roof height, eaves to top
    whole: object                           # full footprint in mm, before the tile crop
    direction: float | None = None
    across: bool = False


# ---------------------------------------------------------------------------
# Output container — one per printed STL tile
# ---------------------------------------------------------------------------
@dataclass
class TileGeom:
    """Clean, millimetre-space geometry for a single printable tile."""

    name: str
    size_w_mm: float
    size_h_mm: float
    base_mm: float
    # Ordinary buildings: (height_mm, geometry), footprints unioned per height bin.
    building_bins: list[tuple[float, object]] = field(default_factory=list)
    # Generic 3D parts (not a named landmark): (z_bottom_mm, z_top_mm, geometry).
    detail_buildings: list[tuple[float, float, object]] = field(default_factory=list)
    detail_roofs: list = field(default_factory=list)      # RoofSpec | None, same order
    # Named landmarks grouped for detailed-model injection / roof reconstruction.
    landmarks: list[LandmarkRecord] = field(default_factory=list)
    water: object | None = None
    roads: object | None = None
    # Bridges as centrelines: list of (LineString_mm, width_mm) for real decks/piers.
    bridges: list = field(default_factory=list)
    parks: object | None = None
    # Per-tile elevation surface (mm space); None = flat base.
    terrain: object | None = None
    # Raised parts that had nothing holding them up and were extended to the base.
    grounded_count: int = 0
    # Where the heights came from, for the whole map.
    buildings_total: int = 0
    heights_mapped: int = 0
    # The one height scale used on every tile, and what decided it.
    vertical_x: float = 1.0                 # printed height / true-scale height
    wanted_x: float = 1.0                   # what the height slider asked for
    tallest_m: float = 0.0
    tallest_name: str | None = None

    @property
    def building_count_bins(self) -> int:
        return len(self.building_bins)

    @property
    def detail_count(self) -> int:
        return len(self.detail_buildings) + sum(len(lm.wall_pieces) for lm in self.landmarks)

    @property
    def roof_count(self) -> int:
        return sum(r is not None for r in self.detail_roofs) + sum(
            r is not None for lm in self.landmarks for r in lm.piece_roofs)

    @property
    def landmark_count(self) -> int:
        return len(self.landmarks)


# ---------------------------------------------------------------------------
# Projection helpers
# ---------------------------------------------------------------------------
def project_center(center_latlon: tuple[float, float], utm_crs: str) -> tuple[float, float]:
    """Project the queried (lat, lon) into the map's UTM CRS -> (easting, northing)."""
    lat, lon = center_latlon
    transformer = Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True)
    x, y = transformer.transform(lon, lat)
    return float(x), float(y)


# ---------------------------------------------------------------------------
# Tag parsing
# ---------------------------------------------------------------------------
def _parse_float(value) -> float | None:
    """Best-effort parse of a plain OSM number like '12', '12.5' or '3;4'."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    match = re.search(r"-?\d+(?:[.,]\d+)?", str(_first(value)))
    return float(match.group(0).replace(",", ".")) if match else None


def _parse_metres(value) -> float | None:
    """An OSM length in metres: '12', '12 m', '120 ft', "98'6\"" all work."""
    number = _parse_float(value)
    if number is None:
        return None
    text = str(_first(value)).lower()
    feet = re.search(r"(-?\d+(?:[.,]\d+)?)\s*(?:'|\u2019|\u2032|ft|feet|foot)"
                     r"\s*(?:(\d+(?:[.,]\d+)?)\s*(?:\"|\u201d|\u2033|in|$))?", text)
    if feet:
        inches = float((feet.group(2) or "0").replace(",", "."))
        number = (float(feet.group(1).replace(",", ".")) + inches / 12.0) * 0.3048
    return number


def _truthy(value) -> bool:
    """True if an OSM tag is set to a meaningful (non-empty, non-'no') value."""
    if isinstance(value, pd.Series):
        value = value.iloc[0] if len(value) else None
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    text = str(value).strip().lower()
    return text not in ("", "no", "false", "0", "nan")


def _as_float(value, default: float = 0.0) -> float:
    """Coerce a cell to float, tolerating a Series (duplicate column labels)."""
    if isinstance(value, pd.Series):
        value = value.iloc[0] if len(value) else None
    try:
        f = float(value)
        return default if f != f else f      # guard NaN
    except (TypeError, ValueError):
        return default


def _get(row, key):
    return row[key] if key in row.index else None


def _first(value):
    """OSM tags can arrive as a list when an element has multiple values."""
    if isinstance(value, list):
        return value[0] if value else None
    return value


def wikidata_qid(value) -> str | None:
    """Extract a Wikidata Q-id (e.g. 'Q243') from an OSM ``wikidata`` tag."""
    value = _first(value)
    if not _truthy(value):
        return None
    match = re.search(r"Q\d+", str(value))
    return match.group(0) if match else None


def clean_name(value) -> str | None:
    value = _first(value)
    return str(value).strip() if _truthy(value) else None


def roof_shape_of(value) -> str | None:
    value = _first(value)
    return str(value).strip().lower() if _truthy(value) else None


def is_attraction(row) -> bool:
    """A standalone monument/statue: not a building, but a tourism/historic/man_made feature."""
    if _truthy(_get(row, "building")):
        return False
    return any(_truthy(_get(row, k)) for k in ("tourism", "historic", "man_made"))


# Buildings with taller storeys than homes.
TALL_STOREY_TYPES = {"office", "commercial", "retail", "hotel", "hospital", "industrial",
                     "warehouse", "public", "civic", "government", "university"}


def _storey_heights(rows: list) -> dict[bool, float]:
    """Metres per storey here, for homes (False) and offices/shops (True).

    Learned from buildings that have both a height and a storey count, so a
    building with only one of the two sits right next to its neighbours.
    ``LEVEL_HEIGHT_M`` is used where the map has too few of them.
    """
    seen: dict[bool, list[float]] = {False: [], True: []}
    for row in rows:
        height = _parse_metres(_get(row, "height"))
        levels = _parse_float(_get(row, "building:levels"))
        if height and levels and levels >= 2 and _truthy(_get(row, "building")):
            levels += max(_parse_float(_get(row, "roof:levels")) or 0.0, 0.0)
            if 2.4 <= height / levels <= 6.0:
                seen[_kind(row, "building") in TALL_STOREY_TYPES].append(height / levels)
    return {tall: float(np.median(v)) if len(v) >= 8 else LEVEL_HEIGHT_M for tall, v in seen.items()}


def mapped_height(row, storey_m: float = LEVEL_HEIGHT_M) -> float | None:
    """The real top of a building in metres, from its own tags; None if unmapped."""
    top = _parse_metres(_get(row, "height")) or _parse_metres(_get(row, "building:height"))
    if top is None or top <= 0:
        levels = _parse_float(_get(row, "building:levels"))
        if levels is None or levels <= 0:
            return None
        # building:levels leaves out the floors inside the roof.
        top = (levels + max(_parse_float(_get(row, "roof:levels")) or 0.0, 0.0)) * storey_m
    return top if top <= MAX_REAL_HEIGHT_M else None


def mapped_bottom(row, storey_m: float = LEVEL_HEIGHT_M) -> float:
    """How high above the ground a part starts (``min_height`` / ``min_level``)."""
    bottom = _parse_metres(_get(row, "min_height"))
    if bottom is None:
        bottom = (_parse_float(_get(row, "min_level")) or 0.0) * storey_m
    return max(0.0, bottom)


def _kind(row, key: str = "building") -> str:
    value = _first(_get(row, key))
    return str(value).strip().lower() if _truthy(value) else ""


def monument_kind(row) -> str | None:
    """What a standalone attraction is, or None if there is nothing to print."""
    man_made, historic, tourism = (_kind(row, k) for k in ("man_made", "historic", "tourism"))
    if man_made in MONUMENT_SIZE_M:
        return man_made
    if _kind(row, "memorial") in FLAT_MEMORIALS or _kind(row, "artwork_type") in FLAT_ARTWORK:
        return None
    if "statue" in (_kind(row, "memorial"), _kind(row, "artwork_type")):
        return "statue"
    if historic in MONUMENT_SIZE_M:
        return historic
    if tourism == "artwork":
        return "artwork"
    if historic == "castle" or tourism == "attraction":
        return "other" if _truthy(_get(row, "wikidata")) or _get_height(row) else None
    return "other" if _get_height(row) else None      # viewpoints, ruins, dig sites


def _get_height(row) -> float | None:
    return _parse_metres(_get(row, "height"))


def monument_size(row) -> tuple[float, float]:
    """(height, footprint radius) in metres for a standalone attraction."""
    kind = monument_kind(row) or "other"
    height, radius = MONUMENT_SIZE_M[kind]
    if kind not in ("artwork", "memorial", "other") and _truthy(_get(row, "wikidata")):
        height, radius = max(height, NOTABLE_MONUMENT_M[0]), max(radius, NOTABLE_MONUMENT_M[1])
    real = _get_height(row)
    if real and 0 < real <= MAX_REAL_HEIGHT_M:
        height, radius = real, max(radius, min(real * 0.12, 8.0))
    return height, radius


def estimate_heights(work: gpd.GeoDataFrame, tops: list) -> list[float]:
    """Fill in missing heights from similar buildings nearby.

    A building without a height gets the median of its nearest neighbours of
    similar size that do have one: a block of five-storey buildings with one
    unmapped lot is filled with a five-storey building. Garages and sheds use
    their typical height, and so does anything with too few neighbours to go by.
    """
    known = np.array([t is not None for t in tops])
    if known.all():
        return list(tops)
    geoms = np.asarray(work.geometry.values, dtype=object)
    points, areas = shapely.centroid(geoms), np.maximum(shapely.area(geoms), 1.0)
    kinds = [_kind(row) for _, row in work.iterrows()]
    ordinary = np.array([k not in SMALL_BUILDINGS for k in kinds])
    pool = np.flatnonzero(known & ordinary)
    pool_h = np.array([tops[i] for i in pool], dtype=float)
    tree = shapely.STRtree(points[pool]) if len(pool) else None

    out = list(tops)
    for i in np.flatnonzero(~known):
        area = areas[i]
        typical = TYPICAL_HEIGHT_M.get(kinds[i])
        if typical is None:
            typical = 3.0 if area < 35 else 7.0 if area < 200 else 10.0 if area < 1000 else 12.0
        elif kinds[i] in SMALL_BUILDINGS:
            out[i] = typical
            continue
        if tree is not None and area >= 35:
            near = tree.query(points[i], predicate="dwithin", distance=NEIGHBOUR_RADIUS_M)
            ratio = areas[pool[near]] / area
            near = near[(ratio > 1 / 3) & (ratio < 3)]
            if len(near) >= 3:
                order = np.argsort(shapely.distance(points[pool[near]], points[i]))[:9]
                out[i] = float(np.median(pool_h[near[order]]))
                continue
        out[i] = typical
    return out


def is_landmark(row, top_m: float) -> bool:
    """Heuristic: is this a recognisable attraction worth a detailed model?"""
    if any(_truthy(_get(row, k)) for k in LANDMARK_TAG_KEYS):
        return True
    mm = _first(_get(row, "man_made"))
    if isinstance(mm, str) and mm.strip().lower() in LANDMARK_MANMADE:
        return True
    bval = _first(_get(row, "building"))
    if isinstance(bval, str) and bval.strip().lower() in LANDMARK_BUILDING_VALUES:
        return True
    if top_m >= LANDMARK_ANY_HEIGHT_M:
        return True
    if top_m >= LANDMARK_NAMED_HEIGHT_M and _truthy(_get(row, "name")):
        return True
    return False


# ---------------------------------------------------------------------------
# Line -> polygon buffering for land features
# ---------------------------------------------------------------------------
def _buffer_layer(gdf: gpd.GeoDataFrame, width_for_row, default_width: float):
    if gdf is None or gdf.empty:
        return None
    pieces = []
    for _, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty or _is_buried(row):
            continue
        gtype = geom.geom_type
        if gtype in ("LineString", "MultiLineString"):
            width = width_for_row(row) or default_width
            pieces.append(geom.buffer(width / 2.0, cap_style=2, join_style=1))
        elif gtype in ("Polygon", "MultiPolygon"):
            cleaned = geom.buffer(0)
            if not cleaned.is_empty:
                pieces.append(cleaned)
    if not pieces:
        return None
    merged = unary_union(pieces)
    return merged if not merged.is_empty else None


def _is_buried(row) -> bool:
    """Tunnels, culverts and underground structures: nothing to see from above."""
    tunnel = _kind(row, "tunnel")
    if tunnel and tunnel != "building_passage":
        return True
    if _kind(row, "location") == "underground":
        return True
    layer = _parse_float(_get(row, "layer"))
    return layer is not None and layer < 0 and _truthy(_get(row, "building"))


def _road_width(row) -> float:
    """Mapped width, else lane count, else the typical width for the road's class."""
    typical = ROAD_WIDTH_M.get(_first(_get(row, "highway")), ROAD_WIDTH_DEFAULT_M)
    width = _parse_metres(_get(row, "width"))
    if width is None:
        lanes = _parse_float(_get(row, "lanes"))
        width = lanes * LANE_WIDTH_M if lanes else None
    # Bad tags exist: stay within sight of what this class of road looks like.
    return min(max(width, typical * 0.5), max(typical * 2.5, 12.0)) if width else typical


def _iter_lines(geom):
    """Yield LineStrings from any Line/MultiLine/GeometryCollection."""
    if geom is None or geom.is_empty:
        return
    if geom.geom_type == "LineString":
        yield geom
    elif geom.geom_type in ("MultiLineString", "GeometryCollection"):
        for g in geom.geoms:
            yield from _iter_lines(g)


def _build_roads(gdf: gpd.GeoDataFrame, min_rank: int):
    """Filter roads by importance and split bridges out.

    Returns ``(roads_geom, bridge_lines)`` where ``roads_geom`` is a buffered
    polygon in metres (or None) and ``bridge_lines`` is a list of
    ``(LineString, width_m)`` centrelines — kept as lines so the mesh stage can
    build a real elevated deck with piers. Tiny paths are dropped entirely.
    """
    if gdf is None or gdf.empty:
        return None, []
    road_pieces, bridge_lines, bridge_polys = [], [], []
    for _, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        hw = _first(_get(row, "highway"))
        rank = ROAD_CLASS_RANK.get(hw)
        if rank is None or rank < min_rank:
            continue
        if _is_buried(row):
            continue                             # tunnels don't show on the surface
        width = _road_width(row)
        gtype = geom.geom_type
        is_bridge = _truthy(_get(row, "bridge")) and rank >= BRIDGE_MIN_RANK
        # Short overpasses stay part of the road network (flush, no separate deck)
        # so highways don't pop up/down and the road ribbon stays one clean solid.
        if is_bridge and gtype in ("LineString", "MultiLineString") and geom.length < BRIDGE_MIN_ELEVATED_M:
            is_bridge = False

        if gtype in ("LineString", "MultiLineString"):
            if is_bridge:
                structure = _first(_get(row, "bridge:structure"))
                structure = str(structure).strip().lower() if _truthy(structure) else None
                for seg in _iter_lines(geom):
                    bridge_lines.append((seg, width, structure))
                bridge_polys.append(geom.buffer(width / 2.0, cap_style=2, join_style=1))
            else:
                road_pieces.append(geom.buffer(width / 2.0, cap_style=2, join_style=1))
        elif gtype in ("Polygon", "MultiPolygon"):
            road_pieces.append(geom.buffer(0))   # area road/pedestrian square

    roads_geom = unary_union(road_pieces) if road_pieces else None
    # Don't draw the flat road under a bridge deck.
    if roads_geom is not None and bridge_polys:
        roads_geom = roads_geom.difference(unary_union(bridge_polys))
        if roads_geom.is_empty:
            roads_geom = None
    return roads_geom, bridge_lines


def _water_width(row) -> float:
    ww = _get(row, "waterway")
    if isinstance(ww, list):
        ww = ww[0] if ww else None
    width = _parse_metres(_get(row, "width"))
    if width and 0.5 <= width <= 500:
        return width
    return WATERWAY_WIDTH_M.get(ww, WATERWAY_WIDTH_DEFAULT_M)


def sea_polygon(md: MapData):
    """The sea inside the fetched square, built from OSM's coastline, or None.

    OSM maps only the shoreline, drawn with land on its left. The lines cut the
    square into regions; a region is sea when the shoreline around it has it on
    the right-hand side.
    """
    coast = getattr(md, "coastline", None)
    if coast is None or coast.empty:
        return None
    cx, cy = project_center(md.center_latlon, md.utm_crs)
    r = md.radius_m
    square = box(cx - r, cy - r, cx + r, cy + r)
    lines = []
    for geom in coast.geometry:
        if geom is None or geom.is_empty:
            continue
        for part in getattr(geom, "geoms", [geom]):
            if part.geom_type == "Polygon":
                lines.append(shapely.LineString(part.exterior.coords))
            elif part.geom_type == "LineString":
                lines.append(part)
    inside = [ln for g in lines for ln in _iter_lines(g.intersection(square))]
    if not inside:
        return None
    noded = unary_union([square.exterior, *inside])
    regions = [g for g in shapely.polygonize([noded]).geoms if g.area > 1.0]

    # Sample both sides of the shoreline, segment by segment.
    starts, ends = [], []
    for line in lines:
        xy = shapely.get_coordinates(shapely.segmentize(line, 25.0))
        starts.append(xy[:-1])
        ends.append(xy[1:])
    a, b = np.vstack(starts), np.vstack(ends)
    length = np.linalg.norm(b - a, axis=1)
    keep = length > 0.01
    a, b, length = a[keep], b[keep], length[keep]
    mid = (a + b) / 2
    normal = np.column_stack([b[:, 1] - a[:, 1], a[:, 0] - b[:, 0]]) / length[:, None]
    right_pt, left_pt = mid + normal * 0.2, mid - normal * 0.2
    sea = []
    for region in regions:
        shapely.prepare(region)
        right = length[shapely.contains_xy(region, right_pt)].sum()
        left = length[shapely.contains_xy(region, left_pt)].sum()
        if right > 4 * left:                     # clear-cut only: gaps in the data stay land
            sea.append(region)
    return unary_union(sea) if sea else None


def pier_polygon(md: MapData):
    """Piers and breakwaters as polygons (lines get a typical width), or None."""
    return _buffer_layer(getattr(md, "piers", None),
                         lambda row: _parse_metres(_get(row, "width")), 5.0)


# ---------------------------------------------------------------------------
# Small geometry utilities
# ---------------------------------------------------------------------------
def _robust_union(geoms):
    """Union that survives self-intersecting OSM outlines."""
    valid = shapely.make_valid(np.asarray(list(geoms), dtype=object))
    try:
        return shapely.union_all(valid)
    except shapely.errors.GEOSException:
        return shapely.union_all(valid, grid_size=0.01)


def _only_polygons(geom):
    if geom is None or geom.is_empty:
        return None
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    if geom.geom_type == "GeometryCollection":
        polys = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
        return unary_union(polys) if polys else None
    return None


def _open_min_feature(geom, min_mm: float):
    """Drop parts of a mm-space polygon thinner than ``min_mm`` (unprintable).

    A morphological opening (erode by half the min thickness, then dilate back)
    deletes hairline slivers/spikes while leaving anything at or above the
    threshold intact. Returns None if nothing printable remains.
    """
    if geom is None or geom.is_empty or min_mm <= 0:
        return geom
    try:
        opened = geom.buffer(-min_mm / 2.0, join_style=2).buffer(min_mm / 2.0, join_style=2)
    except Exception:  # noqa: BLE001
        return geom
    opened = _only_polygons(opened)
    return opened if (opened is not None and not opened.is_empty) else None


def height_scale(tallest_m: float, wanted: float, cap_mm: float) -> float:
    """Printed millimetres per real metre of height: ONE value for the whole map.

    If the tallest building would pass ``cap_mm``, everything is lowered by the
    same factor, so a building twice as tall in reality always prints twice as tall.
    """
    if cap_mm <= 0 or tallest_m * wanted <= cap_mm:
        return wanted
    return cap_mm / tallest_m


def _to_tile_mm(geom, tcx_m: float, tcy_m: float, scale: float):
    if geom is None or geom.is_empty:
        return None
    g = shp_translate(geom, xoff=-tcx_m, yoff=-tcy_m)
    g = shp_scale(g, xfact=scale, yfact=scale, origin=(0, 0))
    return g if not g.is_empty else None


def _crop(geom, tile_box):
    if geom is None or geom.is_empty:
        return None
    return _only_polygons(geom.intersection(tile_box))


def _bridge_lines_to_tile(bridge_lines, tile_box, tcx, tcy, scale):
    """Crop bridge centrelines to a tile -> (LineString_mm, width_mm, structure)."""
    out = []
    for line, width_m, structure in bridge_lines:
        if line is None or line.is_empty:
            continue
        clipped = line.intersection(tile_box)
        for seg in _iter_lines(clipped):
            seg_mm = _to_tile_mm(seg, tcx, tcy, scale)
            if seg_mm is not None and seg_mm.length > 1.0:
                out.append((seg_mm, width_m * scale, structure))
    return out


# ---------------------------------------------------------------------------
# Building classification: bulk prisms vs detailed landmark/part pieces
# ---------------------------------------------------------------------------
def _landmark_key(qid, name, fallback: str) -> str:
    """NaN/None-safe landmark group key (a bare ``x or y`` mishandles float NaN)."""
    if _truthy(qid):
        return str(qid)
    if _truthy(name):
        return f"name:{name}"
    return fallback


def _default_rise_m(shape: str, raw: str, half_width: float, body: float) -> float:
    """Typical roof height (metres) for a shape on a building this wide."""
    if shape == "pyramidal":
        rise = body * 0.55 if raw in ("spire", "cone", "conical") else half_width * 0.7
    else:
        rise = half_width * {"dome": 1.0, "onion": 1.3, "round": 0.6, "gambrel": 0.8,
                             "skillion": 0.35}.get(shape, 0.6)
        if shape == "mansard":
            rise = min(max(rise, 2.5), 4.0)
    return min(rise, body * 0.6)


def _local_roofs(work: gpd.GeoDataFrame) -> dict[str, str | None]:
    """The usual roof per building type here, learned from the buildings that have one mapped."""
    if "roof:shape" not in work.columns or "building" not in work.columns:
        return {}
    shapes: dict[str, list] = defaultdict(list)
    for kind, shape in zip(work["building"], work["roof:shape"]):
        shape = roof_shape_of(shape)
        if shape and _truthy(kind):
            shapes[str(_first(kind)).lower()].append(roofs.SHAPE_ALIASES.get(shape))
    out: dict[str, str | None] = {}
    for kind, seen in shapes.items():
        common = max(set(seen), key=seen.count)
        needed = 20 if kind == "yes" else 5
        if len(seen) >= needed and seen.count(common) >= 0.6 * len(seen):
            out[kind] = common
    return out


def _annotate(buildings: gpd.GeoDataFrame, level: dict, roof_mode: str) -> gpd.GeoDataFrame:
    """Add per-row geometry/identity/height/roof columns used by all later stages."""
    want_landmarks = level["landmarks"]
    work = buildings.copy()
    rows = [row for _, row in work.iterrows()]
    attraction = [is_attraction(row) for row in rows]
    is_part = [_truthy(_get(r, "building:part")) and not _truthy(_get(r, "building")) for r in rows]
    by_type = _storey_heights(rows)
    storey = [by_type[_kind(r, "building") in TALL_STOREY_TYPES] for r in rows]
    mapped = [monument_size(r)[0] if a else mapped_height(r, m)
              for r, a, m in zip(rows, attraction, storey)]

    # Estimates look at whole buildings only; a part without a height is settled
    # later from the building it belongs to.
    tops = list(mapped)
    whole = [i for i, part in enumerate(is_part) if not part and not attraction[i]]
    if whole:
        for i, top in zip(whole, estimate_heights(work.iloc[whole], [mapped[i] for i in whole])):
            tops[i] = top

    draw_roofs = want_landmarks and roof_mode != "Flat"
    usual = _local_roofs(work) if roof_mode == ROOF_MODES[0] else {}
    cols = {k: [] for k in ("zb_m", "zt_m", "_landmark", "lm_qid", "lm_name",
                            "roof_shape", "roof_frac", "roof_dir", "roof_across")}
    for i, row in enumerate(rows):
        bottom = mapped_bottom(row, storey[i])
        top = tops[i]
        if top is None or top <= bottom:
            top = bottom + (LEVEL_HEIGHT_M if is_part[i] else 6.0)
        shape, frac = None, 0.0
        if draw_roofs:
            raw = roof_shape_of(_get(row, "roof:shape"))
            if raw is not None:
                shape = roofs.SHAPE_ALIASES.get(raw)
            elif attraction[i]:
                raw = shape = "pyramidal"        # a tapered marker reads as a monument
            elif roof_mode == ROOF_MODES[0] and not is_part[i]:
                kind = _kind(row, "building")
                area = row.geometry.area
                if kind in usual:
                    shape = usual[kind] if area < 600 else None
                elif kind in PITCHED_TYPES and area < (3000 if kind in ("church", "chapel") else 500):
                    shape = "gabled"
                raw = shape
        if shape is not None:
            frame = roofs.footprint_frame(row.geometry)
            rise = _parse_metres(_get(row, "roof:height"))
            if frame is None:
                shape = None
            else:
                if not rise or rise <= 0:
                    levels = _parse_float(_get(row, "roof:levels"))
                    from_levels = _parse_metres(_get(row, "height")) is None and mapped[i] is not None
                    rise = (levels * storey[i] if levels and levels > 0
                            else _default_rise_m(shape, raw, frame[3], top - bottom))
                    if from_levels and not levels and not attraction[i]:
                        top += rise              # building:levels stops at the eaves
                frac = min(rise / (top - bottom), 1.0 if is_part[i] else 0.9)
        cols["zb_m"].append(bottom)
        cols["zt_m"].append(top)
        cols["_landmark"].append(want_landmarks and is_landmark(row, top))
        cols["lm_qid"].append(wikidata_qid(_get(row, "wikidata")))
        cols["lm_name"].append(clean_name(_get(row, "name")))
        cols["roof_shape"].append(shape)
        cols["roof_frac"].append(frac)
        cols["roof_dir"].append(_compass_degrees(_get(row, "roof:direction")))
        cols["roof_across"].append(_kind(row, "roof:orientation") == "across")
    for k, v in cols.items():
        work[k] = v
    work["_is_part"] = is_part
    work["_mapped"] = [m is not None for m in mapped]
    work["_attraction"] = attraction
    return work


_COMPASS = ["n", "nne", "ne", "ene", "e", "ese", "se", "sse",
            "s", "ssw", "sw", "wsw", "w", "wnw", "nw", "nnw"]


def _compass_degrees(value) -> float | None:
    """roof:direction as degrees, from '135' or 'SE'."""
    text = str(_first(value)).strip().lower() if _truthy(value) or value == 0 else ""
    if text in _COMPASS:
        return _COMPASS.index(text) * 22.5
    return _parse_float(text) if text else None


def _group_parts(parts: gpd.GeoDataFrame, outlines: gpd.GeoDataFrame) -> list[tuple[object, list]]:
    """Match each 3D part to the building it lies in: [(outline index | None, part indices)].

    Parts inside no mapped building are grouped with the parts they touch.
    """
    p_geoms = shapely.make_valid(np.asarray(parts.geometry.values, dtype=object))
    owner: dict[object, list] = defaultdict(list)
    orphans = list(range(len(parts)))
    if len(outlines):
        o_geoms = shapely.make_valid(np.asarray(outlines.geometry.values, dtype=object))
        pi, oi = shapely.STRtree(o_geoms).query(p_geoms, predicate="intersects")
        overlap = shapely.area(shapely.intersection(p_geoms[pi], o_geoms[oi]))
        best: dict[int, tuple[float, int]] = {}
        for p, o, a in zip(pi.tolist(), oi.tolist(), overlap.tolist()):
            if a > best.get(p, (0.0, -1))[0]:
                best[p] = (a, o)
        orphans = []
        for p in range(len(parts)):
            area, o = best.get(p, (0.0, -1))
            if area >= 0.5 * p_geoms[p].area and area > 0:
                owner[outlines.index[o]].append(parts.index[p])
            else:
                orphans.append(p)
    groups = list(owner.items())
    if orphans:
        merged = _robust_union(p_geoms[orphans].tolist())
        clusters = np.asarray(list(getattr(merged, "geoms", [merged])), dtype=object)
        members = defaultdict(list)
        inner = shapely.point_on_surface(p_geoms[orphans])
        for k, c in zip(*shapely.STRtree(clusters).query(inner, predicate="intersects")):
            members[int(c)].append(parts.index[orphans[int(k)]])
        groups += [(None, m) for m in members.values()]
    return groups


def _classify_buildings(buildings: gpd.GeoDataFrame, level: dict, roof_mode: str):
    """Split buildings into (bulk_gdf, detail_gdf, (n_buildings, n_with_mapped_height)).

    bulk_gdf   : ordinary footprints -> binned simple prisms (``height_m``).
    detail_gdf : landmarks + 3D parts -> kept individually, tagged with a landmark
                 group key (``lm_key``) and the group's real top height
                 (``cluster_h_m``), so a tower's setbacks keep their proportions.

    A building with parts is drawn from its parts. Where they don't cover it
    completely, the uncovered area is kept as a lower block instead of leaving
    a hole in the city.
    """
    work = _annotate(buildings, level, roof_mode)
    real = ~work["_is_part"] & ~work["_attraction"]
    outlines, parts = work[~work["_is_part"]], work[work["_is_part"]]
    has_height = set(work.index[work["_mapped"] & real])

    work["cluster_h_m"] = work["zt_m"].astype(float)
    work["lm_key"] = pd.Series([None] * len(work), index=work.index, dtype=object)
    for idx, row in outlines.iterrows():
        if row["_landmark"]:
            work.at[idx, "lm_key"] = _landmark_key(row["lm_qid"], row["lm_name"], f"idx:{idx}")

    replaced: set = set()                        # outlines drawn from their parts
    leftovers: list[dict] = []
    for owner, members in (_group_parts(parts, outlines) if len(parts) else []):
        host = work.loc[owner] if owner is not None else None
        # A part without its own height reaches the top of its building.
        if host is not None and host["_mapped"]:
            for i in members:
                if not work.at[i, "_mapped"] and host["zt_m"] > work.at[i, "zb_m"]:
                    work.at[i, "zt_m"] = host["zt_m"]
        elif host is not None and any(work.at[i, "_mapped"] for i in members):
            has_height.add(owner)
        tops = [float(work.at[i, "zt_m"]) for i in members]
        h_real = max(tops + ([float(host["zt_m"])] if host is not None and host["_mapped"] else []))
        key = host["lm_key"] if host is not None and host["_landmark"] else None
        if host is not None and key is None and h_real >= LANDMARK_ANY_HEIGHT_M:
            key = _landmark_key(host["lm_qid"], host["lm_name"], f"idx:{owner}")
        for i in members:
            work.at[i, "cluster_h_m"] = h_real
            if key is not None:
                work.at[i, "lm_key"] = key
                work.at[i, "lm_qid"], work.at[i, "lm_name"] = host["lm_qid"], host["lm_name"]
        if host is None or not level["use_parts"]:
            continue
        replaced.add(owner)
        outline = shapely.make_valid(host.geometry)
        covered = _robust_union([work.at[i, "geometry"] for i in members])
        if outline.intersection(covered).area > 0.9 * outline.area:
            continue
        standing = [i for i in members if work.at[i, "zb_m"] < 1.0]
        rest = outline
        if standing:
            rest = outline.difference(_robust_union([work.at[i, "geometry"] for i in standing]))
        rest = _only_polygons(rest.buffer(-0.5, join_style=2).buffer(0.5, join_style=2))
        if rest is None or rest.area < max(5.0, 0.03 * outline.area):
            continue
        host_top = float(host["zt_m"])
        resting = [float(work.at[i, "zb_m"]) for i in members if work.at[i, "zb_m"] >= 1.0
                   and work.at[i, "geometry"].intersection(rest).area > 1.0]
        if resting:
            height = min(resting + [host_top])       # raised parts sit on it
        elif host["_mapped"] and max(tops) < 0.9 * host_top:
            height = host_top                        # no part reaches the mapped height
        else:
            height = min(tops + [host_top])
            if height > 30.0:                        # the unmapped podium of a tower
                height = min(host_top * 0.4, 20.0)
        leftovers.append({**host.to_dict(), "geometry": rest, "zb_m": 0.0, "zt_m": height,
                          "cluster_h_m": h_real, "lm_key": key, "roof_shape": None,
                          "roof_frac": 0.0, "_is_part": True})

    stats = (int(real.sum()), len(has_height))
    if not level["use_parts"]:
        bulk = work[~work["_is_part"]].copy()
        bulk["height_m"] = bulk["zt_m"]
        return bulk, work.iloc[0:0].copy(), stats

    drawn = ~work.index.isin(replaced)
    detail = work[work["_is_part"] | (work["_landmark"] & drawn)]
    bulk = work[~work["_is_part"] & ~work["_landmark"] & drawn].copy()
    if leftovers:
        detail = pd.concat([detail, pd.DataFrame(leftovers)], ignore_index=True)
    detail = gpd.GeoDataFrame(detail.copy(), geometry="geometry", crs=buildings.crs)
    bulk["height_m"] = bulk["zt_m"]
    return bulk, detail, stats


def _prepare_attractions(gdf: gpd.GeoDataFrame, buildings: gpd.GeoDataFrame):
    """Normalise non-building attractions into small footprints for the landmark path.

    Point attractions (statues/monuments) are buffered into a small footprint;
    polygon attractions are kept if not enormous. Attractions that overlap an
    existing building are dropped (that building already represents them).
    """
    if gdf is None or gdf.empty:
        return None

    geoms, keep = [], []
    for _, row in gdf.iterrows():
        g = row.geometry
        if g is None or g.is_empty:
            geoms.append(None)
            keep.append(False)
            continue
        gt = g.geom_type
        if monument_kind(row) is None or _is_buried(row):
            geoms.append(None)                  # plaques, murals, viewpoints: nothing to print
            keep.append(False)
            continue
        if gt in ("Point", "MultiPoint"):
            poly = g.buffer(monument_size(row)[1])
        elif gt in ("Polygon", "MultiPolygon"):
            poly = g.buffer(0)
            # Without a height, a large area is a square or a park, not a monument.
            limit = (MONUMENT_MAX_AREA_M2 if _get_height(row) or _kind(row, "man_made")
                     or _kind(row, "historic") == "monument" else 400.0)
            if poly.is_empty or poly.area > limit:
                geoms.append(None)
                keep.append(False)
                continue
        else:                                   # lines etc. aren't monuments
            geoms.append(None)
            keep.append(False)
            continue
        geoms.append(poly)
        keep.append(True)

    out = gdf.copy()
    out["geometry"] = geoms
    out = out[pd.Series(keep, index=gdf.index)]
    if out.empty:
        return None
    out = out.set_geometry("geometry")

    # Drop attractions already represented by a building footprint.
    if buildings is not None and not buildings.empty:
        try:
            joined = gpd.sjoin(out, buildings[["geometry"]], predicate="intersects", how="left")
            covered = joined.index[joined["index_right"].notna()].unique()
            out = out.drop(index=covered)
        except Exception:  # noqa: BLE001 - dedup is best-effort
            pass
    return out if not out.empty else None


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def prepare_tiles(
    map_data: MapData,
    preset: dict,
    z_mult: float,
    *,
    detail_level: str = DEFAULT_DETAIL_LEVEL,
    landmark_emphasis: float = 1.0,
    max_height_mm: float = DEFAULT_MAX_HEIGHT_MM,
    overall_exaggeration: float = 1.0,
    terrain=None,
    terrain_exaggeration: float = DEFAULT_TERRAIN_EXAGG,
    terrain_cap_mm: float = DEFAULT_TERRAIN_CAP_MM,
    include_water: bool = True,
    include_roads: bool = True,
    include_parks: bool = True,
    road_detail: str = DEFAULT_ROAD_DETAIL,
    min_feature_mm: float = DEFAULT_MIN_FEATURE_MM,
    roof_mode: str = DEFAULT_ROOF_MODE,
) -> list[TileGeom]:
    """Turn fetched OSM layers into a list of millimetre-space ``TileGeom`` tiles.

    Re-running with new ``z_mult`` / ``detail_level`` / ``landmark_emphasis``
    recomputes geometry only — it never touches the network.
    """
    level = DETAIL_LEVELS.get(detail_level, DETAIL_LEVELS[DEFAULT_DETAIL_LEVEL])
    cx, cy = project_center(map_data.center_latlon, map_data.utm_crs)

    # --- Buildings (+ standalone attractions): classify, recentre, simplify ----
    buildings = map_data.buildings
    buildings = buildings[buildings.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    buildings = buildings[[not _is_buried(row) for _, row in buildings.iterrows()]]
    attractions = _prepare_attractions(getattr(map_data, "attractions", None), buildings)
    # Merge with a fresh unique index (ignore_index) and drop duplicate column
    # labels — real OSM data can repeat both, which otherwise makes scalar lookups
    # return a Series (and collapses distinct landmarks that share an osmid).
    frames = [f for f in (buildings, attractions) if f is not None and not f.empty]
    if frames:
        buildings = pd.concat(frames, ignore_index=True)
        buildings = buildings.loc[:, ~buildings.columns.duplicated()]
        buildings = gpd.GeoDataFrame(buildings, geometry="geometry", crs=map_data.utm_crs)
    bulk = detail = None
    stats = (0, 0)
    if not buildings.empty:
        bulk, detail, stats = _classify_buildings(buildings, level, roof_mode)
        for gdf, tol in ((bulk, level["simplify_bulk"]), (detail, level["simplify_detail"])):
            if gdf is not None and not gdf.empty:
                geom = gdf.geometry.buffer(0).translate(xoff=-cx, yoff=-cy)
                if tol and tol > 0:
                    geom = geom.simplify(tol, preserve_topology=True)
                gdf.set_geometry(geom, inplace=True)
                # Kept whole through the crop, so roofs line up across tile seams.
                gdf["_whole"] = list(gdf.geometry)

    # --- Land features: buffer to polygons, recentre (metres) -----------------
    water_geom = _buffer_layer(map_data.water, _water_width, WATERWAY_WIDTH_DEFAULT_M) if include_water else None
    if include_roads:
        min_rank = ROAD_DETAIL_LEVELS.get(road_detail, ROAD_DETAIL_LEVELS[DEFAULT_ROAD_DETAIL])
        roads_geom, bridge_lines = _build_roads(map_data.roads, min_rank)
    else:
        roads_geom, bridge_lines = None, []
    parks_geom = _buffer_layer(map_data.parks, lambda r: None, 0.0) if include_parks else None
    if include_water:
        sea = sea_polygon(map_data)
        if sea is not None:
            water_geom = sea if water_geom is None else unary_union([water_geom, sea])
    if water_geom is not None:
        # Anything standing in the water keeps solid ground under it.
        solid = [g for g in (pier_polygon(map_data), roads_geom) if g is not None]
        geoms = np.asarray(buildings.geometry.values, dtype=object)
        solid += list(geoms[shapely.STRtree(geoms).query(water_geom, predicate="intersects")]) if len(geoms) else []
        if solid:
            water_geom = _only_polygons(shapely.make_valid(water_geom).difference(_robust_union(solid)))
    if parks_geom is not None:
        # Park pads are taller than roads: cut roads, paths and ponds out of them.
        for other in (roads_geom, water_geom):
            if other is not None and parks_geom is not None:
                parks_geom = _only_polygons(
                    shapely.make_valid(parks_geom).difference(shapely.make_valid(other)))
    water_geom = shp_translate(water_geom, -cx, -cy) if water_geom is not None else None
    roads_geom = shp_translate(roads_geom, -cx, -cy) if roads_geom is not None else None
    parks_geom = shp_translate(parks_geom, -cx, -cy) if parks_geom is not None else None
    bridge_lines = [(shp_translate(line, -cx, -cy), w, s) for line, w, s in bridge_lines]

    # --- Crop-box geometry sized to the preset's physical aspect ratio --------
    full_w_mm, full_h_mm = preset["size_mm"]
    radius = map_data.radius_m
    aspect = full_w_mm / full_h_mm
    if aspect >= 1.0:
        half_w_m, half_h_m = radius, radius / aspect
    else:
        half_w_m, half_h_m = radius * aspect, radius
    scale = full_w_mm / (2.0 * half_w_m)          # mm per metre (uniform)

    tiles_x, tiles_y = preset["tiles"]
    tile_w_m = (2.0 * half_w_m) / tiles_x
    tile_h_m = (2.0 * half_h_m) / tiles_y
    tile_w_mm, tile_h_mm = preset["tile_size_mm"]

    overall = max(0.0, overall_exaggeration)
    # One height scale for every building, landmark and part on every tile, set
    # by the tallest building inside the frame.
    crop = box(-half_w_m, -half_h_m, half_w_m, half_h_m)
    tallest, tallest_m, tallest_name = 0.0, 0.0, None
    emphasis = max(0.0, landmark_emphasis)
    for gdf, column, mult in ((bulk, "height_m", 1.0), (detail, "cluster_h_m", emphasis)):
        if gdf is not None and not gdf.empty:
            inside = gdf[gdf.intersects(crop)]
            if len(inside):
                row = inside.iloc[int(np.argmax(inside[column].to_numpy(dtype=float)))]
                if float(row[column]) * mult > tallest:
                    tallest_m = float(row[column])
                    tallest, tallest_name = tallest_m * mult, clean_name(row.get("lm_name"))
    mm_per_m = height_scale(tallest, z_mult * scale, max_height_mm)
    if detail is not None and not detail.empty:
        detail = _assign_detail_heights(detail, overall * mm_per_m * emphasis)

    # With terrain, buildings are draped onto the surface individually, so we must
    # not union footprints into shared height bins (each needs its own ground).
    use_terrain = terrain is not None
    elev_ref = terrain.elev_min if use_terrain else 0.0

    results: list[TileGeom] = []
    for j in range(tiles_y):
        for i in range(tiles_x):
            tcx = -half_w_m + tile_w_m * (i + 0.5)
            tcy = half_h_m - tile_h_m * (j + 0.5)
            tile_box = box(
                tcx - tile_w_m / 2.0, tcy - tile_h_m / 2.0,
                tcx + tile_w_m / 2.0, tcy + tile_h_m / 2.0,
            )

            name = "tile" if (tiles_x * tiles_y) == 1 else f"tile_r{j}_c{i}"
            tile = TileGeom(
                name=name,
                size_w_mm=tile_w_mm, size_h_mm=tile_h_mm, base_mm=preset["base_mm"],
                buildings_total=stats[0], heights_mapped=stats[1],
                vertical_x=overall * mm_per_m / scale, wanted_x=overall * z_mult,
                tallest_m=tallest_m, tallest_name=tallest_name,
                water=_open_min_feature(_to_tile_mm(_crop(water_geom, tile_box), tcx, tcy, scale), min_feature_mm),
                roads=_open_min_feature(_to_tile_mm(_crop(roads_geom, tile_box), tcx, tcy, scale), min_feature_mm),
                parks=_open_min_feature(_to_tile_mm(_crop(parks_geom, tile_box), tcx, tcy, scale), min_feature_mm),
            )
            tile.bridges = _bridge_lines_to_tile(bridge_lines, tile_box, tcx, tcy, scale)

            if use_terrain:
                tile.terrain = terrain_mod.build_tile_terrain(
                    terrain, tcx_m=tcx, tcy_m=tcy, scale=scale,
                    tile_w_mm=tile_w_mm, tile_h_mm=tile_h_mm, base_mm=preset["base_mm"],
                    elev_ref=elev_ref, exaggeration=terrain_exaggeration,
                    cap_mm=terrain_cap_mm, res=TERRAIN_TILE_RES,
                )

            if bulk is not None and not bulk.empty:
                in_tile = gpd.clip(bulk, tile_box)
                in_tile = in_tile[in_tile.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
                tile.building_bins, roofed = _bin_buildings(
                    in_tile, tcx, tcy, scale, overall * mm_per_m,
                    min_feature_mm, union=not use_terrain)
                tile.detail_buildings = [piece for piece, _ in roofed]
                tile.detail_roofs = [roof for _, roof in roofed]

            if detail is not None and not detail.empty:
                in_tile = gpd.clip(detail, tile_box)
                in_tile = in_tile[in_tile.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
                generic, generic_roofs, records = _build_tile_detail(
                    in_tile, tcx, tcy, scale, min_feature_mm)
                tile.detail_buildings += generic
                tile.detail_roofs += generic_roofs
                tile.landmarks = records

            tile.grounded_count = _ground_floating_parts(tile)
            results.append(tile)

    return results


# Raised parts touching within this distance / height gap count as connected.
SUPPORT_TOL_MM = 0.15


def _ground_floating_parts(tile: TileGeom, tol: float = SUPPORT_TOL_MM) -> int:
    """Extend any raised building part that floats in mid-air down to the base.

    OSM ``building:part`` pieces can start high up (``min_height``): sky-bridges,
    overhangs, upper tower sections. When whatever holds them up is missing —
    unmapped, cropped at the tile edge, or removed by the min-feature filter —
    they print as floating islands. Here every solid is a node; two solids are
    connected when their footprints touch (within ``tol``) and their height
    ranges overlap. Anything not connected to a solid standing on the base is
    floating: for each floating cluster, its lowest piece(s) are extended down
    to the base (the rest of the cluster then rests on them). Real sky-bridges
    between towers stay bridges. Returns how many pieces were extended.
    """
    from shapely import STRtree

    # node: [z_bottom, z_top, geom, where]; where = ("d", i) | ("w", lm_i, k) | None
    nodes: list[list] = []
    for height_mm, geom in tile.building_bins:
        for poly in getattr(geom, "geoms", [geom]):
            if poly is not None and not poly.is_empty:
                nodes.append([0.0, height_mm, poly, None])
    for i, (zb, zt, g) in enumerate(tile.detail_buildings):
        if g is not None and not g.is_empty:
            nodes.append([zb, zt, g, ("d", i)])
    for li, lm in enumerate(tile.landmarks):
        for k, (zb, zt, g) in enumerate(lm.wall_pieces):
            if g is not None and not g.is_empty:
                nodes.append([zb, zt, g, ("w", li, k)])
    if not nodes or all(n[0] <= tol for n in nodes):
        return 0

    tree = STRtree([n[2] for n in nodes])
    neighbours: list[list[int]] = [[] for _ in nodes]
    for a, n in enumerate(nodes):
        for b in tree.query(n[2], predicate="dwithin", distance=tol):
            b = int(b)
            if b != a and nodes[b][0] <= n[1] + tol and n[0] <= nodes[b][1] + tol:
                neighbours[a].append(b)

    supported = [n[0] <= tol for n in nodes]
    stack = [i for i, ok in enumerate(supported) if ok]
    while stack:
        u = stack.pop()
        for v in neighbours[u]:
            if not supported[v]:
                supported[v] = True
                stack.append(v)

    extended = 0
    seen = list(supported)
    for start in range(len(nodes)):
        if seen[start]:
            continue
        # One floating cluster.
        cluster, stack = [], [start]
        seen[start] = True
        while stack:
            u = stack.pop()
            cluster.append(u)
            for v in neighbours[u]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        low = min(nodes[i][0] for i in cluster)
        for i in cluster:
            if nodes[i][0] <= low + tol:
                nodes[i][0] = 0.0
                extended += 1

    for zb, zt, g, where in nodes:
        if where is None:
            continue
        if where[0] == "d":
            tile.detail_buildings[where[1]] = (zb, zt, g)
        else:
            tile.landmarks[where[1]].wall_pieces[where[2]] = (zb, zt, g)
    return extended


def _roof_spec(row, height_mm: float, tcx, tcy, scale) -> RoofSpec | None:
    """The roof for one row, or None when flat or too low to see in a print."""
    shape, frac = row.get("roof_shape"), _as_float(row.get("roof_frac"))
    if not _truthy(shape) or frac * height_mm < MIN_ROOF_MM:
        return None
    whole = _to_tile_mm(row.get("_whole"), tcx, tcy, scale)
    if whole is not None and whole.geom_type == "MultiPolygon" and len(whole.geoms) == 1:
        whole = whole.geoms[0]
    if whole is None or whole.geom_type != "Polygon":
        return None
    direction = row.get("roof_dir")
    return RoofSpec(shape=str(shape), rise_mm=frac * height_mm, whole=whole,
                    direction=None if direction is None or pd.isna(direction) else float(direction),
                    across=bool(row.get("roof_across")))


def _bin_buildings(in_tile: gpd.GeoDataFrame, tcx, tcy, scale, mm_per_m,
                   min_feature_mm=DEFAULT_MIN_FEATURE_MM, union=True):
    """Bulk buildings as ([(height_mm, geometry)], [((0, top_mm, geometry), RoofSpec)]).

    ``union=True`` merges overlapping footprints per height bin (flat base, kills
    internal faces). ``union=False`` keeps each building separate — required for
    terrain, where every building is draped onto its own ground elevation.
    Buildings with a visible roof are always kept separate (second list).
    Footprints thinner than ``min_feature_mm`` are dropped as unprintable.
    """
    entries, roofed = [], []
    bins: dict[float, list] = {}
    for _, row in in_tile.iterrows():
        geom = _to_tile_mm(row.geometry, tcx, tcy, scale)
        if geom is None:
            continue
        height_mm = max(MIN_BUILDING_MM, _as_float(row.get("height_m")) * mm_per_m)
        roof = _roof_spec(row, height_mm, tcx, tcy, scale)
        if roof is not None:
            geom = _open_min_feature(geom, min_feature_mm)
            if geom is not None:
                roofed.append(((0.0, height_mm, geom), roof))
            continue
        key = max(MIN_BUILDING_MM, round(round(height_mm / HEIGHT_BIN_MM) * HEIGHT_BIN_MM, 3))
        if union:
            bins.setdefault(key, []).append(geom)
        else:
            geom = _open_min_feature(geom, min_feature_mm)
            if geom is not None:
                entries.append((key, geom))
    for height_mm, geoms in sorted(bins.items()):
        merged = _open_min_feature(_only_polygons(unary_union(geoms)), min_feature_mm)
        if merged is not None and not merged.is_empty:
            entries.append((height_mm, merged))
    return entries, roofed


def _assign_detail_heights(detail: gpd.GeoDataFrame, mm_per_m: float):
    """Add printed ``pz_b`` / ``pz_t`` (mm), on the same scale as every other building."""
    detail = detail.copy()
    detail["pz_b"] = detail["zb_m"].astype(float).clip(lower=0.0) * mm_per_m
    detail["pz_t"] = detail["zt_m"].astype(float) * mm_per_m
    return detail


def _printable_spire(geom):
    """Widen a spire or mast that is too thin for a nozzle to lay down."""
    if geom is None or geom.is_empty or geom.geom_type != "Polygon" or geom.area > 9 * MIN_SPIRE_MM ** 2:
        return geom
    frame = roofs.footprint_frame(geom)
    if frame is None:
        return geom
    long_side, short_side = 2 * frame[2], 2 * frame[3]
    if short_side >= MIN_SPIRE_MM or long_side > 3 * MIN_SPIRE_MM:
        return geom
    return geom.buffer((MIN_SPIRE_MM - short_side) / 2, join_style=2)


def _build_tile_detail(in_tile: gpd.GeoDataFrame, tcx, tcy, scale, min_feature_mm=DEFAULT_MIN_FEATURE_MM):
    """Split cropped detail rows into generic part-pieces and landmark records.

    Returns (generic_pieces, generic_roofs, landmark_records) where generic_pieces is a list of
    ``(z_bottom_mm, z_top_mm, geom)`` and landmark_records is a list of
    ``LandmarkRecord`` (walls + optional procedural roof, ready for model injection).
    """
    if in_tile.empty:
        return [], [], []

    generic_roofs: list = []
    generic: list[tuple[float, float, object]] = []
    groups: dict[str, dict] = {}
    for _, row in in_tile.iterrows():
        geom = _open_min_feature(_printable_spire(_to_tile_mm(row.geometry, tcx, tcy, scale)),
                                 min_feature_mm)
        if geom is None:
            continue
        zb = max(0.0, _as_float(row.get("pz_b")))
        zt = _as_float(row.get("pz_t"))
        if zt - zb < MIN_PART_MM:
            zt = zb + MIN_PART_MM
        roof = _roof_spec(row, zt - zb, tcx, tcy, scale)
        if roof is not None:
            roof.whole = _printable_spire(roof.whole)

        key = row.get("lm_key")
        if key is None or (isinstance(key, float) and pd.isna(key)):
            generic.append((zb, zt, geom))
            generic_roofs.append(roof)
            continue

        g = groups.get(key)
        if g is None:
            qid = row.get("lm_qid")
            name = row.get("lm_name")
            g = {"geoms": [], "pieces": [], "roofs": [], "zt_max": 0.0,
                 "vertical_x": _as_float(row.get("pz_t")) / max(_as_float(row.get("zt_m")) * scale, 1e-9),
                 "qid": str(qid) if _truthy(qid) else None,
                 "name": str(name) if _truthy(name) else None}
            groups[key] = g
        g["geoms"].append(geom)
        g["pieces"].append((zb, zt, geom))
        g["roofs"].append(roof)
        g["zt_max"] = max(g["zt_max"], zt)

    records: list[LandmarkRecord] = []
    for key, g in groups.items():
        footprint = _only_polygons(unary_union(g["geoms"]))
        if footprint is None or footprint.is_empty:
            continue
        minx, miny, maxx, maxy = footprint.bounds
        centroid = footprint.centroid
        height = g["zt_max"]

        records.append(LandmarkRecord(
            key=str(key), name=g["name"], qid=g["qid"],
            centroid_mm=(float(centroid.x), float(centroid.y)),
            target_height_mm=float(height),
            max_footprint_mm=float(max(maxx - minx, maxy - miny)),
            vertical_x=g["vertical_x"], footprint_mm=footprint, wall_pieces=g["pieces"], piece_roofs=g["roofs"],
        ))
    return generic, generic_roofs, records
