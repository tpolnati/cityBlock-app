"""OSM data retrieval, validation, and projection for LuminaMaps.

This module is the *only* place that talks to the internet (via osmnx /
Overpass). Everything here is wrapped in Streamlit caching so that touching a
UI slider in app.py never re-triggers a network download — the heavy fetch is
keyed purely on (latitude, longitude, radius).

Design notes
------------
* osmnx 2.x API is assumed (``ox.features_from_point`` / ``ox.geocode`` /
  ``ox.projection``).
* All geometry is projected into a *single* dynamically-chosen local UTM CRS so
  that buildings, water, roads and parks stay perfectly aligned and are in
  metres (the unit we later scale down to millimetres for printing).
* Failures for any one feature layer are non-fatal: an empty GeoDataFrame is
  returned for that layer so the rest of the map can still be built. Only the
  *buildings* layer being empty is treated as a hard error (handled in app.py).
"""

from __future__ import annotations

import math
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Optional

import geopandas as gpd
import osmnx as ox
from osmnx._errors import InsufficientResponseError
import streamlit as st

# ---------------------------------------------------------------------------
# osmnx global configuration
# ---------------------------------------------------------------------------
# Use osmnx's on-disk HTTP cache as a second line of defence on top of
# Streamlit's in-memory cache. Keep the console quiet inside Streamlit.
ox.settings.use_cache = True
ox.settings.log_console = False
# Per-server time budget (also sent to Overpass as the query's [timeout:]).
# Dense downtowns finish well inside this; a server that can't is skipped.
ox.settings.requests_timeout = 150
# We never wait on the /status "slot" endpoint: on shared cloud IPs that wait
# can be minutes. A rate-limited server is simply skipped for the next mirror.
ox.settings.overpass_rate_limit = False

# Public Overpass servers, tried in order. The main server is often busy or
# rate-limits shared cloud IPs (e.g. Streamlit Community Cloud); when that
# happens it can still answer "200 OK" with a timeout remark and *zero*
# elements, which osmnx reports exactly like a genuinely empty area. Falling
# back to mirrors turns those silent failures into successful fetches.
OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api",
    "https://overpass.private.coffee/api",
    "https://overpass.kumi.systems/api",
    "https://maps.mail.ru/osm/tools/overpass/api",
]
# If a server hasn't answered after this long, ask the next mirror as well and
# take whichever replies first (one overloaded server no longer stalls a fetch).
HEDGE_AFTER_S = 10.0


class OverpassUnavailableError(RuntimeError):
    """Every Overpass server failed (busy, rate-limited or unreachable)."""


class _ServerFailed(Exception):
    """One Overpass server failed this attempt (busy, rate-limited, timed out)."""


def _cache_key(url_base: str, data: dict) -> str:
    """The URL osmnx's on-disk cache files a query under."""
    import requests

    url = url_base.rstrip("/") + "/interpreter"
    return str(requests.Request("GET", url, params=data).prepare().url)


def _overpass_post(url_base: str, data: dict) -> dict:
    """POST one Overpass query to one server. Bounded: no retries, no waits.

    Raises ``_ServerFailed`` on HTTP 429/5xx, network errors, non-JSON replies,
    and "remark" runtime errors (Overpass reports query timeouts and rate
    limits as 200 OK + remark, often with no elements).
    """
    import requests
    from osmnx import _http

    url = url_base.rstrip("/") + "/interpreter"
    prepared = _cache_key(url_base, data)
    host = url.split("/")[2]
    try:
        resp = requests.post(url, data=data, timeout=ox.settings.requests_timeout,
                             headers=_http._get_http_headers(), **ox.settings.requests_kwargs)
    except requests.RequestException as exc:
        raise _ServerFailed(f"{host}: {type(exc).__name__}") from exc
    if not resp.ok:
        raise _ServerFailed(f"{host}: HTTP {resp.status_code}")
    try:
        j = resp.json()
    except ValueError as exc:
        raise _ServerFailed(f"{host}: non-JSON reply") from exc
    remark = str(j.get("remark") or "")
    if "error" in remark.lower() or (remark and not j.get("elements")):
        raise _ServerFailed(f"{host}: {remark[:90]}")
    _http._save_to_cache(prepared, j, resp.ok)
    return j


def _overpass_race(data: dict, *, expect_data: bool = False) -> dict:
    """Ask the mirrors for one query and return the first usable answer.

    The next mirror is tried as soon as one fails, or alongside it after
    ``HEDGE_AFTER_S`` seconds of silence. ``expect_data``: an empty answer only
    counts once EVERY mirror agrees the area is empty. Raises ``_ServerFailed``
    when no usable answer came back.
    """
    from osmnx import _http

    for url in OVERPASS_ENDPOINTS:
        cached = _http._retrieve_from_cache(_cache_key(url, data))
        if isinstance(cached, dict) and (cached.get("elements") or not expect_data):
            return cached

    errors: list[str] = []
    empty = None
    empties = 0
    queue = list(OVERPASS_ENDPOINTS)
    pool = ThreadPoolExecutor(max_workers=len(queue), thread_name_prefix="overpass")
    try:
        running = {pool.submit(_overpass_post, queue.pop(0), data)}
        while running:
            done, running = wait(running, timeout=HEDGE_AFTER_S if queue else None,
                                 return_when=FIRST_COMPLETED)
            for fut in done:
                try:
                    reply = fut.result()
                except _ServerFailed as exc:
                    errors.append(str(exc))
                    continue
                if reply.get("elements") or not expect_data:
                    return reply
                empty, empties = reply, empties + 1
            if queue:
                running = set(running) | {pool.submit(_overpass_post, queue.pop(0), data)}
    finally:
        pool.shutdown(wait=False, cancel_futures=True)   # don't wait for slow losers
    if empties == len(OVERPASS_ENDPOINTS):
        return empty
    raise _ServerFailed("; ".join(errors) or "no response")


def _osmnx_overpass_request(data):
    """Drop-in for osmnx's request that races the mirrors and fails fast.

    osmnx's own version sleeps 55 s and retries *forever* on 429/502/504, which
    on a shared, rate-limited cloud IP looks like an endless spinner.
    """
    return _overpass_race(data, expect_data=True)


from osmnx import _overpass as _ox_overpass  # noqa: E402
_ox_overpass._overpass_request = _osmnx_overpass_request


# OSM tag filters for each feature layer. Kept deliberately *broad* — per the
# project brief we must NOT cull small/unique footprints, so we pull every
# building and a wide net of land features.
#
# We always pull `building:part` too (the "Simple 3D Buildings" scheme). These
# are the per-section polygons — each with its own `height` / `min_height` —
# that encode the setbacks, tapers and spires of landmarks like the Burj
# Khalifa. They are cheap to fetch and let the Detail Level control decide
# whether to *use* them, so toggling detail never triggers a re-download.
BUILDING_TAGS = {"building": True, "building:part": True}

WATER_TAGS = {
    "natural": ["water", "bay", "strait"],
    "waterway": ["river", "stream", "canal", "riverbank", "dock"],
    "landuse": ["reservoir", "basin"],
}

ROAD_TAGS = {
    "highway": [
        "motorway", "trunk", "primary", "secondary", "tertiary",
        "residential", "unclassified", "service", "living_street",
        "pedestrian", "motorway_link", "primary_link", "secondary_link",
    ],
}

# Standalone attractions/monuments that are NOT buildings — statues, memorials,
# obelisks, towers, lighthouses… (e.g. the Statue of Liberty). These come as
# points or small polygons and are routed into the landmark pipeline so they can
# receive a detailed downloaded model.
ATTRACTION_TAGS = {
    "tourism": ["attraction", "monument", "artwork", "viewpoint"],
    "historic": ["monument", "memorial", "castle", "fort", "citadel",
                 "ruins", "archaeological_site", "tower", "city_gate"],
    "man_made": ["monument", "tower", "obelisk", "statue", "lighthouse",
                 "communications_tower", "campanile"],
}

# The sea is not a polygon in OSM: only its shoreline is mapped (land on the left
# of the line). geometry_processor.sea_polygon turns these lines into water.
COAST_TAGS = {"natural": ["coastline"]}
# Structures standing in the water: kept solid instead of being carved away.
PIER_TAGS = {"man_made": ["pier", "breakwater", "groyne", "quay"]}

PARK_TAGS = {
    "leisure": ["park", "garden", "recreation_ground", "pitch", "playground"],
    "landuse": ["grass", "recreation_ground", "village_green", "meadow", "forest"],
    "natural": ["wood", "scrub", "grassland"],
}


# ---------------------------------------------------------------------------
# Container for a fully-fetched, projected map
# ---------------------------------------------------------------------------
@dataclass
class MapData:
    """Everything app.py needs from a single fetch, already in local UTM metres."""

    center_latlon: tuple[float, float]          # (lat, lon) used for the query
    radius_m: float                             # requested radius in metres
    utm_crs: str                                # e.g. "EPSG:32633"
    buildings: gpd.GeoDataFrame
    water: gpd.GeoDataFrame
    roads: gpd.GeoDataFrame
    parks: gpd.GeoDataFrame
    attractions: gpd.GeoDataFrame = None      # non-building monuments/statues
    coastline: gpd.GeoDataFrame = None        # shoreline of the sea (lines)
    piers: gpd.GeoDataFrame = None            # piers and breakwaters
    notes: list[str] = field(default_factory=list)  # non-fatal fetch warnings

    @property
    def attraction_count(self) -> int:
        return 0 if self.attractions is None else len(self.attractions)

    # --- convenience accessors -------------------------------------------------
    @property
    def building_count(self) -> int:
        return 0 if self.buildings is None else len(self.buildings)

    @property
    def water_count(self) -> int:
        return 0 if self.water is None else len(self.water)

    @property
    def road_count(self) -> int:
        return 0 if self.roads is None else len(self.roads)

    @property
    def park_count(self) -> int:
        return 0 if self.parks is None else len(self.parks)

    @property
    def has_buildings(self) -> bool:
        return self.building_count > 0

    @property
    def bounds_m(self) -> Optional[tuple[float, float, float, float]]:
        """(minx, miny, maxx, maxy) in UTM metres across all non-empty layers."""
        frames = [
            g for g in (self.buildings, self.water, self.roads, self.parks)
            if g is not None and not g.empty
        ]
        if not frames:
            return None
        bounds = [f.total_bounds for f in frames]
        minx = min(b[0] for b in bounds)
        miny = min(b[1] for b in bounds)
        maxx = max(b[2] for b in bounds)
        maxy = max(b[3] for b in bounds)
        return (minx, miny, maxx, maxy)


# ---------------------------------------------------------------------------
# UTM helpers
# ---------------------------------------------------------------------------
def utm_crs_from_latlon(lat: float, lon: float) -> str:
    """Return the EPSG code for the WGS84 / UTM zone containing (lat, lon).

    Northern hemisphere -> 326xx, southern -> 327xx, where xx is the zone.
    Computing this ourselves (rather than letting each layer pick its own zone
    via ``project_gdf``) guarantees every layer shares one identical CRS.
    """
    zone = int((lon + 180.0) / 6.0) + 1
    zone = max(1, min(60, zone))
    epsg = 32600 + zone if lat >= 0 else 32700 + zone
    return f"EPSG:{epsg}"


# ---------------------------------------------------------------------------
# Geocoding (cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def geocode_location(query: str) -> tuple[float, float]:
    """Geocode a free-text location (city / neighbourhood / address) to (lat, lon).

    Raises
    ------
    ValueError
        If the location cannot be geocoded.
    """
    query = (query or "").strip()
    if not query:
        raise ValueError("Please enter a location.")
    try:
        lat, lon = ox.geocode(query)
    except Exception as exc:  # noqa: BLE001 - surface a clean message to the UI
        raise ValueError(
            f"Could not find '{query}'. Try a more specific address or city name."
        ) from exc
    return float(lat), float(lon)


# ---------------------------------------------------------------------------
# Low-level single-layer fetch (not cached on its own; called by fetch_map_data)
# ---------------------------------------------------------------------------
def _clean(gdf) -> gpd.GeoDataFrame:
    if gdf is None or gdf.empty:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    gdf = gdf[~gdf.geometry.isna()].copy()
    # osmnx/Overpass can emit duplicate column labels; drop them so downstream
    # scalar lookups never return a Series.
    if gdf.columns.duplicated().any():
        gdf = gdf.loc[:, ~gdf.columns.duplicated()]
    return gdf


def _merge_tags(*tag_dicts: dict) -> dict:
    """Union several osmnx tag filters into one (key -> True | [values])."""
    out: dict = {}
    for tags in tag_dicts:
        for key, val in tags.items():
            if val is True or out.get(key) is True:
                out[key] = True
            else:
                vals = [val] if isinstance(val, str) else list(val)
                out[key] = sorted(set(out.get(key, [])) | set(vals))
    return out


def _layer(gdf: gpd.GeoDataFrame, tags: dict) -> gpd.GeoDataFrame:
    """Rows of a combined download that match one layer's tag filter."""
    if gdf.empty:
        return _clean(None)
    mask = None
    for key, val in tags.items():
        if key not in gdf.columns:
            continue
        col = gdf[key]
        m = col.notna() if val is True else col.isin([val] if isinstance(val, str) else list(val))
        mask = m if mask is None else (mask | m)
    if mask is None or not mask.any():
        return _clean(None)
    return gdf[mask.fillna(False)].copy()


def _fetch_features(lat: float, lon: float, radius_m: float,
                    tags: dict) -> tuple[gpd.GeoDataFrame, str | None]:
    """Fetch features (EPSG:4326) with ONE query, raced across the mirrors.

    Returns ``(gdf, error)``. ``error`` is None on success (including an area
    every server agrees is empty) and a short message when the servers failed.
    """
    try:
        return _clean(ox.features_from_point((lat, lon), tags=tags, dist=radius_m)), None
    except InsufficientResponseError:
        return _clean(None), None
    except _ServerFailed as exc:
        return _clean(None), str(exc)
    except Exception as exc:  # noqa: BLE001 - parse errors etc.
        return _clean(None), type(exc).__name__


def _project(gdf: gpd.GeoDataFrame, utm_crs: str) -> gpd.GeoDataFrame:
    """Project a (possibly empty) GeoDataFrame into the shared UTM CRS."""
    if gdf is None or gdf.empty:
        return gpd.GeoDataFrame(geometry=[], crs=utm_crs)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    return gdf.to_crs(utm_crs)


# ---------------------------------------------------------------------------
# Top-level cached fetch
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=12)   # bounded: cloud RAM is small
def fetch_map_data(lat: float, lon: float, radius_m: float) -> MapData:
    """Fetch + project all map layers for a point. Cached on (lat, lon, radius).

    This is the expensive, network-bound call. Because it is wrapped in
    ``st.cache_data`` and keyed only on the geographic inputs, adjusting any
    downstream UI control (Z-multiplier, preset, etc.) will reuse this result
    instead of hitting Overpass again.
    """
    utm_crs = utm_crs_from_latlon(lat, lon)
    notes: list[str] = []

    # ONE combined Overpass request for every layer (was five): one queue slot,
    # one round-trip, one parse. Layers are split locally by their tags.
    all_tags = _merge_tags(BUILDING_TAGS, WATER_TAGS, ROAD_TAGS, PARK_TAGS, ATTRACTION_TAGS,
                           COAST_TAGS, PIER_TAGS)
    everything, err = _fetch_features(lat, lon, radius_m, all_tags)
    if err:
        # Raising (rather than returning empty data) keeps the failure OUT of
        # st.cache_data, so simply clicking Fetch again retries the servers.
        raise OverpassUnavailableError(
            "Couldn't download map data: the OpenStreetMap (Overpass) servers are "
            "busy or rate-limiting right now. This is temporary — wait a minute and "
            f"click Fetch again, or try a smaller radius. (Details: {err})"
        )
    buildings_ll = _layer(everything, BUILDING_TAGS)
    water_ll = _layer(everything, WATER_TAGS)
    roads_ll = _layer(everything, ROAD_TAGS)
    parks_ll = _layer(everything, PARK_TAGS)
    attractions_ll = _layer(everything, ATTRACTION_TAGS)

    coast_ll = _layer(everything, COAST_TAGS)
    piers_ll = _layer(everything, PIER_TAGS)

    if water_ll.empty and coast_ll.empty:
        notes.append("No waterways/water bodies found in this area.")
    if roads_ll.empty:
        notes.append("No major roads found in this area.")
    if parks_ll.empty:
        notes.append("No parks/green spaces found in this area.")

    return MapData(
        center_latlon=(lat, lon),
        radius_m=radius_m,
        utm_crs=utm_crs,
        buildings=_project(buildings_ll, utm_crs),
        water=_project(water_ll, utm_crs),
        roads=_project(roads_ll, utm_crs),
        parks=_project(parks_ll, utm_crs),
        attractions=_project(attractions_ll, utm_crs),
        coastline=_project(coast_ll, utm_crs),
        piers=_project(piers_ll, utm_crs),
        notes=notes,
    )


# ---------------------------------------------------------------------------
# "Notable attractions nearby" hint (looks in a wider ring than the crop)
# ---------------------------------------------------------------------------
def _haversine_m(lat1, lon1, lat2, lon2) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _compass(lat1, lon1, lat2, lon2) -> str:
    dlon = math.radians(lon2 - lon1)
    y = math.sin(dlon) * math.cos(math.radians(lat2))
    x = (math.cos(math.radians(lat1)) * math.sin(math.radians(lat2))
         - math.sin(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.cos(dlon))
    brng = (math.degrees(math.atan2(y, x)) + 360) % 360
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int((brng + 22.5) % 360 // 45)]


@st.cache_data(show_spinner=False)
def nearby_attractions(lat: float, lon: float, outer_radius_m: float) -> list[dict]:
    """Notable (named + Wikidata-linked) attractions within ``outer_radius_m``.

    Used to hint when a famous landmark sits just outside the chosen crop radius.
    Returns [{name, qid, dist_m, compass}], de-duplicated by Wikidata id, nearest
    first. Never raises — returns [] on any failure.

    Lightweight on purpose: asks Overpass only for elements that HAVE a
    Wikidata id and returns just their tags + centre point (no geometry), so
    even a several-km ring around Manhattan is a small, fast reply.
    """
    r = int(outer_radius_m)
    clauses = "".join(
        f'nwr(around:{r},{lat:.6f},{lon:.6f})["wikidata"]["name"]["{key}"~"^({"|".join(vals)})$"];'
        for key, vals in ATTRACTION_TAGS.items()
    )
    query = f"[out:json][timeout:60];({clauses});out tags center;"
    try:
        data = _overpass_race({"data": query})
    except Exception:  # noqa: BLE001
        return []
    if not data:
        return []

    seen: set[str] = set()
    out: list[dict] = []
    for el in data.get("elements", []):
        tags = el.get("tags") or {}
        name, qid = tags.get("name"), tags.get("wikidata")
        if not name or not qid or qid in seen:
            continue
        c = el.get("center") or el
        if "lat" not in c or "lon" not in c:
            continue
        seen.add(qid)
        out.append({"name": name.strip(), "qid": qid.strip(),
                    "dist_m": _haversine_m(lat, lon, c["lat"], c["lon"]),
                    "compass": _compass(lat, lon, c["lat"], c["lon"])})
    out.sort(key=lambda a: a["dist_m"])
    return out
