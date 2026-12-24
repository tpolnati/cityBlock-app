"""LuminaMaps Studio: the Streamlit page.

Location + radius + product -> OpenStreetMap download -> printable STLs.

How the page stays quick
------------------------
* The heavy geo/mesh libraries load in a background thread, so the page itself
  appears immediately (``_engine`` waits for them when they're first needed).
* Model settings live in a fragment: moving a slider reruns only that panel.
* Previews are drawn by the browser (SVG map, WebGL model), never re-plotted.
* Downloads are cached in ``osm_fetcher``; changing a setting never re-downloads.
"""

from __future__ import annotations

import base64
import importlib
import math
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import streamlit as st

# ---------------------------------------------------------------------------
# Products
# ---------------------------------------------------------------------------
# size_mm      : full map footprint (width, height)
# base_mm      : solid base plate thickness
# z_mult       : default multiplier on real building heights
# tiles        : grid the map is sliced into, one STL each
# tile_size_mm : size of one printed STL
PRESETS: dict[str, dict] = {
    "Desk Block": {
        "size_mm": (125.0, 175.0), "base_mm": 8.0, "z_mult": 2.5, "max_mm": 50.0,
        "tiles": (1, 1), "tile_size_mm": (125.0, 175.0),
        "blurb": "125 × 175 mm, 8 mm base. One STL, plus your frame and light arm.",
    },
    "10×10 Backlit": {
        "size_mm": (250.0, 250.0), "base_mm": 2.5, "z_mult": 3.5, "max_mm": 100.0,
        "tiles": (1, 1), "tile_size_mm": (250.0, 250.0),
        "blurb": "250 × 250 mm, 2.5 mm base for backlighting. One STL.",
    },
    "20×20 Mega": {
        "size_mm": (500.0, 500.0), "base_mm": 2.5, "z_mult": 3.0, "max_mm": 150.0,
        "tiles": (2, 2), "tile_size_mm": (250.0, 250.0),
        "blurb": "500 × 500 mm, 2.5 mm base. Four flush 250 mm STLs.",
    },
}
EXAMPLES = ["Lower Manhattan, New York", "Chinatown, San Francisco", "Trastevere, Rome"]
STAGE_HEIGHT = 600
MAP_VIEW, MODEL_VIEW = "Map", "3D model"


# ---------------------------------------------------------------------------
# Background loading
# ---------------------------------------------------------------------------
_MODULES = ("osm_fetcher", "geometry_processor", "mesh_generator", "terrain",
            "frame_generator", "map_preview", "viewer")


def _import_all() -> None:
    for name in _MODULES:
        importlib.import_module(f"src.{name}")


@st.cache_resource(show_spinner=False)
def _warm_up() -> threading.Thread:
    """Start importing the heavy modules once per server process."""
    thread = threading.Thread(target=_import_all, daemon=True, name="warm-up")
    thread.start()
    return thread


def _engine() -> SimpleNamespace:
    """The processing modules, waiting for the background import if needed."""
    _warm_up().join()
    return SimpleNamespace(**{n: importlib.import_module(f"src.{n}") for n in _MODULES})


@st.cache_resource(show_spinner=False)
def _background() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=2, thread_name_prefix="hint")


# ---------------------------------------------------------------------------
# State & small helpers
# ---------------------------------------------------------------------------
def _init_state() -> None:
    defaults = {
        "map_data": None,          # osm_fetcher.MapData | None
        "map_layers": None,        # SVG markup for the 2D preview
        "location_default": "Brooklyn, New York",
        "last_query": "",          # the location that produced map_data
        "fetch_error": None,
        "hint_job": None,          # Future -> attractions just outside the radius
        "job": None,               # settings waiting to be generated
        "result": None,            # everything the last generation produced
        "stage_view": MAP_VIEW,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _city_label(query: str) -> str:
    """Default frame name: the first part of the search, e.g. 'San Francisco, CA'."""
    first = (query or "").split(",")[0].strip()
    if not first:
        return ""
    return first if any(c.isupper() for c in first) else first.title()


def _slugify(text: str) -> str:
    """Turn a location string into a safe filename stem."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "luminamap").strip().lower())
    return slug.strip("-") or "luminamap"


def _style() -> None:
    st.html("""<style>
      .block-container{padding-top:1.75rem;padding-bottom:4rem;max-width:1440px}
      .lm-mark{font-weight:700;font-size:1.375rem;letter-spacing:-.015em;margin:0}
      .lm-mark span{font-weight:400;opacity:.7}
      .lm-stage{background:#1a222b;border-radius:8px;height:600px;display:grid;
                place-items:center;overflow:hidden;color:#dfe6ed}
      .lm-stage img{height:600px;width:100%;object-fit:contain;display:block}
      .lm-empty{max-width:26rem;padding:24px;text-align:center}
      .lm-empty b{display:block;font-size:1.375rem;font-weight:650;margin-bottom:8px}
      .lm-facts{display:flex;flex-wrap:wrap;gap:4px 20px;font-variant-numeric:tabular-nums}
      .lm-facts b{font-weight:650}
      .lm-dot{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;
              box-shadow:inset 0 0 0 1px rgb(128 128 128/.5)}
      .st-key-stage iframe{border-radius:8px;display:block}
      .lm-stage.lm-short{height:320px}
      @media (max-width:640px){.lm-stage,.lm-stage img{height:380px}.lm-stage.lm-short{height:260px}}
    </style>""")


# ---------------------------------------------------------------------------
# 1 · Location
# ---------------------------------------------------------------------------
def _location_bar() -> tuple[str, float] | None:
    """Search row. Returns (location, radius) when a load was requested."""
    with st.form("location", border=False):
        c = st.columns([5, 2, 2], vertical_alignment="bottom")
        location = c[0].text_input(
            "Location", value=st.session_state["location_default"],
            placeholder="City, neighbourhood or address",
        )
        radius = c[1].number_input(
            "Radius (m)", min_value=100, max_value=5000, value=500, step=50,
            help="How far the map reaches from the centre. Larger areas take longer.",
        )
        if c[2].form_submit_button("Load map", type="primary", width="stretch"):
            return location, float(radius)
    example = st.session_state.pop("example", None)
    return (example, float(radius)) if example else None


def _pick_example(name: str) -> None:
    st.session_state["location_default"] = name
    st.session_state["example"] = name


def _load_map(location: str, radius_m: float) -> None:
    """Geocode + download, then store everything the page needs."""
    ss = st.session_state
    ss.update(map_data=None, map_layers=None, fetch_error=None, result=None,
              hint_job=None, stage_view=MAP_VIEW)
    slot = st.empty()              # cleared once loading ends
    with slot.status(f"Finding {location}…") as status:
        eng = _engine()
        osm = eng.osm_fetcher
        try:
            lat, lon = osm.geocode_location(location)
            status.update(label=f"Downloading buildings, roads and water within {radius_m:g} m…")
            md = osm.fetch_map_data(lat, lon, radius_m)
            if not md.has_buildings:
                ss["fetch_error"] = (
                    "No building footprints were found in this area, which is common in "
                    "rural places. Increase the radius or pick a denser location."
                )
                return
            status.update(label="Drawing the map…")
            ss["map_layers"] = eng.map_preview.build_layers(md)
        except (ValueError, osm.OverpassUnavailableError) as exc:
            ss["fetch_error"] = str(exc)
            return
    slot.empty()
    ss["map_data"], ss["last_query"] = md, location
    # Look for famous places just outside the radius without holding up the page.
    outer = min(8000.0, max(radius_m * 3.0, radius_m + 2500.0))
    ss["hint_job"] = _background().submit(osm.nearby_attractions, lat, lon, outer)


def _nearby_hint(radius_m: float) -> None:
    """Famous places just outside the radius; appears once the lookup finishes."""
    job = st.session_state["hint_job"]
    if job is None:
        return

    def body() -> None:
        if not job.done():
            return
        if polling:
            st.rerun()             # finished: rerun once without the timer
        outside = [] if job.exception() else [
            a for a in job.result() if a["dist_m"] > radius_m]
        if outside:
            need = int(math.ceil(outside[0]["dist_m"] / 50.0) * 50)
            listed = ", ".join(f"**{a['name']}** ({a['dist_m'] / 1000:.1f} km {a['compass']})"
                               for a in outside[:4])
            st.info(f"Just outside your radius: {listed}. A radius of about {need} m "
                    "includes the nearest one.")

    polling = not job.done()
    (st.fragment(body, run_every=2) if polling else body)()


# ---------------------------------------------------------------------------
# 2 · Settings panel
# ---------------------------------------------------------------------------
@st.fragment
def _settings_panel(product: str) -> None:
    """Every model setting. A fragment, so sliders rerun only this panel."""
    eng = _engine()
    gp, frames = eng.geometry_processor, eng.frame_generator
    preset, ss = PRESETS[product], st.session_state
    s: dict = {"product": product}
    action = st.container()        # Generate sits on top; it needs the values below

    with st.expander("Heights and detail", expanded=True):
        s["z_mult"] = st.slider(
            "Building height ×", 1.0, 6.0, float(preset["z_mult"]), 0.1, "%.1f", key=f"z::{product}",
            help="Z-axis multiplier: exaggerates building heights for a more dramatic skyline.",
        )
        s["max_height_mm"] = st.slider(
            "Tallest feature (mm)", 10.0, 240.0, preset["max_mm"], 5.0, "%.0f", key=f"max::{product}",
            help="If the tallest building would print higher than this, the whole city is "
                 "lowered by the same factor, so buildings keep their true proportions.",
        )
        s["detail_level"] = st.select_slider(
            "Detail", options=list(gp.DETAIL_LEVELS), value=gp.DEFAULT_DETAIL_LEVEL,
            help="Higher levels keep landmarks sharp and rebuild skyscraper setbacks.",
        )
        level = gp.DETAIL_LEVELS[s["detail_level"]]
        st.caption(level["blurb"])
        s["roofs"] = st.selectbox(
            "Roofs", list(gp.ROOF_MODES), disabled=not level["landmarks"],
            help="'Mapped only' shapes the roofs OpenStreetMap describes. 'Mapped and typical' "
                 "also gives houses, barns and churches the pitched roof they usually have. "
                 "Needs detail High or Maximum.",
        )
        s["overall"] = st.slider(
            "Overall exaggeration ×", 0.5, 4.0, 1.0, 0.1, "%.1f",
            help="Scales every building and landmark by the same factor, keeping their "
                 "proportions. Raise 'Tallest feature' with it.",
        )

    with st.expander("Roads, water and parks"):
        c = st.columns(3)
        s["water"] = c[0].checkbox("Water", True)
        s["roads"] = c[1].checkbox("Roads", True)
        s["parks"] = c[2].checkbox("Parks", True)
        s["road_detail"] = st.selectbox(
            "Road detail", list(gp.ROAD_DETAIL_LEVELS), index=1, disabled=not s["roads"],
            help="Footpaths, tracks and alleys are always left out. Bridges become raised decks.",
        )
        s["engrave_roads"] = st.toggle(
            "Engrave roads", False, disabled=not s["roads"],
            help="Cuts roads into the base instead of raising them. Flat base only.",
        )
        s["carve_water"] = st.toggle(
            "Carve water into the base", True, disabled=not s["water"],
            help="Recessed water. Flat base only; on terrain, water follows the surface.",
        )

    with st.expander("Landmarks"):
        s["emphasis"] = st.slider(
            "Landmark height ×", 1.0, 3.0, 1.0, 0.1, "%.1f", disabled=not level["landmarks"],
            help="1.0 keeps landmarks in true proportion. Higher makes them taller than "
                 "they really are next to the city.",
        )
        s["fetch_models"] = st.toggle(
            "Download real landmark models", False,
            help="Looks on Wikimedia Commons, then Sketchfab if you add a token. Slower. "
                 "Landmarks without a model use their map shape.",
        )
        s["sketchfab_token"] = st.text_input(
            "Sketchfab API token (optional)", type="password", disabled=not s["fetch_models"],
            help="Free from sketchfab.com/settings/password. Adds many more landmarks; "
                 "only CC-licensed models are used.",
        ).strip() or None

    with st.expander("Terrain"):
        s["terrain"] = st.toggle(
            "Add real hills", False,
            help="Downloads elevation data and sets the buildings on the hills. "
                 "A flat base backlights more evenly.",
        )
        s["terrain_exagg"] = st.slider(
            "Hill exaggeration ×", 0.5, 5.0, 2.0, 0.5, "%.1f", disabled=not s["terrain"])
        s["terrain_cap"] = st.slider(
            "Tallest hill (mm)", 5.0, 60.0, 25.0, 5.0, "%.0f", disabled=not s["terrain"])

    with st.expander("Printing"):
        s["supports"] = st.toggle(
            "Add print supports", True,
            help="Adds thin snap-off posts under overhangs, mainly bridge decks.",
        )
        s["min_feature"] = st.slider(
            "Thinnest feature (mm)", 0.05, 1.0, 0.1, 0.05,
            help="Anything thinner is removed as unprintable. Match your nozzle, "
                 "for example 0.4 for a 0.4 mm nozzle.",
        )
        s["weld"] = st.toggle(
            "Weld into one solid", False,
            help="Merges every part into a single watertight solid. A little slower. "
                 "When off, parts overlap and the slicer joins them.",
        )

    s["frame"] = None
    if preset["tiles"] == (1, 1) and frames.fits_tile(*preset["tile_size_mm"]):
        with st.expander("Frame and light arm", expanded=True):
            make = st.toggle("Include frame and light arm", True,
                             help="Your V2 frame: the base with the name on its front edge, "
                                  "and the plug-in arm. Each is its own STL.")
            label = st.text_input(
                "Name on the frame", _city_label(ss["last_query"]),
                key=f"frame_label::{ss['last_query']}", disabled=not make,
                help="Long names shrink to fit. Leave blank for none.",
            )
            c = st.columns(2)
            font = c[0].selectbox("Lettering", list(frames.LABEL_FONTS), disabled=not make)
            style = c[1].selectbox("Style", ["Engraved", "Raised"], disabled=not make)
            if make:
                s["frame"] = (label.strip(), font, style == "Raised")

    result = ss["result"]
    if action.button("Generate model", type="primary", width="stretch"):
        ss["job"] = s
        st.rerun()
    if result and result["settings"] != s:
        action.caption("Settings changed. Generate again to update the model.")


# ---------------------------------------------------------------------------
# 3 · Generation
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=16)
def _frame_kit(label: str, font: str, raised: bool) -> list[dict]:
    """Frame STLs + preview meshes; only the lettering ever changes."""
    eng = _engine()
    spec = eng.frame_generator.FrameSpec(label=label, label_font=font, label_raised=raised)
    return [{
        "name": p.name, "suffix": p.filename_suffix, "bytes": p.to_stl_bytes(),
        "watertight": p.watertight, "dims": p.dims_mm, "grams": p.grams,
        "packed": eng.viewer.pack(p.assembled),
    } for p in eng.frame_generator.build_frame_kit(spec)]


def _generate(md, s: dict) -> dict:
    """Run the full pipeline for one set of settings."""
    eng = _engine()
    preset = PRESETS[s["product"]]
    warnings: list[str] = []
    slot = st.empty()
    with slot.status("Preparing the map geometry…") as status:
        dem = None
        if s["terrain"]:
            status.update(label="Downloading elevation data…")
            dem = eng.terrain.fetch_terrain(md.center_latlon, md.radius_m, md.utm_crs)
            if dem is None:
                warnings.append("Elevation data couldn't be downloaded, so this model has a "
                                "flat base. Generate again to retry.")
            status.update(label="Preparing the map geometry…")
        tiles = eng.geometry_processor.prepare_tiles(
            md, preset, s["z_mult"], detail_level=s["detail_level"],
            landmark_emphasis=s["emphasis"], max_height_mm=s["max_height_mm"],
            overall_exaggeration=s["overall"], terrain=dem,
            terrain_exaggeration=s["terrain_exagg"], terrain_cap_mm=s["terrain_cap"],
            include_water=s["water"], include_roads=s["roads"], include_parks=s["parks"],
            road_detail=s["road_detail"], min_feature_mm=s["min_feature"],
            roof_mode=s["roofs"],
        )
        status.update(label="Downloading landmarks and building the model…"
                      if s["fetch_models"] else "Building the 3D model…")
        meshes = eng.mesh_generator.build_all(
            tiles, carve_water=s["carve_water"], engrave_roads=s["engrave_roads"],
            add_supports=s["supports"], min_feature_mm=s["min_feature"], weld=s["weld"],
            fetch_models=s["fetch_models"], sketchfab_token=s["sketchfab_token"],
        )

        frame = []
        if s["frame"]:
            status.update(label="Adding the name to the frame…")
            try:
                frame = _frame_kit(*s["frame"])
            except Exception as exc:  # noqa: BLE001 - frame is optional; keep the tile
                warnings.append(f"The frame couldn't be built: {exc}")

        status.update(label="Preparing the files…")
        stem = _slugify(st.session_state["last_query"])
        files = [{
            "name": "City tile" if len(meshes) == 1 else f"City tile {i + 1}",
            "filename": f"luminamap_{stem}_{m.name}.stl", "bytes": m.to_stl_bytes(),
            "dims": m.dims_mm, "watertight": m.watertight, "triangles": m.triangles,
        } for i, m in enumerate(meshes)]
        files += [{**{k: p[k] for k in ("name", "bytes", "dims", "watertight", "grams")},
                   "filename": f"luminamap_{stem}_{p['suffix']}.stl"} for p in frame]

        fg = eng.frame_generator
        nx, ny = preset["tiles"]
        tw, th = preset["tile_size_mm"]
        lift = fg.POCKET_FLOOR_Z if frame else 0.0
        placed = [(eng.viewer.pack(m.mesh),
                   ((i % nx - (nx - 1) / 2) * tw, ((ny - 1) / 2 - i // nx) * th, lift),
                   preset["base_mm"]) for i, m in enumerate(meshes)]
        html = eng.viewer.build_html(placed, [p["packed"] for p in frame],
                                     (0.0, 0.0, fg.LIGHT_DISC_BOTTOM_Z - 6.0))
    slot.empty()
    return {
        "settings": s, "files": files, "viewer": html, "warnings": warnings,
        "sources": [src for m in meshes for src in m.model_sources],
        "landmarks": sum(t.landmark_count for t in tiles),
        "heights": (tiles[0].heights_mapped, tiles[0].buildings_total),
        "scale": (tiles[0].vertical_x, tiles[0].wanted_x, tiles[0].tallest_m, tiles[0].tallest_name),
        "roofs": sum(t.roof_count for t in tiles),
        "grounded": sum(t.grounded_count for t in tiles),
        "triangles": sum(m.triangles for m in meshes),
        "has_frame": bool(frame),
    }


# ---------------------------------------------------------------------------
# 4 · Stage & downloads
# ---------------------------------------------------------------------------
def _facts(items: list[tuple[str, object]], colors: dict[str, str] | None = None) -> None:
    def dot(name):
        c = (colors or {}).get(name)
        return f'<i class="lm-dot" style="background:{c}"></i>' if c else ""
    st.html('<div class="lm-facts">' + "".join(
        f"<span>{dot(n)}<b>{v:,}</b> {n}</span>" for n, v in items) + "</div>")


def _show_map(md, product: str) -> None:
    preset, mp = PRESETS[product], _engine().map_preview
    svg = mp.compose(st.session_state["map_layers"], preset["size_mm"], preset["tiles"])
    src = base64.b64encode(svg.encode()).decode()
    st.html(f'<div class="lm-stage"><img alt="Map of the loaded area with the printed '
            f'crop outlined" src="data:image/svg+xml;base64,{src}"></div>')
    c = mp.COLORS
    _facts([("buildings", md.building_count), ("roads", md.road_count),
            ("water", md.water_count), ("parks", md.park_count),
            ("attractions", md.attraction_count)],
           {"buildings": c["building"], "roads": c["road"], "water": c["water"],
            "parks": c["park"], "attractions": c["attraction"]})
    st.caption(f"The white outline is what prints on the {product}.")


def _show_model(result: dict) -> None:
    if result["viewer"]:
        st.iframe(result["viewer"], height=STAGE_HEIGHT)
    else:
        st.html('<div class="lm-stage"><div class="lm-empty"><b>Too detailed to preview</b>'
                'This model is too large for the browser. The STL files are ready below.'
                '</div></div>')
    facts = [("triangles", result["triangles"])]
    if result["landmarks"]:
        facts.append(("landmarks", result["landmarks"]))
    if result["roofs"]:
        facts.append(("shaped roofs", result["roofs"]))
    if result["grounded"]:
        facts.append(("floating parts anchored to the base", result["grounded"]))
    _facts(facts)
    got, wanted, tallest_m, name = result["scale"]
    s = result["settings"]
    if tallest_m:
        text = (f"Every building uses one height scale: {got:.1f}× the ground scale. "
                f"The tallest is {name or 'an unnamed building'}, {tallest_m:.0f} m.")
        if got < wanted * 0.99:
            needed = math.ceil(s["max_height_mm"] * wanted / got / 5) * 5
            text += (f" You asked for {wanted:.1f}×; the whole city was lowered to fit "
                     f"'Tallest feature'. Full height would need {needed} mm.")
        if got < 0.99:
            true = math.ceil(s["max_height_mm"] / got / 5) * 5
            text += (f" Below 1.0× buildings look squatter than they really are; "
                     f"{true} mm or a larger radius avoids that.")
        if s["emphasis"] > 1:
            text += f" Landmarks are {s['emphasis']:.1f}× taller than that."
        st.caption(text)
    known, total = result["heights"]
    if total and known < total:
        st.caption(f"{known / total:.0%} of building heights here come from OpenStreetMap. "
                   "The rest are estimated from similar buildings nearby.")


def _downloads(result: dict) -> None:
    st.subheader("Files to print")
    per_row = 3 if len(result["files"]) == 3 else 2
    for start in range(0, len(result["files"]), per_row):
        row = result["files"][start:start + per_row]
        for col, (i, f) in zip(st.columns(per_row), enumerate(row, start)):
            with col.container(border=True):
                w, h, t = f["dims"]
                extra = f"  \nAbout {f['grams'] * 0.55:.0f} g PLA at 20% infill" if "grams" in f else ""
                solid = "Watertight" if f["watertight"] else "Overlapping solids, joined by the slicer"
                st.markdown(f"**{f['name']}**  \n{w:.1f} × {h:.1f} × {t:.1f} mm  \n{solid}{extra}")
                st.download_button(
                    "Download STL", f["bytes"], f["filename"], "model/stl", key=f"dl_{i}",
                    on_click="ignore", icon=":material/download:", width="stretch",
                )
    if result["sources"]:
        with st.expander(f"Landmark models used ({len(result['sources'])})"):
            for src in result["sources"]:
                st.markdown(f"- {src}")
    if result["has_frame"]:
        with st.expander("Printing and assembling the frame"):
            st.markdown(
                "- **Frame base:** print upright, no supports. The city tile drops into the "
                "pocket and sits flush with the top.\n"
                "- **Light arm:** the file is upside-down on purpose, resting on the flat top "
                "of the light disc, so it needs no supports.\n"
                "- Ship the arm unplugged. The customer slides its post into the slot at the "
                "back, over the three pins.\n"
                "- Stick the LED puck light under the disc."
            )


def _empty_stage() -> None:
    st.html('<div class="lm-stage lm-short"><div class="lm-empty"><b>Load a place to start</b>'
            "Search for a city, neighbourhood or address above. You'll see the map first, "
            "then turn it into a printable model.</div></div>")
    st.caption("Or try one of these:")
    with st.container(horizontal=True):
        for name in EXAMPLES:
            st.button(name, on_click=_pick_example, args=(name,))


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="LuminaMaps Studio", page_icon=":material/map:", layout="wide")
    _init_state()
    _style()
    ss = st.session_state

    st.html('<h1 class="lm-mark">LuminaMaps <span>Studio</span></h1>')
    request = _location_bar()
    _warm_up()                     # after the first widgets, so they paint first
    if request:
        _load_map(*request)
    if ss["fetch_error"]:
        st.error(ss["fetch_error"])

    md = ss["map_data"]
    if md is None:
        _empty_stage()
        return
    if ss["map_layers"] is None:
        ss["map_layers"] = _engine().map_preview.build_layers(md)

    stage, panel = st.columns([5, 3], gap="large")
    with panel:
        product = st.segmented_control(
            "Product", list(PRESETS), default="Desk Block", required=True, key="product",
            width="stretch")
        st.caption(PRESETS[product]["blurb"])
        _settings_panel(product)

    with stage, st.container(key="stage"):
        job, ss["job"] = ss["job"], None
        if job:
            try:
                ss["result"] = _generate(md, job)
                ss["stage_view"] = MODEL_VIEW
            except Exception as exc:  # noqa: BLE001 - surface a clean error in the UI
                ss["result"] = None
                st.error(f"The model couldn't be generated: {exc}")
        result = ss["result"]
        if result:
            st.segmented_control("Preview", [MAP_VIEW, MODEL_VIEW], key="stage_view",
                                 required=True, label_visibility="collapsed")
        for note in (result or {}).get("warnings", []):
            st.warning(note)
        if result and ss["stage_view"] == MODEL_VIEW:
            _show_model(result)
        else:
            _show_map(md, product)
        if result:
            _downloads(result)
        _nearby_hint(md.radius_m)
        for note in md.notes:
            st.caption(note)


if __name__ == "__main__":
    main()
