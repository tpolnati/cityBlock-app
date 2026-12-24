# 🗺️ LuminaMaps Studio

Internal manufacturing tool for **LuminaMaps** — premium 3D-printed city maps for
framed, backlit shadowbox wall art. It pulls real-world OpenStreetMap geometry,
processes it into clean, printer-ready solids, and exports watertight `.stl`
files sized exactly for your printers and frame tiers.

---

## What it does

A Streamlit app that takes a **location + radius + preset** and produces
3D-printable STL tiles:

1. **Geocode** a city, neighbourhood, or address.
2. **Fetch** buildings, waterways, roads, and parks from OSM (cached).
3. **Project** into a dynamically chosen local UTM zone (metres).
4. **Validate** — halts with a clear error if no buildings are found.
5. **Process heights** from `height` (metres or feet) / `building:levels` tags
   (1 level = 3 m), scaled by the preset's Z-multiplier. Buildings without a
   height are estimated from similar buildings nearby (see *Accuracy*).
6. **Build geometry** — crop to the frame, union overlapping footprints, buffer
   roads/waterways into polygons, simplify redundant nodes.
7. **Generate mesh** — solid base plate, extruded buildings, raised park pads,
   carved water/road channels.
8. **Export** centered, flush, watertight STL(s) — one per tile.

---

## Quick start

```bash
# 1. install dependencies (a virtualenv is recommended)
pip install -r requirements.txt

# 2. launch the app
streamlit run app.py
```

Then in the browser:

1. Type a **location** (e.g. `Trastevere, Rome` or `1600 Amphitheatre Pkwy`).
2. Set a **radius** in metres (denser/urban areas work best).
3. Choose a **product** (see below); you can switch any time after loading.
4. Click **Load map**. The white outline on the map is the area that prints.
5. Adjust the settings, then click **Generate model**.
6. Turn the model around in the 3D preview, then **download** each STL.

> ℹ️ Adjusting the building height (or any 3D option) recomputes **only the mesh** —
> the OSM data is cached and is never re-downloaded.

---

## Presets

| Preset | Tier | Tile size | Base | Z-mult | Output |
|---|---|---|---|---|---|
| **Desk Block** | 1 | 125 × 175 mm | 8.0 mm | 2.5× | 1 STL |
| **10×10 Backlit** | 2 | 250 × 250 mm | 2.5 mm | 3.5× | 1 STL |
| **20×20 Mega** | 3 | 250 × 250 mm | 2.5 mm | 3.0× | 4 STLs (500 × 500 mm map sliced into a flush 2 × 2 grid) |

All presets include **buildings + waterways + roads + parks**. Tiers 2 and 3 use
a thin base for LED backlighting; Tier 1 uses a thick solid base for a desk piece.

---

## Accuracy

What the model takes from the map, and what it does when the map is silent:

- **Missing heights** use the median of the nearest similar-sized buildings with
  a real height (within 200 m), or a typical height for the building type. The
  result page shows what share of heights came from the map.
- **Roofs** follow `roof:shape`, `roof:height`, `roof:direction` and
  `roof:orientation`: gabled, hipped, half-hipped, pyramidal, shed, mansard,
  gambrel, round, dome and onion. Each is cut to the building's real footprint;
  L- and U-shaped buildings get slopes in 0.2 mm steps. The **Roofs** setting
  chooses *Mapped and typical* (houses, barns and churches without a mapped roof
  get a pitched one), *Mapped only*, or *Flat*. Needs detail High or Maximum.
- **Sea and harbours** are built from OSM's coastline. Piers, breakwaters and
  buildings in the water stay solid.
- **One scale for everything.** Every building, landmark, 3D part and tile uses
  the same height scale, so a building twice as tall in reality prints twice as
  tall. Footprints are always true to scale. If the tallest building would pass
  *Tallest feature*, the whole city is lowered by the same factor; the result
  page shows the scale used and what set it. Exceptions, for printability:
  buildings under 0.4 mm are raised to 0.4 mm, heights are rounded to 0.1 mm,
  and spires under 0.8 mm wide are widened. *Landmark height ×* above 1.0
  deliberately breaks the proportions.
- **Storey heights:** buildings mapped only by storeys use the metres per storey
  learned from local buildings that have both, or 3 m where there are too few.
- **3D parts** that don't cover their whole building get the uncovered area
  filled in as a lower block, so there are no holes at a tower's foot.
- **Roads** use `width` or `lanes` when mapped. Tunnels and underground
  buildings are left out.

## Landmark detail

Major attractions need to be **recognisable** in the print — a flat box where the
Burj Khalifa should be won't do. The app handles this with three mechanisms:

- **`building:part` (Simple 3D Buildings).** OSM stores skyscraper massing as
  stacked part-polygons, each with its own `height` and `min_height`. At **High**
  / **Maximum** detail these are extruded individually, reproducing setbacks and
  the tapering spire that make a tower identifiable.
- **Landmark detection.** Buildings tagged `tourism`/`historic`/`man_made`,
  carrying a `wikidata`/`wikipedia` reference, having a notable `building` value
  (cathedral, stadium, tower…), or simply very tall are flagged as landmarks.
  They're kept at full footprint fidelity (little/no simplification) and never
  merged into their neighbours.
- **Standalone attractions.** Many icons aren't *buildings* in OSM — the Statue
  of Liberty, obelisks, memorials and statues are tagged `historic`/`man_made`/
  `tourism` on a point or small polygon. These are fetched separately, given a
  footprint (points are buffered) and a sensible default height, and routed into
  the same landmark path — so they get a downloaded model (or at least a visible
  marker) instead of being missing entirely. *Note: some sit outside a city
  centre (e.g. Liberty Island is ~2.5 km from Lower Manhattan), so widen the
  radius or centre the search on the attraction to include it.*
- **True proportions.** A landmark and its setbacks use the same height scale as
  the rest of the city. In a frame with an 828 m tower capped at 50 mm, a 200 m
  setback prints 12 mm high, and so does a 200 m neighbour.

### Detail levels

| Level | building:part | Landmarks | Simplification | Use it for |
|---|---|---|---|---|
| **Standard** | off | off | coarse | Fast drafts; flat-topped prisms |
| **High** (default) | on | on | light on landmarks | Most maps — sharp landmarks, fast bulk |
| **Maximum** | on | on | none | Hero pieces; every node preserved |

The **Landmark height ×** slider adds extra height to landmarks/parts so they
tower further above the city; **Tallest feature** caps the tallest feature so
prints stay sensible. Changing any of these recomputes the mesh only — no refetch.

**Overall exaggeration ×** multiplies every height by the same factor after the
**Tallest feature** limit is applied.

### Detailed landmark models (recognisable icons)

OSM extrusion alone can't make the Burj Khalifa *look* like the Burj Khalifa. Turn
on **"Download real landmark models"** and the app downloads a genuinely
detailed model for each detected landmark and stitches it into the city at the
right place and a printable height. Sources are tried best-first:

1. **Wikidata `P4896` → Wikimedia Commons STL.** OSM tags landmarks with
   `wikidata=Q…`; that entity often links a free, CC-licensed, print-ready STL
   (Eiffel Tower, Statue of Liberty, Parthenon…). No key needed.
2. **Sketchfab** *(optional — paste a free API token)*. Far broader coverage,
   including skyscrapers like the Burj Khalifa. Only **downloadable, CC-licensed**
   models are used. Get a token at `sketchfab.com/settings/password` → API.
3. **Procedural fallback** — if no model is found, the landmark still renders from
   its OSM `building:part` massing plus a reconstructed roof (dome/spire/…), which
   is already far more recognisable than a flat box.

A fetched model is oriented Z-up, given the landmark's printable height and its
true ground width, and placed at its footprint centroid. Downloads are cached, so re-exports
don't re-fetch. The export panel lists which landmarks got a detailed model and
from where.

> **Coverage & expectations.** No free dataset has detailed printable models for
> *every* landmark on Earth. Wikidata/Commons is exact but sparse; Sketchfab is
> broad but needs a token and its models vary in quality/scale. Where neither has
> a model, the procedural roof/massing fallback keeps the building recognisable.
> Model fetching is **opt-in** because it hits external services and is slower —
> but there's no time limit on export, so leave it on for hero pieces.

### Roads & bridges

Roads render as **raised ridges** on the base (or draped on terrain), sized by
OSM class. A **Road detail** selector controls how much of the network appears:

| Road detail | Includes |
|---|---|
| Major roads only | motorway → tertiary |
| Major + residential *(default)* | + residential / unclassified |
| All roads (incl. service) | + service / living-street / pedestrian |

Tiny ways — footways, tracks, cycleways, steps, alleys — are **always dropped**.
(Optional: *Engrave roads* cuts them into a flat base instead of raising them.)

**Bridges** (`bridge=yes`) are modelled as **real elevated structures**, not solid
bars: from each bridge's centreline the app builds a flat **deck** held at a
clearance above what it crosses, a row of **support piers** at intervals with
**open spans** between them, and full-width **abutments** closing off each end so
the deck connects to the approaching roads. On terrain the piers grow taller
across a valley/river so the deck stays level with its banks. The flat road under
a deck is removed to avoid a doubled ribbon.

Only **major spans** (longer than ~60 m) are rendered as elevated bridges; short
**overpasses** stay part of the road network and hug the ground, so highways and
interstates don't pop up and down at every crossing. On terrain, road ribbons are
**densified before draping** so a long, sparse-vertex highway follows the surface
smoothly instead of jumping between its far-apart vertices.

Major bridges are then rendered by their **`bridge:structure`** so they resemble
the real thing:
- **suspension / cable-stayed** → two towers rising above the deck, a draped main
  cable along each edge, and vertical hangers down to the deck (e.g. the Golden
  Gate);
- **arch** → a curved arch rib under the deck with spandrel columns up to it;
- anything else → a **beam / trestle** deck on piers.

The cables and arch ribs are built as single watertight tubes, so ornate bridges
stay printable.

> Bridges have real open spans underneath. With **Add print supports** on (the
> default) the app fills each span with thin snippable posts down to the base, so
> the model prints flat with no slicer supports and the posts snap off cleanly if
> you want the open look. Pier spacing/clearance/support spacing are tunable in
> `mesh_generator`.

### Minimum printable feature

**Thinnest feature (mm)** removes anything too thin to print — hairline
sliver buildings, one-pixel roads, thin tabs left by cropping. It's a
morphological *opening* (erode by half the width, then dilate back), so
sub-threshold slivers and spikes disappear while everything at or above the
threshold is untouched. Thin bridge elements (posts, cables, hangers, arch ribs)
are floored to the same value. Default is 0.1 mm; set it to your nozzle /
resolution (e.g. 0.4 mm for a 0.4 mm FDM nozzle) to strip anything that printer
can't resolve.

### Print supports

**Add print supports** (on by default) detects overhangs that couldn't print
flat and adds thin, integrated posts from the underside down to the base or
terrain. In practice the case that needs this is the **bridge deck** (buildings
are vertical, roofs slope upward, and terrain is a heightmap — none overhang).
Under each bridge no downward-facing span is left unsupported by more than
`SUPPORT_MAX_SPAN_MM` (8 mm); the posts are `SUPPORT_POST_MM` (0.9 mm) squares
that weld deck-to-ground and snip off if you'd rather print with slicer supports.

### Modular desk frame kit (Desk Block)

With **Desk Block** selected, Generate also produces the shop's **V2 frame
design** as two extra STLs, downloadable right next to the city tile:

| Part | What it is | How to print |
|---|---|---|
| **Frame base** | 150.4 × 200.4 × 14.35 mm tray with a 125.6 × 175.6 mm pocket (0.3 mm clearance per side around the tile); the tile's 8 mm base sits flush with the top. The 63° front chamfer carries the **city name, engraved** (or raised) at the size and position of the original design. A slot with three locating pins at the back takes the arm. | Upright, as exported. No supports. |
| **Light arm** | L-bracket with a Ø 69.85 mm disc over the map for an LED puck light. Its post slides into the base slot (0.3 mm clearance per side) over the pins. | Exported **upside-down** on the flat top of the disc. Print as-is, no supports. |

The design files live in `src/assets/frame/`: `desk_base_blank.stl` is the
base with its sample name filled in and its pocket widened 0.3 mm per side, so each order's name is engraved fresh;
`desk_light_arm.stl` is the arm, used unchanged. To update the design,
replace those files (same coordinate frame: tile centred at X = Y = 0, front =
−Y) and adjust the measured constants at the top of `src/frame_generator.py`.

### Terrain / elevation

By default the ground is flat (which backlights most evenly). Turn on **"Add
real hills"** and the app downloads a Digital Elevation Model,
builds a **topographic base**, and **drapes the city onto the hills** — so
places like San Francisco, Rome or Lisbon actually read as hilly.

- **Data:** sampled on a grid from a public elevation API (OpenTopoData SRTM
  30 m, then Open-Elevation as fallback) — no key, cached.
- **Draping:** each building/landmark sits on the ground height at its footprint;
  water, roads and parks are laid as thin layers that follow the surface.
- **Controls:** **Hill exaggeration ×** (real relief is subtle at map scale)
  and **Tallest hill (mm)** to keep prints sensible. The lowest ground
  still keeps a solid base thickness, and the result stays watertight.
- **Tiling:** the Tier-3 mega map samples terrain at exact tile edges, so the
  four tiles line up seamlessly.
- **Note:** with terrain on, water/roads drape on the surface instead of being
  carved into a flat base, and the base is uneven — worth considering for the
  backlit tiers. It's **opt-in** and off by default.

## Project structure

```
app.py                       Streamlit page: location, settings panel, preview stage, downloads
.streamlit/config.toml       colours, font, light and dark themes
src/
  osm_fetcher.py             OSM retrieval, validation, dynamic UTM projection (cached)
  terrain.py                 DEM fetch (elevation API) + per-tile heightmap (cached)
  geometry_processor.py      shapely/geopandas: crop, union, buffer, simplify, landmark
                             grouping, tiling, terrain draping, scale → mm
  landmark_models.py         Wikidata/Commons + Sketchfab model resolver + stitching (cached)
  roofs.py                   walls + roof as one solid, cut to the real footprint
  mesh_generator.py          trimesh: base/terrain solid, extrusion, carving, draping,
                             model injection, weld, centering, STL export
  frame_generator.py         modular desk frame kit: name-plate base + plug-in light arm
  map_preview.py             2D map preview as SVG, with the product's crop outlined
  viewer.py / viewer.html    in-browser WebGL 3D preview
requirements.txt
```

The OSM fetch layer is wrapped in `@st.cache_data` keyed on `(lat, lon, radius)`;
landmark-model downloads are cached separately by Wikidata id / name. Toggling
detail, height or model options recomputes the mesh only — never the OSM data.

---

### How it stays fast

- Heavy geo and mesh libraries load in the background after the page appears.
- Map servers are raced: if one is silent for 10 s, the next is asked too
  (`osm_fetcher.HEDGE_AFTER_S`). The nearby-landmark lookup never holds up the page.
- Settings are a Streamlit fragment, so a slider reruns only its own panel.
- Both previews are drawn by the browser instead of matplotlib.

---

## 3D printing notes

- **Orientation:** print flat, as exported — the bottom is flush at `Z = 0` and
  the model is centered at `X = 0, Y = 0`.
- **Watertight / manifold:** by default tiles are assembled by fast
  concatenation with buildings embedded `0.2 mm` into the base (slicer-safe).
  Enable **"Weld into one solid"** for a true boolean union if your slicer
  is strict — it's slower but yields a single closed solid.
- **Carved features:** water and roads are recessed into the base top as
  negative space (depth capped at `1.2 mm` or 60% of base thickness). Toggle
  off if you prefer a flat base.
- **Backlighting (Tiers 2 & 3):** the thin `2.5 mm` base is designed to diffuse
  integrated LED light; print the base layer in a translucent filament.
- **Detail fidelity:** small sheds and unique footprints are intentionally
  **not** culled. Simplification only removes redundant colinear vertices, so
  architectural micro-detail is preserved.

### Tunable defaults

| Parameter | Location | Default |
|---|---|---|
| Level height | `geometry_processor.LEVEL_HEIGHT_M` | 3.0 m, unless learned locally |
| Heights by type (when unmapped) | `geometry_processor.TYPICAL_HEIGHT_M` | by building type |
| Thinnest spire / flattest roof printed | `geometry_processor.MIN_SPIRE_MM / MIN_ROOF_MM` | 0.8 / 0.3 mm |
| Detail-level simplify tolerances | `geometry_processor.DETAIL_LEVELS` | 0.0–0.30 m |
| Max relief height (cap) | `max_mm` in `app.PRESETS` | 50 / 100 / 150 mm by product |
| Landmark height thresholds | `geometry_processor.LANDMARK_*_HEIGHT_M` | 60 / 120 m |
| Terrain exaggeration / cap | `geometry_processor.DEFAULT_TERRAIN_EXAGG / _CAP_MM` | 2.0× / 25 mm |
| Terrain grid / tile resolution | `terrain.fetch_terrain grid_n`, `TERRAIN_TILE_RES` | 56 / 48 |
| Height bin size | `geometry_processor.HEIGHT_BIN_MM` | 0.1 mm |
| Road / waterway widths | `geometry_processor.ROAD_WIDTH_M / WATERWAY_WIDTH_M` | by OSM class, unless mapped |
| Raised road height | `mesh_generator.ROAD_RAISE_MM` | 0.6 mm |
| Bridge clearance / deck / pier spacing | `mesh_generator.BRIDGE_CLEARANCE_MM / _DECK_MM / _PIER_SPACING_MM` | 2.2 / 0.9 / 16 mm |
| Print support max span / post size | `mesh_generator.SUPPORT_MAX_SPAN_MM / SUPPORT_POST_MM` | 8 / 0.9 mm |
| Minimum printable feature | `geometry_processor.DEFAULT_MIN_FEATURE_MM` | 0.1 mm |
| Carve depth | `mesh_generator.CARVE_MAX_MM` | 1.2 mm |
| Building base embed | `mesh_generator.EMBED_MM` | 0.2 mm |
| Park pad thickness | `mesh_generator.PARK_MAX_MM` | 0.8 mm |

---

## Tech stack

Streamlit · osmnx · geopandas · shapely · pyproj · trimesh · manifold3d ·
mapbox-earcut · requests (Wikidata/Commons/Sketchfab) · matplotlib
