"""Interactive 3D preview: packs meshes into one self-contained WebGL page.

The browser does the drawing, so rotating, zooming and toggling the frame never
touch the server. Vertices are quantised to 16 bits (about 0.004 mm on a 250 mm
tile) and gzipped: a full downtown tile is a few hundred kilobytes. This is a
preview only; the STL downloads are untouched.
"""

from __future__ import annotations

import base64
import gzip
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

_TEMPLATE = Path(__file__).with_name("viewer.html")
MAX_TRIANGLES = 1_500_000          # beyond this a browser tab may run out of memory

TILE_COLOR = (0.93, 0.93, 0.91)
FRAME_COLOR = (0.23, 0.245, 0.26)


@dataclass(frozen=True)
class PackedMesh:
    """One mesh, quantised and ready to embed."""

    verts: bytes                   # uint16 x, y, z, padding per vertex
    faces: bytes                   # uint32 indices
    n_verts: int
    n_index: int
    lo: tuple[float, float, float]
    scale: tuple[float, float, float]


def pack(mesh) -> PackedMesh:
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.uint32)
    lo = v.min(axis=0)
    scale = np.maximum(v.max(axis=0) - lo, 1e-6)
    q = np.zeros((len(v), 4), dtype=np.uint16)
    q[:, :3] = np.round((v - lo) / scale * 65535)
    return PackedMesh(q.tobytes(), f.tobytes(), len(v), f.size,
                      tuple(lo.tolist()), tuple(scale.tolist()))


@lru_cache(maxsize=1)
def _template() -> str:
    return _TEMPLATE.read_text(encoding="utf-8")


def build_html(tiles: list[tuple[PackedMesh, tuple[float, float, float], float]],
               frame: list[PackedMesh] = (), lamp: tuple[float, float, float] | None = None
               ) -> str | None:
    """The viewer page. ``tiles``: (mesh, offset_mm, base_plate_mm) per tile.

    Returns None when the model is too heavy to preview in a browser.
    """
    items = [(m, off, TILE_COLOR, "tile", (off[2] + base, off[2] + base + 14.0))
             for m, off, base in tiles]
    items += [(m, (0.0, 0.0, 0.0), FRAME_COLOR, "frame", (-2.0, -1.0)) for m in frame]
    if sum(m.n_index for m, *_ in items) // 3 > MAX_TRIANGLES:
        return None

    blob, parts, pos = [], [], 0
    for m, off, color, group, shade in items:
        parts.append({"v": pos, "f": pos + len(m.verts), "nv": m.n_verts, "nf": m.n_index,
                      "lo": m.lo, "scale": m.scale, "off": off, "color": color,
                      "group": group, "shade": shade})
        blob += [m.verts, m.faces]
        pos += len(m.verts) + len(m.faces)
    data = base64.b64encode(gzip.compress(b"".join(blob), compresslevel=3)).decode()
    meta = json.dumps({"parts": parts, "lamp": lamp})
    return _template().replace("__META__", meta).replace("__DATA__", data)
