"""Render a chip with one version's crown polygons (and the AOI outline) for the gallery."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw
from pyproj import Transformer

COLORS = {"ordinary_tree": (34, 197, 94), "group_of_trees": (250, 204, 21)}


def render_chip(chip_path: Path, record: Optional[dict], georef: dict, size: int,
                aoi_lonlat: Optional[list], out: Path) -> Path:
    if out.exists():
        return out
    im = Image.open(chip_path).convert("RGB")
    scale = size / im.width
    im = im.resize((size, int(im.height * scale)), Image.LANCZOS)
    if record is not None:
        overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)
        for o in record.get("objects", []):
            pts = o.get("fused_polygon") or o.get("polygon")
            if not pts or len(pts) < 3:
                continue
            col = COLORS.get(o.get("accepted_hazard_class") or "", (96, 165, 250))
            d.polygon([(x * scale, y * scale) for x, y in pts], fill=col + (60,), outline=col + (230,))
        im = Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")
    if aoi_lonlat:
        minx, miny, maxx, maxy = georef["bounds"]
        tf = Transformer.from_crs("EPSG:4326", georef["crs"], always_xy=True)
        pts = []
        for lon, lat in aoi_lonlat:
            x, y = tf.transform(lon, lat)
            pts.append(((x - minx) / (maxx - minx) * im.width, (maxy - y) / (maxy - miny) * im.height))
        ImageDraw.Draw(im).line(pts + [pts[0]], fill=(239, 68, 68), width=max(2, size // 256))
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out, "JPEG", quality=85)
    return out
