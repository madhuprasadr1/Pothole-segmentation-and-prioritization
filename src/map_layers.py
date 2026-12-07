"""Server-side pydeck layer specification builder for the live 3D pothole map."""
from __future__ import annotations

import json
import math
import os
import time
from urllib.parse import quote

import pydeck as pdk

from geo_db import GeoRepository

BAND_COLORS = {
    "P1": [239, 68, 68, 230],
    "P2": [245, 158, 11, 225],
    "P3": [34, 197, 94, 215],
}

FOOTPRINT_COLORS = {
    "P1": [239, 68, 68, 95],
    "P2": [245, 158, 11, 85],
    "P3": [34, 197, 94, 80],
}

VEHICLE_ICON_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='64' height='64' viewBox='0 0 64 64'>"
    "<circle cx='32' cy='32' r='26' fill='rgba(14,165,233,0.22)' stroke='#38bdf8' stroke-width='3'/>"
    "<polygon points='32,8 50,50 32,40 14,50' fill='#38bdf8' stroke='#ffffff' stroke-width='2.5'/>"
    "</svg>"
)
VEHICLE_ICON_DATA = {
    "url": "data:image/svg+xml;charset=utf-8," + quote(VEHICLE_ICON_SVG),
    "width": 64,
    "height": 64,
    "anchorY": 32,
    "anchorX": 32,
}


def compute_bounds_view_state(potholes: list[dict], latest_vehicle: dict | None = None, pitch: float = 55.0) -> dict:
    """Compute a centered ViewState covering visible potholes (or latest vehicle, or default)."""
    pts = [(float(p["lat"]), float(p["lon"])) for p in potholes]
    if not pts and latest_vehicle is not None:
        pts = [(float(latest_vehicle["lat"]), float(latest_vehicle["lon"]))]
    if not pts:
        return {"latitude": 12.9716, "longitude": 77.5946, "zoom": 15.5, "pitch": pitch, "bearing": 0.0}

    lats = [p[0] for p in pts]
    lons = [p[1] for p in pts]
    c_lat = (min(lats) + max(lats)) / 2.0
    c_lon = (min(lons) + max(lons)) / 2.0
    span_deg = max(max(lats) - min(lats), (max(lons) - min(lons)) * max(0.2, math.cos(math.radians(c_lat))))
    if span_deg < 0.0005:
        zoom = 17.5
    elif span_deg < 0.002:
        zoom = 16.5
    elif span_deg < 0.008:
        zoom = 15.0
    elif span_deg < 0.03:
        zoom = 13.5
    elif span_deg < 0.15:
        zoom = 11.5
    else:
        zoom = 9.5
    return {"latitude": round(c_lat, 6), "longitude": round(c_lon, 6), "zoom": zoom, "pitch": pitch, "bearing": 0.0}


def build_deck_spec(
    repo: GeoRepository,
    bands: set[str] | None = None,
    min_conf: float = 0.0,
    window: str = "all",
    theme: str = "dark",
    density: str = "none",
    enabled_layers: set[str] | None = None,
    pulse_recent_s: float = 10.0,
    now_ts: float | None = None,
) -> dict:
    """Construct full pydeck JSON spec + filtered records + summary stats."""
    now = time.time() if now_ts is None else float(now_ts)
    active = enabled_layers if enabled_layers is not None else {"columns", "pulse", "density", "paths", "vehicle", "labels"}

    potholes = repo.list_potholes(bands=bands, min_conf=min_conf, window=window, now_ts=now)
    paths, latest_vehicle = repo.list_vehicle_paths(window=window, now_ts=now)
    stats = repo.get_stats()

    enriched = []
    recent_ring = []
    p1_labels = []
    for p in potholes:
        band_name = p["band"]
        score = float(p["score"])
        area_pct = float(p.get("max_area_pct", 100.0 * float(p.get("max_area_ratio", 0.02))))
        elevation = round(max(4.0, score * 0.45), 2)
        radius = round(max(2.0, min(10.0, 2.2 + area_pct * 0.45)), 2)
        age_s = max(0.0, now - float(p["last_seen"]))
        is_recent = age_s <= float(pulse_recent_s)
        item = {
            **p,
            "color": BAND_COLORS.get(band_name, BAND_COLORS["P3"]),
            "footprint_color": FOOTPRINT_COLORS.get(band_name, FOOTPRINT_COLORS["P3"]),
            "elevation": elevation,
            "radius": radius,
            "age_s": round(age_s, 1),
            "is_recent": is_recent,
            "label_text": f"P1 #{p['rank']}",
            "label_pos": [float(p["lon"]), float(p["lat"]), elevation + 4.0],
        }
        enriched.append(item)
        if is_recent:
            recent_ring.append({
                **item,
                "pulse_radius": round(radius * 2.4, 2),
                "pulse_color": [248, 113, 113, 220] if band_name == "P1" else [251, 191, 36, 210],
            })
        if band_name == "P1":
            p1_labels.append(item)

    layers: list[pdk.Layer] = []

    if "density" in active and enriched:
        if density == "heatmap":
            layers.append(
                pdk.Layer(
                    "HeatmapLayer",
                    id="potholes-heatmap",
                    data=enriched,
                    get_position=["lon", "lat"],
                    get_weight="score",
                    radius_pixels=48,
                    intensity=1.2,
                    threshold=0.05,
                    opacity=0.65,
                )
            )
        elif density == "hexagon":
            layers.append(
                pdk.Layer(
                    "HexagonLayer",
                    id="potholes-hexagon",
                    data=enriched,
                    get_position=["lon", "lat"],
                    get_elevation_weight="score",
                    elevation_scale=1.2,
                    elevation_range=[0, 90],
                    radius=12,
                    extruded=True,
                    pickable=True,
                    opacity=0.55,
                )
            )

    if "paths" in active and paths:
        styled_paths = [
            {
                **pa,
                "color": [192, 132, 252, 215] if pa.get("gps_mode") == "simulated" else [56, 189, 248, 215],
            }
            for pa in paths
        ]
        layers.append(
            pdk.Layer(
                "PathLayer",
                id="vehicle-path",
                data=styled_paths,
                get_path="path",
                get_color="color",
                width_scale=1,
                width_min_pixels=3,
                width_max_pixels=7,
                pickable=False,
            )
        )

    if "columns" in active:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                id="potholes-footprint",
                data=enriched,
                get_position=["lon", "lat"],
                get_radius="radius",
                get_fill_color="footprint_color",
                radius_units=pdk.types.String("meters"),
                radius_min_pixels=4,
                pickable=True,
            )
        )
        layers.append(
            pdk.Layer(
                "ColumnLayer",
                id="potholes-column",
                data=enriched,
                get_position=["lon", "lat"],
                get_elevation="elevation",
                get_fill_color="color",
                radius=2.8,
                elevation_scale=1,
                extruded=True,
                disk_resolution=16,
                coverage=0.92,
                pickable=True,
                auto_highlight=True,
                highlight_color=[255, 255, 255, 135],
            )
        )

    if "pulse" in active and recent_ring:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                id="potholes-pulse",
                data=recent_ring,
                get_position=["lon", "lat"],
                get_radius="pulse_radius",
                get_line_color="pulse_color",
                get_fill_color=[0, 0, 0, 0],
                stroked=True,
                filled=False,
                line_width_min_pixels=2,
                radius_units=pdk.types.String("meters"),
                radius_min_pixels=8,
                pickable=False,
            )
        )

    if "vehicle" in active and latest_vehicle is not None:
        v_item = {
            **latest_vehicle,
            "icon_data": VEHICLE_ICON_DATA,
            "icon_angle": round((360.0 - float(latest_vehicle.get("heading_deg") or 0.0)) % 360.0, 1),
        }
        layers.append(
            pdk.Layer(
                "IconLayer",
                id="vehicle-icon",
                data=[v_item],
                get_icon="icon_data",
                get_position=["lon", "lat"],
                get_angle="icon_angle",
                get_size=34,
                size_units=pdk.types.String("pixels"),
                pickable=True,
            )
        )

    if "labels" in active and p1_labels:
        layers.append(
            pdk.Layer(
                "TextLayer",
                id="potholes-labels",
                data=p1_labels,
                get_position="label_pos",
                get_text="label_text",
                get_size=12,
                get_color=[255, 255, 255, 245],
                get_background_color=[185, 28, 28, 220],
                background=True,
                background_padding=[4, 2, 4, 2],
                get_pixel_offset=[0, -6],
                size_units=pdk.types.String("pixels"),
                billboard=True,
                pickable=False,
            )
        )

    mapbox_key = os.environ.get("MAPBOX_API_KEY", "").strip() or None
    if theme == "satellite" and mapbox_key:
        map_style = pdk.map_styles.MAPBOX_SATELLITE
        map_provider = "mapbox"
    elif theme == "light":
        map_style = pdk.map_styles.CARTO_LIGHT
        map_provider = "carto"
    else:
        map_style = pdk.map_styles.CARTO_DARK
        map_provider = "carto"

    init_vs = compute_bounds_view_state(enriched, latest_vehicle, pitch=55.0)
    view_state = pdk.ViewState(
        latitude=init_vs["latitude"],
        longitude=init_vs["longitude"],
        zoom=init_vs["zoom"],
        pitch=init_vs["pitch"],
        bearing=init_vs["bearing"],
        max_pitch=82,
    )

    deck = pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        map_style=map_style,
        map_provider=map_provider,
        api_keys={"mapbox": mapbox_key} if mapbox_key else None,
        tooltip=False,
    )
    deck_json = json.loads(deck.to_json())

    return {
        "rev": repo.get_rev(),
        "deck": deck_json,
        "bounds_view_state": init_vs,
        "latest_vehicle": latest_vehicle,
        "has_mapbox": bool(mapbox_key),
        "potholes": potholes,
        "stats": stats,
        "filtered_count": len(potholes),
    }
