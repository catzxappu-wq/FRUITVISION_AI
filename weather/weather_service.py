"""
FRUITVISION AI - Open-Meteo Weather Service & Agricultural Advisory Engine (Phase 8)
Fetches real meteorological observations (current + 7-day historical) from Open-Meteo,
computes produce-specific storage stress & shelf-life advisories, and never overrides
or fabricates visual predictions.
"""

from __future__ import annotations

import socket
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

# Prefer IPv4 on Windows networks with intermittent IPv6 routing
_ORIG_GAI = socket.getaddrinfo


def _ipv4_gai(host, port, family=0, type=0, proto=0, flags=0):
    try:
        return _ORIG_GAI(host, port, socket.AF_INET, type, proto, flags)
    except socket.gaierror:
        return _ORIG_GAI(host, port, family, type, proto, flags)


socket.getaddrinfo = _ipv4_gai

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config  # noqa: E402
from data_collection.produce_catalog import CATALOG, ProduceSpec  # noqa: E402


def geocode_location(location_name: str) -> Optional[Dict[str, Any]]:
    """Resolve a city/region name to coordinates using Open-Meteo Geocoding API."""
    if not location_name or not location_name.strip():
        return None
    try:
        resp = requests.get(
            Config.OPEN_METEO_GEOCODE_URL,
            params={"name": location_name.strip(), "count": 1, "language": "en", "format": "json"},
            timeout=Config.WEATHER_REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        results = resp.json().get("results") or []
        if not results:
            return None
        top = results[0]
        return {
            "location_name": f"{top.get('name')}, {top.get('country', '')}".strip(", "),
            "latitude": float(top["latitude"]),
            "longitude": float(top["longitude"]),
        }
    except Exception:
        return None


def fetch_weather_by_coords(
    latitude: float,
    longitude: float,
    location_label: str = "",
) -> Dict[str, Any]:
    """
    Fetch real current weather + past 7 days daily summary from Open-Meteo Forecast API.
    Returns {'available': False, ...} cleanly on network/API failure (never fabricated).
    """
    try:
        resp = requests.get(
            Config.OPEN_METEO_FORECAST_URL,
            params={
                "latitude": latitude,
                "longitude": longitude,
                "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
                "daily": "temperature_2m_mean,relative_humidity_2m_mean,precipitation_sum",
                "past_days": 7,
                "forecast_days": 1,
                "timezone": "auto",
            },
            timeout=Config.WEATHER_REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        cur = data.get("current", {})
        daily = data.get("daily", {})

        temps = [t for t in (daily.get("temperature_2m_mean") or []) if t is not None]
        hums = [h for h in (daily.get("relative_humidity_2m_mean") or []) if h is not None]
        rains = [r for r in (daily.get("precipitation_sum") or []) if r is not None]

        hist_7d_temp = round(sum(temps[:-1]) / max(1, len(temps[:-1])), 2) if len(temps) > 1 else cur.get("temperature_2m")
        hist_7d_hum = round(sum(hums[:-1]) / max(1, len(hums[:-1])), 2) if len(hums) > 1 else cur.get("relative_humidity_2m")
        hist_7d_rain = round(sum(rains[:-1]), 2) if len(rains) > 1 else 0.0

        return {
            "available": True,
            "location_name": location_label or f"{latitude:.3f}, {longitude:.3f}",
            "latitude": round(float(latitude), 4),
            "longitude": round(float(longitude), 4),
            "observation_timestamp": cur.get("time", datetime.now(timezone.utc).isoformat()),
            "temperature_c": float(cur.get("temperature_2m", 0.0)),
            "relative_humidity_pct": float(cur.get("relative_humidity_2m", 0.0)),
            "rainfall_mm": float(cur.get("precipitation", 0.0)),
            "wind_speed_kmh": float(cur.get("wind_speed_10m", 0.0)),
            "hist_7d_avg_temp_c": float(hist_7d_temp) if hist_7d_temp is not None else None,
            "hist_7d_avg_humidity_pct": float(hist_7d_hum) if hist_7d_hum is not None else None,
            "hist_7d_rainfall_mm": float(hist_7d_rain),
            "source_api": "Open-Meteo Forecast & Past-7D API",
        }
    except Exception as exc:
        return {
            "available": False,
            "location_name": location_label or f"{latitude}, {longitude}",
            "latitude": latitude,
            "longitude": longitude,
            "error": str(exc),
            "source_api": "Open-Meteo (Unavailable)",
        }


def fetch_weather_for_location(
    location_name: Optional[str] = None,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
) -> Dict[str, Any]:
    """Fetch real weather via coordinates or geocoded location name."""
    if latitude is not None and longitude is not None:
        return fetch_weather_by_coords(latitude, longitude, location_label=location_name or "")
    if location_name:
        geo = geocode_location(location_name)
        if geo:
            return fetch_weather_by_coords(
                geo["latitude"], geo["longitude"], location_label=geo["location_name"]
            )
        return {
            "available": False,
            "location_name": location_name,
            "error": f"Could not geocode location '{location_name}' via Open-Meteo.",
            "source_api": "Open-Meteo Geocoding",
        }
    return {
        "available": False,
        "location_name": "Not specified",
        "error": "No location or coordinates provided.",
        "source_api": "Open-Meteo",
    }


def fetch_historical_weather_series(
    latitude: float, longitude: float, start_date: str, end_date: str, location_name: str = ""
) -> List[Dict[str, Any]]:
    """Fetch genuine historical daily weather records from Open-Meteo Archive API."""
    resp = requests.get(
        Config.OPEN_METEO_ARCHIVE_URL,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "start_date": start_date,
            "end_date": end_date,
            "daily": "temperature_2m_mean,temperature_2m_min,temperature_2m_max,relative_humidity_2m_mean,precipitation_sum,wind_speed_10m_max",
            "timezone": "auto",
        },
        timeout=15,
    )
    resp.raise_for_status()
    daily = resp.json().get("daily", {})
    dates = daily.get("time", [])
    rows: List[Dict[str, Any]] = []
    for i, dt in enumerate(dates):
        t_mean = (daily.get("temperature_2m_mean") or [None])[i]
        h_mean = (daily.get("relative_humidity_2m_mean") or [None])[i]
        if t_mean is None or h_mean is None:
            continue
        rows.append(
            {
                "location_name": location_name,
                "latitude": latitude,
                "longitude": longitude,
                "observation_date": dt,
                "temperature_c": float(t_mean),
                "temp_min_c": float((daily.get("temperature_2m_min") or [t_mean])[i] or t_mean),
                "temp_max_c": float((daily.get("temperature_2m_max") or [t_mean])[i] or t_mean),
                "relative_humidity_pct": float(h_mean),
                "rainfall_mm": float((daily.get("precipitation_sum") or [0.0])[i] or 0.0),
                "wind_speed_kmh": float((daily.get("wind_speed_10m_max") or [0.0])[i] or 0.0),
            }
        )
    return rows


def generate_weather_advisory(
    produce_name: str,
    ripeness_stage: str,
    freshness_label: str,
    weather: Dict[str, Any],
    exposure_type: str = "ambient",
    storage_condition: str = "unrefrigerated",
) -> Dict[str, Any]:
    """
    Generate produce-specific weather-adaptive agricultural recommendations.
    Strictly advisory: never overrides visual ripeness or freshness predictions.
    """
    spec: Optional[ProduceSpec] = CATALOG.resolve(produce_name)
    opt_t_min, opt_t_max = spec.optimal_temp_c if spec else (4.0, 12.0)
    opt_h_min, opt_h_max = spec.optimal_humidity_pct if spec else (85.0, 95.0)
    ethylene = spec.ethylene_sensitive if spec else False
    base_shelf = spec.typical_shelf_life_days if spec else 7

    recommendations: List[str] = []
    risk_level = "Low"

    if freshness_label == "defective_rotten":
        recommendations.append(
            "Visible deterioration/spoilage detected: isolate immediately from healthy batch to prevent cross-spoilage."
        )
        risk_level = "High"
    elif ripeness_stage in ("overripe",):
        recommendations.append(
            "Produce appears visually overripe: prioritize immediate consumption, processing, or local sale within 24 hours."
        )
        risk_level = "High"
    elif ripeness_stage in ("ripe", "Red-Ripe"):
        recommendations.append(
            "Optimal visual ripeness for harvest/retail; keep cool to slow post-harvest softening."
        )
    elif ripeness_stage in ("unripe", "Green"):
        recommendations.append(
            "Visually unripe: hold in ventilated ambient/ripening storage before retail display."
        )

    if not weather.get("available"):
        recommendations.append(
            f"Live weather unavailable ({weather.get('error', 'offline')}). "
            f"Maintain target storage at {opt_t_min}–{opt_t_max}°C and {opt_h_min}–{opt_h_max}% RH."
        )
        return {
            "weather_available": False,
            "risk_level": risk_level,
            "optimal_temp_range_c": [opt_t_min, opt_t_max],
            "optimal_humidity_range_pct": [opt_h_min, opt_h_max],
            "recommendations": recommendations,
            "disclaimer": "Visual inspection & weather advisories are decision-support tools and do not certify food safety or internal contamination.",
        }

    temp = float(weather["temperature_c"])
    hum = float(weather["relative_humidity_pct"])
    rain = float(weather.get("rainfall_mm", 0.0))

    if storage_condition == "refrigerated":
        recommendations.append(
            f"Refrigerated storage selected: target {opt_t_min}–{opt_t_max}°C (chilling-sensitive tropical produce should not drop below {opt_t_min}°C)."
        )
    else:
        if temp > opt_t_max + 8.0:
            risk_level = "High"
            recommendations.append(
                f"High ambient heat ({temp:.1f}°C vs optimal {opt_t_min}–{opt_t_max}°C) accelerates respiration and softening. Move to shaded pre-cooling or cold storage."
            )
        elif temp < opt_t_min - 3.0 and exposure_type == "outdoor":
            risk_level = "Moderate" if risk_level == "Low" else risk_level
            recommendations.append(
                f"Low ambient temperature ({temp:.1f}°C) may cause chilling injury in sensitive crops; protect outdoor produce."
            )

        if hum > 88.0 and (temp > 22.0 or rain > 2.0):
            risk_level = "High"
            recommendations.append(
                f"Warm humid conditions ({hum:.0f}% RH, {rain:.1f} mm rain) elevate fungal/mould risk. Ensure dry airflow and avoid sealed plastic bags."
            )
        elif hum < opt_h_min - 15.0:
            if risk_level == "Low":
                risk_level = "Moderate"
            recommendations.append(
                f"Dry air ({hum:.0f}% RH vs optimal {opt_h_min}–{opt_h_max}% RH) increases moisture loss and shrivelling; use ventilated crates or misting where appropriate."
            )

    if ethylene:
        recommendations.append(
            "Ethylene-sensitive produce: store separately from high ethylene emitters (ripe bananas, apples, mangoes, tomatoes)."
        )

    # Estimate adjusted shelf-life guidance (heuristic advisory)
    temp_penalty = max(0.0, (temp - opt_t_max) * 0.04) if storage_condition != "refrigerated" else 0.0
    est_days = max(1, int(round(base_shelf * max(0.25, 1.0 - temp_penalty))))

    return {
        "weather_available": True,
        "risk_level": risk_level,
        "estimated_ambient_shelf_life_days": est_days,
        "optimal_temp_range_c": [opt_t_min, opt_t_max],
        "optimal_humidity_range_pct": [opt_h_min, opt_h_max],
        "recommendations": recommendations,
        "disclaimer": "Visual inspection & weather advisories support quality sorting only and do not verify food safety or detect internal contamination.",
    }
