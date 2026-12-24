"""
app.py  (Owned by Member 4)
---------------------------
Interactive Streamlit Live Demo UI for:
"Smart Metro & Last-Mile Commute Optimizer (Hyderabad Context)"

Features:
- One-click Demo Scenario Presets + Swap Stations button
- 100% Offline Interactive SVG Hyderabad Transit Map with live route glow & tooltips
- Color-coded visual route timeline with mode badges & transfer chips
- Live Weather What-If Simulator (Clear vs Rain vs Heavy_Rain)
- Clean side-by-side comparison charts, risk gauge bar, and station inspector
- Zero extra dependencies beyond streamlit, pandas, scikit-learn

Run locally with:
    pip install -r requirements.txt
    streamlit run app.py
"""

from __future__ import annotations

import html
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.rules_and_planner import (
    build_state_space_plan,
    get_station_names,
    load_knowledge_base,
    run_forward_chaining,
)
from src.search_and_csp import (
    a_star_search,
    check_csp_constraints,
    solve_csp_fallback,
    uniform_cost_search,
)
from src.uncertainty_ml import (
    compute_bayesian_delay_risk,
    get_cpt_dataframe,
    predict_delay_category,
    train_delay_classifier,
)

# =============================================================================
# PAGE CONFIG & SUBTLE POLISHED STYLING
# =============================================================================

st.set_page_config(
    page_title="Hyderabad Commute Optimizer",
    page_icon="🚇",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .hero-banner {
        background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 55%, #0f766e 100%);
        color: #f8fafc;
        padding: 1.25rem 1.6rem;
        border-radius: 16px;
        margin-bottom: 1rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.25);
      }
      .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.02em;
      }
      .hero-sub {
        font-size: 0.95rem;
        color: #cbd5e1;
        margin-top: 0.3rem;
      }
      .kpi-card {
        background: rgba(30, 41, 59, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 14px;
        padding: 0.95rem 1.1rem;
      }
      .kpi-label {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.25rem;
      }
      .kpi-value {
        font-size: 1.65rem;
        font-weight: 800;
        line-height: 1.15;
      }
      .kpi-sub {
        font-size: 0.78rem;
        margin-top: 0.25rem;
      }
      .risk-track {
        width: 100%;
        height: 12px;
        background: rgba(148, 163, 184, 0.22);
        border-radius: 999px;
        overflow: hidden;
        margin: 0.5rem 0 0.75rem 0;
      }
      .risk-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.3s ease;
      }
      .timeline-wrap {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.45rem;
        padding: 0.95rem 1rem;
        border-radius: 14px;
        background: rgba(15, 23, 42, 0.45);
        border: 1px solid rgba(148, 163, 184, 0.2);
        margin-bottom: 0.85rem;
      }
      .hub-pill {
        background: #f8fafc;
        color: #0f172a;
        font-weight: 700;
        font-size: 0.88rem;
        padding: 0.32rem 0.72rem;
        border-radius: 999px;
        white-space: nowrap;
      }
      .hub-start { background: #dcfce7; color: #166534; border: 1.5px solid #22c55e; }
      .hub-end   { background: #fee2e2; color: #991b1b; border: 1.5px solid #ef4444; }
      .leg-chip {
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.24rem 0.6rem;
        border-radius: 8px;
        color: #fff;
        white-space: nowrap;
      }
      .mode-blue  { background: #2563eb; }
      .mode-red   { background: #dc2626; }
      .mode-green { background: #16a34a; }
      .mode-bus   { background: #d97706; }
      .mode-auto  { background: #7c3aed; }
      .transfer-chip {
        font-size: 0.72rem;
        color: #fbbf24;
        border: 1px dashed #fbbf24;
        border-radius: 999px;
        padding: 0.14rem 0.45rem;
      }
      .badge-pass {
        display: inline-block;
        background: rgba(34, 197, 94, 0.18);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.45);
        padding: 0.1rem 0.5rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
      }
      .badge-fail {
        display: inline-block;
        background: rgba(239, 68, 68, 0.18);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.45);
        padding: 0.1rem 0.5rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# CACHED LOADERS & SESSION STATE CALLBACKS
# =============================================================================

@st.cache_data
def get_kb():
    return load_knowledge_base()


@st.cache_resource
def get_ml_bundle():
    return train_delay_classifier()


kb = get_kb()
ml_bundle = get_ml_bundle()
stations = get_station_names(kb)

# Initialize sidebar widget state once
if "src" not in st.session_state:
    st.session_state["src"] = "Uppal" if "Uppal" in stations else stations[0]
if "dst" not in st.session_state:
    st.session_state["dst"] = "Charminar" if "Charminar" in stations else stations[1]
if "weather" not in st.session_state:
    st.session_state["weather"] = "Clear"
if "peak_hour" not in st.session_state:
    st.session_state["peak_hour"] = False
if "max_budget" not in st.session_state:
    st.session_state["max_budget"] = 80
if "max_transfers" not in st.session_state:
    st.session_state["max_transfers"] = 2
if "accessibility" not in st.session_state:
    st.session_state["accessibility"] = False


def apply_preset(src, dst, weather, peak_hour, budget, transfers, access):
    st.session_state["src"] = src
    st.session_state["dst"] = dst
    st.session_state["weather"] = weather
    st.session_state["peak_hour"] = peak_hour
    st.session_state["max_budget"] = budget
    st.session_state["max_transfers"] = transfers
    st.session_state["accessibility"] = access


def swap_stations():
    old_src = st.session_state["src"]
    st.session_state["src"] = st.session_state["dst"]
    st.session_state["dst"] = old_src


# =============================================================================
# VISUAL HELPERS (OFFLINE INTERACTIVE SVG MAP + TIMELINE)
# =============================================================================

def _mode_style(mode: str, line: str) -> tuple[str, str, str]:
    """Return (css_class, icon, hex_color) for a transit leg."""
    if mode == "Metro":
        if line == "Blue":
            return "mode-blue", "🚇", "#3b82f6"
        if line == "Red":
            return "mode-red", "🚇", "#ef4444"
        return "mode-green", "🚇", "#22c55e"
    if mode == "Bus":
        return "mode-bus", "🚌", "#f59e0b"
    return "mode-auto", "🛺", "#a855f7"


def render_route_timeline(route: dict) -> str:
    """Build color-coded HTML pill timeline for the selected route."""
    if not route.get("found"):
        return ""
    segments = route.get("segments", [])
    if not segments:
        name = html.escape(route["stations"][0])
        return f'<div class="timeline-wrap"><span class="hub-pill hub-start">📍 {name}</span></div>'

    parts = [f'<span class="hub-pill hub-start">🟢 {html.escape(segments[0]["from"])}</span>']
    for idx, seg in enumerate(segments):
        is_last = idx == len(segments) - 1
        css_cls, icon, _ = _mode_style(seg["mode"], seg["line"])
        label = f"{seg['mode']} {seg['line']}" if seg["mode"] == "Metro" else seg["mode"]
        if seg.get("is_transfer"):
            parts.append(f'<span class="transfer-chip">🔄 +{seg["transfer_min"]:.0f}m</span>')
        parts.append(
            f'<span class="leg-chip {css_cls}" title="{seg["distance_km"]} km • ₹{seg["fare_inr"]}">'
            f'{icon} {html.escape(label)} • {seg["adjusted_time_min"]}m • ₹{seg["fare_inr"]}'
            f'</span>'
        )
        end_cls = "hub-pill hub-end" if is_last else "hub-pill"
        prefix = "🔴 " if is_last else ""
        parts.append(f'<span class="{end_cls}">{prefix}{html.escape(seg["to"])}</span>')

    return f'<div class="timeline-wrap">{"".join(parts)}</div>'


def render_interactive_svg_map(kb_data: dict, route: dict, src: str, dst: str) -> str:
    """
    Build a 100% offline interactive SVG Hyderabad Transit Network Map.
    Plots all 14 hubs by real lat/lon, draws all Metro/Bus/Auto connections,
    highlights the active route with animated glowing dashes, and supports hover tooltips.
    """
    width, height, pad = 920, 440, 56
    lats = [s["lat"] for s in kb_data["stations"].values()]
    lons = [s["lon"] for s in kb_data["stations"].values()]
    min_lat, max_lat = min(lats), max(lats)
    min_lon, max_lon = min(lons), max(lons)

    def proj(lat: float, lon: float) -> tuple[float, float]:
        x = pad + (lon - min_lon) / max(1e-6, (max_lon - min_lon)) * (width - 2 * pad)
        y = height - pad - (lat - min_lat) / max(1e-6, (max_lat - min_lat)) * (height - 2 * pad)
        return round(x, 1), round(y, 1)

    active_edges = set()
    active_stations = set(route.get("stations", [])) if route.get("found") else set()
    for seg in route.get("segments", []):
        pair = tuple(sorted([seg["from"], seg["to"]]))
        active_edges.add((pair[0], pair[1], seg["mode"]))

    pair_counts: dict[tuple[str, str], int] = {}
    base_lines = []
    glow_lines = []

    for conn in kb_data["connections"]:
        u, v, mode, line = conn["from"], conn["to"], conn["mode"], conn["line"]
        pair = tuple(sorted([u, v]))
        idx = pair_counts.get(pair, 0)
        pair_counts[pair] = idx + 1

        x1, y1 = proj(kb_data["stations"][u]["lat"], kb_data["stations"][u]["lon"])
        x2, y2 = proj(kb_data["stations"][v]["lat"], kb_data["stations"][v]["lon"])

        dx, dy = x2 - x1, y2 - y1
        length = max(1.0, (dx * dx + dy * dy) ** 0.5)
        offset = (idx - 0.5) * 7 if idx > 0 else 0
        ox, oy = -dy / length * offset, dx / length * offset
        ax1, ay1, ax2, ay2 = x1 + ox, y1 + oy, x2 + ox, y2 + oy

        _, _, color = _mode_style(mode, line)
        dash = ""
        if mode == "Bus":
            dash = 'stroke-dasharray="7,5"'
        elif mode == "Auto":
            dash = 'stroke-dasharray="3,4"'

        is_active = (pair[0], pair[1], mode) in active_edges
        tip = (
            f"{u} ↔ {v} | {mode} ({line}) | {conn['distance_km']} km | "
            f"{conn['time_min']} min base | ₹{conn['fare_inr']}"
        )
        opacity = "0.95" if is_active else "0.28"
        sw = "5.5" if is_active else ("3" if mode == "Metro" else "1.8")

        base_lines.append(
            f'<line x1="{ax1:.1f}" y1="{ay1:.1f}" x2="{ax2:.1f}" y2="{ay2:.1f}" '
            f'stroke="{color}" stroke-width="{sw}" stroke-opacity="{opacity}" '
            f'stroke-linecap="round" {dash}>'
            f'<title>{html.escape(tip)}</title></line>'
        )
        if is_active:
            glow_lines.append(
                f'<line class="route-pulse" x1="{ax1:.1f}" y1="{ay1:.1f}" x2="{ax2:.1f}" y2="{ay2:.1f}" '
                f'stroke="#facc15" stroke-width="2.5" stroke-dasharray="10,10" stroke-linecap="round">'
                f'<title>{html.escape(tip)}</title></line>'
            )

    label_offsets = {
        "Nagole": (12, 16),
        "Uppal": (12, -10),
        "Secunderabad": (0, -14),
        "Begumpet": (0, -14),
        "Ameerpet": (-14, 22),
        "Hitech City": (0, -14),
        "Raidurg": (0, 22),
        "Miyapur": (12, 4),
        "Kukatpally": (12, 4),
        "MGBS": (12, 4),
        "Dilsukhnagar": (12, 4),
        "LB Nagar": (-10, 20),
        "Mehdipatnam": (-14, 20),
        "Charminar": (-10, 20),
    }

    node_elems = []
    for name, info in kb_data["stations"].items():
        x, y = proj(info["lat"], info["lon"])
        is_src = name == src
        is_dst = name == dst
        on_route = name in active_stations

        if is_src:
            fill, stroke, r = "#22c55e", "#dcfce7", 10
        elif is_dst:
            fill, stroke, r = "#ef4444", "#fee2e2", 10
        elif on_route:
            fill, stroke, r = "#facc15", "#0f172a", 8.5
        elif info["is_interchange"]:
            fill, stroke, r = "#f8fafc", "#38bdf8", 7.5
        elif info["is_metro"]:
            fill, stroke, r = "#e2e8f0", "#475569", 6
        else:
            fill, stroke, r = "#cbd5e1", "#d97706", 6

        lines_