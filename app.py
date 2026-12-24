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

    # Active edges lookup (unordered pair + mode)
    active_edges = set()
    active_stations = set(route.get("stations", [])) if route.get("found") else set()
    for seg in route.get("segments", []):
        pair = tuple(sorted([seg["from"], seg["to"]]))
        active_edges.add((pair[0], pair[1], seg["mode"]))

    # Draw parallel Bus/Auto lines with slight perpendicular offset so they don't overlap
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

    # Smart label offsets to avoid overlapping nearby stations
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

        lines_str = ", ".join(info["lines"]) if info["lines"] else "Last-Mile Only"
        tip = (
            f"{name} ({info['zone']} Zone)\n"
            f"Lines: {lines_str}\n"
            f"Accessibility: {info['accessibility_score']}/5 | Last-Mile Risk: {info['last_mile_risk']}\n"
            f"Landmark: {info['landmark']}"
        )
        lx, ly = label_offsets.get(name, (10, -8))
        anchor = "middle" if lx == 0 else ("end" if lx < 0 else "start")
        label_fill = "#fef08a" if (on_route or is_src or is_dst) else "#cbd5e1"
        font_w = "700" if (on_route or is_src or is_dst or info["is_interchange"]) else "500"

        pulse_ring = ""
        if is_src or is_dst:
            ring_col = "#22c55e" if is_src else "#ef4444"
            pulse_ring = (
                f'<circle class="pin-ring" cx="{x}" cy="{y}" r="{r}" fill="none" '
                f'stroke="{ring_col}" stroke-width="2.5"></circle>'
            )

        node_elems.append(
            f'<g class="node-g">'
            f'{pulse_ring}'
            f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="2.5">'
            f'<title>{html.escape(tip)}</title></circle>'
            f'<text x="{x + lx}" y="{y + ly}" fill="{label_fill}" font-size="11.5" '
            f'font-weight="{font_w}" text-anchor="{anchor}">{html.escape(name)}</text>'
            f'</g>'
        )

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        body {{ margin: 0; padding: 0; background: transparent; font-family: system-ui, -apple-system, sans-serif; }}
        .map-box {{
          background: radial-gradient(circle at 25% 20%, #1e293b 0%, #0b1220 100%);
          border: 1px solid rgba(148,163,184,0.25);
          border-radius: 16px;
          padding: 10px 14px 12px 14px;
          color: #e2e8f0;
        }}
        .map-legend {{
          display: flex; flex-wrap: wrap; gap: 14px; align-items: center;
          font-size: 11.5px; color: #cbd5e1; margin-top: 6px; padding-left: 6px;
        }}
        .dot {{ display: inline-block; width: 14px; height: 4px; border-radius: 3px; vertical-align: middle; margin-right: 4px; }}
        .pin {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; vertical-align: middle; margin-right: 4px; }}
        @keyframes dashMove {{ to {{ stroke-dashoffset: -40; }} }}
        .route-pulse {{ animation: dashMove 1.4s linear infinite; }}
        @keyframes ringPulse {{
          0% {{ r: 9; opacity: 0.9; }}
          100% {{ r: 22; opacity: 0; }}
        }}
        .pin-ring {{ animation: ringPulse 1.8s ease-out infinite; }}
        .node-g {{ cursor: pointer; }}
      </style>
    </head>
    <body>
      <div class="map-box">
        <svg viewBox="0 0 {width} {height}" width="100%" height="365">
          {"".join(base_lines)}
          {"".join(glow_lines)}
          {"".join(node_elems)}
        </svg>
        <div class="map-legend">
          <span><span class="dot" style="background:#3b82f6"></span>Blue Line</span>
          <span><span class="dot" style="background:#ef4444"></span>Red Line</span>
          <span><span class="dot" style="background:#22c55e"></span>Green Line</span>
          <span><span class="dot" style="background:#f59e0b; border-bottom:1px dashed #fff"></span>TSRTC Bus</span>
          <span><span class="dot" style="background:#a855f7"></span>Auto Last-Mile</span>
          <span><span class="pin" style="background:#22c55e"></span>Source</span>
          <span><span class="pin" style="background:#ef4444"></span>Destination</span>
          <span><span class="dot" style="background:#facc15"></span>Active Route</span>
          <span style="margin-left:auto; color:#94a3b8;">💡 Hover any station or line for details</span>
        </div>
      </div>
    </body>
    </html>
    """


# =============================================================================
# HEADER & SIDEBAR CONTROLS
# =============================================================================

st.markdown(
    """
    <div class="hero-banner">
      <div class="hero-title">🚇 Smart Metro &amp; Last-Mile Commute Optimizer</div>
      <div class="hero-sub">
        Hyderabad Multi-Modal Route Planner &nbsp;•&nbsp; Live Weather &amp; Traffic Simulation &nbsp;•&nbsp; 100% Offline Interactive App
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# One-click Demo Presets
st.caption("⚡ **Quick Demo Scenarios** *(one click to test real Hyderabad conditions!)*")
p1, p2, p3, p4 = st.columns(4)
p1.button(
    "☀️ Normal Off-Peak",
    use_container_width=True,
    on_click=apply_preset,
    args=("Uppal", "Charminar", "Clear", False, 80, 2, False),
)
p2.button(
    "🌧️ Heavy Rain Safety",
    use_container_width=True,
    on_click=apply_preset,
    args=("MGBS", "Charminar", "Heavy_Rain", True, 80, 2, False),
)
p3.button(
    "♿ Rain + Economy + Senior",
    use_container_width=True,
    on_click=apply_preset,
    args=("Uppal", "Charminar", "Rain", True, 50, 2, True),
)
p4.button(
    "🚀 Metro vs Bus (Heavy Rain)",
    use_container_width=True,
    on_click=apply_preset,
    args=("Miyapur", "LB Nagar", "Heavy_Rain", True, 200, 4, False),
)

with st.sidebar:
    st.header("🧭 Trip Parameters")
    source = st.selectbox("Source Station / Hub", stations, key="src")
    st.button("⇄ Swap Source & Destination", use_container_width=True, on_click=swap_stations)
    destination = st.selectbox("Destination Station / Hub", stations, key="dst")

    weather = st.selectbox(
        "Weather Condition",
        options=["Clear", "Rain", "Heavy_Rain"],
        key="weather",
        help="Heavy_Rain blocks open Auto last-mile segments for commuter safety.",
    )
    peak_hour = st.toggle("Peak Hour Traffic (8–11 AM / 5–8 PM)", key="peak_hour")

    st.divider()
    st.subheader("Trip Preferences")
    max_budget = st.slider("Max Budget (₹)", min_value=10, max_value=200, step=5, key="max_budget")
    max_transfers = st.slider("Max Transfers", min_value=0, max_value=4, step=1, key="max_transfers")
    accessibility = st.toggle("Accessibility / Senior Mode", key="accessibility")

    st.divider()
    st.caption("Tip: Try **Heavy Rain Safety** preset above to watch open Auto switch automatically to TSRTC Bus!")


# =============================================================================
# RUN CORE PIPELINE
# =============================================================================

inference_result = run_forward_chaining(weather, peak_hour, max_budget, max_transfers, accessibility)
avoid_auto_rule = inference_result["facts"].get("avoid_auto", False)

ucs_route = uniform_cost_search(kb, source, destination, weather=weather, peak_hour=peak_hour)
astar_route = a_star_search(kb, source, destination, weather=weather, peak_hour=peak_hour)
primary_csp = check_csp_constraints(astar_route, max_budget, max_transfers, weather, accessibility, avoid_auto_rule)

used_fallback = False
recommended_route = astar_route
final_csp = primary_csp

if not primary_csp["passed"] and source != destination:
    fallback_route = solve_csp_fallback(
        kb, source, destination, weather, peak_hour, max_budget, max_transfers, accessibility, avoid_auto_rule
    )
    if fallback_route["found"]:
        used_fallback = True
        recommended_route = fallback_route
        final_csp = check_csp_constraints(fallback_route, max_budget, max_transfers, weather, accessibility, avoid_auto_rule)

bayesian_out = compute_bayesian_delay_risk(
    weather=weather,
    peak_hour=peak_hour,
    mode=recommended_route["primary_mode"] if recommended_route["found"] else "Metro",
    transfers=recommended_route["transfers"] if recommended_route["found"] else 0,
)
ml_pred = predict_delay_category(
    model_bundle=ml_bundle,
    weather=weather,
    peak_hour=peak_hour,
    transfers=recommended_route["transfers"] if recommended_route["found"] else 0,
    fare_inr=recommended_route["total_fare_inr"] if recommended_route["found"] else 0,
)
state_plan = build_state_space_plan(
    source, destination, weather, peak_hour, recommended_route, inference_result, final_csp, bayesian_out["delay_risk_pct"]
)


# =============================================================================
# TABS
# =============================================================================

tab_dashboard, tab_whatif, tab_planner, tab_kb, tab_about = st.tabs([
    "🗺️ Route Optimizer",
    "🌦️ Weather Simulator",
    "📋 Step-by-Step Plan",
    "🔍 Stations & Insights",
    "ℹ️ About & Ethics",
])

# -----------------------------------------------------------------------------
# TAB 1: INTERACTIVE DASHBOARD + LIVE SVG MAP
# -----------------------------------------------------------------------------
with tab_dashboard:
    if source == destination:
        st.info(f"Source and destination are both **{source}**. Distance = 0 km, Fare = ₹0, Time = 0 min.")

    if not recommended_route["found"]:
        st.error("❌ **No valid route satisfies your current preferences.** " + " | ".join(primary_csp.get("violations", [])))
    elif used_fallback:
        st.warning(
            "⚠️ **Fastest route broke your limits** — automatically switched to the best safe & valid alternative! "
            f"*(Issues fixed: {'; '.join(primary_csp['violations'])})*"
        )
    else:
        st.success(
            f"✅ **Best route found & all checks passed!**  "
            f"Weather: `{weather}`  •  Peak Hour: `{'Yes' if peak_hour else 'No'}`  •  Budget ≤ ₹{max_budget}  •  Transfers ≤ {max_transfers}"
        )

    # Styled KPI Cards
    risk_pct = bayesian_out["delay_risk_pct"]
    risk_color = "#22c55e" if risk_pct < 30 else ("#f59e0b" if risk_pct <= 60 else "#ef4444")
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f'<div class="kpi-card"><div class="kpi-label">⏱️ Total Time</div>'
        f'<div class="kpi-value">{recommended_route["total_time_min"]} min</div>'
        f'<div class="kpi-sub" style="color:#94a3b8;">{recommended_route["transfers"]} transfer(s)</div></div>',
        unsafe_allow_html=True,
    )
    k2.markdown(
        f'<div class="kpi-card"><div class="kpi-label">📏 Distance</div>'
        f'<div class="kpi-value">{recommended_route["total_distance_km"]} km</div>'
        f'<div class="kpi-sub" style="color:#94a3b8;">{recommended_route["stops"]} segment(s)</div></div>',
        unsafe_allow_html=True,
    )
    k3.markdown(
        f'<div class="kpi-card"><div class="kpi-label">💰 Total Fare</div>'
        f'<div class="kpi-value">₹{recommended_route["total_fare_inr"]:.0f}</div>'
        f'<div class="kpi-sub" style="color:#94a3b8;">Limit: ₹{max_budget}</div></div>',
        unsafe_allow_html=True,
    )
    k4.markdown(
        f'<div class="kpi-card"><div class="kpi-label">⚠️ Delay Risk</div>'
        f'<div class="kpi-value" style="color:{risk_color};">{risk_pct}%</div>'
        f'<div class="kpi-sub" style="color:{risk_color}; font-weight:600;">{bayesian_out["risk_level"]} Risk • Pred: {ml_pred["predicted_category"]}</div></div>',
        unsafe_allow_html=True,
    )

    st.write("")
    # Interactive Hyderabad SVG Network Map
    st.subheader("Interactive Hyderabad Transit Map")
    components.html(
        render_interactive_svg_map(kb, recommended_route, source, destination),
        height=435,
    )

    # Visual Route Timeline Pills + Leg Breakdown
    st.subheader("Recommended Route Timeline")
    if recommended_route["found"]:
        st.markdown(render_route_timeline(recommended_route), unsafe_allow_html=True)
        with st.expander("📄 View Detailed Leg-by-Leg Fare & Time Breakdown", expanded=False):
            if recommended_route["segments"]:
                seg_rows = [
                    {
                        "Leg": idx,
                        "From": seg["from"],
                        "To": seg["to"],
                        "Mode": seg["mode"],
                        "Line / Service": seg["line"],
                        "Distance (km)": seg["distance_km"],
                        "Base Time (min)": seg["base_time_min"],
                        "Adjusted Time (min)": seg["adjusted_time_min"],
                        "Transfer Wait (min)": seg["transfer_min"],
                        "Fare (₹)": seg["fare_inr"],
                        "Last-Mile Risk": seg["last_mile_risk"],
                    }
                    for idx, seg in enumerate(recommended_route["segments"], start=1)
                ]
                st.dataframe(pd.DataFrame(seg_rows), use_container_width=True, hide_index=True)

    st.divider()

    # Side-by-Side Comparison: Table + Interactive Bar Chart
    st.subheader("Route Comparison (Shortest Distance vs Fastest Time)")
    comp_routes = [ucs_route, astar_route] + ([recommended_route] if used_fallback else [])
    comp_rows = [
        {
            "Method": r["algorithm"],
            "Path": " → ".join(r["stations"]) if r["found"] else "Not Found",
            "Distance (km)": r["total_distance_km"],
            "Time (min)": r["total_time_min"],
            "Fare (₹)": int(r["total_fare_inr"]),
            "Transfers": r["transfers"],
            "Auto?": "Yes" if r["uses_auto"] else "No",
            "Nodes Checked": r["nodes_expanded"],
        }
        for r in comp_routes
    ]
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    ch1, ch2 = st.columns(2)
    with ch1:
        st.caption("⏱️ **Travel Time Comparison (min)**")
        time_df = pd.DataFrame({
            "Method": [r["algorithm"].split("(")[0].strip() for r in comp_routes],
            "Time (min)": [r["total_time_min"] for r in comp_routes],
        }).set_index("Method")
        st.bar_chart(time_df, height=200)
    with ch2:
        st.caption("💰 **Fare Comparison (₹)**")
        fare_df = pd.DataFrame({
            "Method": [r["algorithm"].split("(")[0].strip() for r in comp_routes],
            "Fare (₹)": [r["total_fare_inr"] for r in comp_routes],
        }).set_index("Method")
        st.bar_chart(fare_df, height=200)

    st.divider()

    # Advisories & Checks | Risk Gauge & ML Prediction
    left_col, right_col = st.columns(2)
    with left_col:
        st.subheader("Travel Advisories")
        fired = inference_result["fired_rules"]
        if fired:
            for rule in fired:
                with st.container(border=True):
                    st.markdown(f"**{rule['rule_id']} — {rule['name']}**")
                    st.caption(f"{rule['condition']}  \n{rule['action']}")
                    if rule["advisory"]:
                        st.write(f"💡 {rule['advisory']}")
        else:
            st.info("No special travel advisories for the selected conditions.")

        st.subheader("Trip Constraint Check")
        with st.container(border=True):
            st.markdown("**Primary Route:**")
            for check in primary_csp["constraints"]:
                pill = '<span class="badge-pass">PASS</span>' if check["passed"] else '<span class="badge-fail">FAIL</span>'
                st.markdown(f"{pill} &nbsp; **{check['id']} — {check['name']}**: *{check['detail']}*", unsafe_allow_html=True)
            if used_fallback:
                st.divider()
                st.markdown("**Alternative Route (After Fallback):**")
                for check in final_csp["constraints"]:
                    pill = '<span class="badge-pass">PASS</span>' if check["passed"] else '<span class="badge-fail">FAIL</span>'
                    st.markdown(f"{pill} &nbsp; **{check['id']} — {check['name']}**: *{check['detail']}*", unsafe_allow_html=True)

    with right_col:
        st.subheader("Delay Risk Estimate")
        with st.container(border=True):
            b1, b2 = st.columns(2)
            b1.metric("Base Delay Probability", f"{bayesian_out['base_risk_pct']}%")
            b2.metric("Final Delay Risk", f"{bayesian_out['delay_risk_pct']}%")
            st.markdown(
                f'<div class="risk-track"><div class="risk-fill" '
                f'style="width:{risk_pct}%; background:{risk_color};"></div></div>',
                unsafe_allow_html=True,
            )
            st.write(
                f"- **Factors:** Weather `{bayesian_out['weather']}` • Peak `{bayesian_out['peak_hour']}` • Mode `{bayesian_out['mode']}`"
            )
            st.write(
                f"- **Transfer Add-on:** +{bayesian_out['transfer_penalty_pct']}% &nbsp;|&nbsp; **Risk Level:** **{bayesian_out['risk_level']}**"
            )

        st.subheader("Predicted Delay Category")
        with st.container(border=True):
            m1, m2 = st.columns(2)
            m1.metric("Predicted Category", ml_pred["predicted_category"])
            m2.metric("Model Accuracy", f"{ml_bundle['accuracy_pct']}%")
            prob_df = pd.DataFrame({
                "Category": list(ml_pred["class_probabilities_pct"].keys()),
                "Probability (%)": list(ml_pred["class_probabilities_pct"].values()),
            }).set_index("Category")
            st.bar_chart(prob_df, height=185)


# -----------------------------------------------------------------------------
# TAB 2: LIVE WEATHER WHAT-IF SIMULATOR
# -----------------------------------------------------------------------------
with tab_whatif:
    st.subheader(f"Live Weather Impact Simulator: {source} → {destination}")
    st.write(
        "Compare how **travel time, fare, route choice, and delay risk** change across "
        "`Clear`, `Rain`, and `Heavy_Rain` for your exact trip settings."
    )
    sim_rows = []
    for w_cond in ["Clear", "Rain", "Heavy_Rain"]:
        sim_inf = run_forward_chaining(w_cond, peak_hour, max_budget, max_transfers, accessibility)
        sim_ast = a_star_search(kb, source, destination, weather=w_cond, peak_hour=peak_hour)
        sim_csp = check_csp_constraints(sim_ast, max_budget, max_transfers, w_cond, accessibility, sim_inf["facts"].get("avoid_auto", False))
        sim_route = sim_ast
        status = "Direct A*"
        if not sim_csp["passed"] and source != destination:
            fb = solve_csp_fallback(kb, source, destination, w_cond, peak_hour, max_budget, max_transfers, accessibility, sim_inf["facts"].get("avoid_auto", False))
            if fb["found"]:
                sim_route = fb
                status = "Safe Fallback"
            else:
                status = "No Valid Route"
        sim_risk = compute_bayesian_delay_risk(
            w_cond, peak_hour, sim_route["primary_mode"] if sim_route["found"] else "Metro", sim_route["transfers"]
        )
        sim_rows.append({
            "Weather": w_cond,
            "Status": status,
            "Route": " → ".join(sim_route["stations"]) if sim_route["found"] else "—",
            "Time (min)": sim_route["total_time_min"],
            "Fare (₹)": int(sim_route["total_fare_inr"]),
            "Primary Mode": sim_route["primary_mode"],
            "Delay Risk (%)": sim_risk["delay_risk_pct"],
            "Auto Used?": "Yes" if sim_route["uses_auto"] else "No",
        })

    sim_df = pd.DataFrame(sim_rows)
    st.dataframe(sim_df, use_container_width=True, hide_index=True)

    sc1, sc2 = st.columns(2)
    with sc1:
        st.caption("⏱️ **Travel Time by Weather (min)**")
        st.bar_chart(sim_df.set_index("Weather")[["Time (min)"]], height=240)
    with sc2:
        st.caption("⚠️ **Delay Risk by Weather (%)**")
        st.bar_chart(sim_df.set_index("Weather")[["Delay Risk (%)"]], height=240)


# -----------------------------------------------------------------------------
# TAB 3: STEP-BY-STEP PLAN
# -----------------------------------------------------------------------------
with tab_planner:
    st.subheader("Step-by-Step Trip Plan")
    st.write("Follow every transition from trip start to arrival with its requirements and outcomes.")
    for step in state_plan:
        with st.container(border=True):
            st.markdown(f"**Step {step['step_no']} — `{step['phase']}`:** {step['action']}")
            p_col, e_col = st.columns(2)
            p_col.caption("**Preconditions:** " + ", ".join(f"`{p}`" for p in step["preconditions"]))
            e_col.caption("**Effects:** " + ", ".join(f"`{e}`" for e in step["effects"]))


# -----------------------------------------------------------------------------
# TAB 4: INTERACTIVE STATION INSPECTOR + DATA & INSIGHTS
# -----------------------------------------------------------------------------
with tab_kb:
    st.subheader("Interactive Station Inspector")
    picked = st.selectbox("Select any Hyderabad hub to inspect details & direct connections", stations)
    info = kb["stations"][picked]
    stars = "⭐" * info["accessibility_score"] + "☆" * (5 - info["accessibility_score"])
    risk_badge = {"Low": "🟢 Low", "Medium": "🟡 Medium", "High": "🔴 High"}.get(info["last_mile_risk"], info["last_mile_risk"])

    i1, i2, i3, i4 = st.columns(4)
    i1.metric("Zone", info["zone"])
    i2.metric("Metro Lines", ", ".join(info["lines"]) if info["lines"] else "Last-Mile Only")
    i3.metric("Accessibility", stars)
    i4.metric("Last-Mile Risk", risk_badge)
    st.caption(f"📍 **Landmark:** {info['landmark']}  •  **Coordinates:** `{info['lat']}, {info['lon']}`")

    direct_edges = []
    for conn in kb["connections"]:
        if conn["from"] == picked or conn["to"] == picked:
            other = conn["to"] if conn["from"] == picked else conn["from"]
            direct_edges.append({
                "Connected Hub": other,
                "Mode": conn["mode"],
                "Line / Service": conn["line"],
                "Distance (km)": conn["distance_km"],
                "Base Time (min)": conn["time_min"],
                "Fare (₹)": conn["fare_inr"],
                "Risk": conn["last_mile_risk"],
            })
    st.dataframe(pd.DataFrame(direct_edges), use_container_width=True, hide_index=True)

    st.divider()
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Delay Probability Lookup Table")
        st.dataframe(get_cpt_dataframe(), use_container_width=True, hide_index=True)
    with c_right:
        st.subheader("Model Feature Importances")
        imp_df = pd.DataFrame({
            "Feature": list(ml_bundle["feature_importances"].keys()),
            "Importance": list(ml_bundle["feature_importances"].values()),
        }).set_index("Feature")
        st.bar_chart(imp_df, height=260)

    with st.expander("📄 View Full Historical Commute Dataset (50 rows)", expanded=False):
        st.dataframe(
            ml_bundle["dataset"].drop(columns=["weather_code"], errors="ignore"),
            use_container_width=True,
            hide_index=True,
        )


# -----------------------------------------------------------------------------
# TAB 5: ABOUT & ETHICS
# -----------------------------------------------------------------------------
with tab_about:
    st.subheader("About This Optimizer")
    st.write(
        "An offline, interactive multi-modal route planner for Hyderabad combining Metro "
        "(Blue, Red, and Green lines) with TSRTC Bus and Auto last-mile links. It balances "
        "travel time, fare budget, transfers, weather safety, and accessibility."
    )
    st.subheader("Ethics & Commuter Safety")
    eth1, eth2, eth3 = st.columns(3)
    with eth1:
        with st.container(border=True):
            st.markdown("**💰 Fare Fairness**")
            st.write("Enables Economy Mode when budget is under ₹60 so affordable Metro/Bus options are prioritized.")
    with eth2:
        with st.container(border=True):
            st.markdown("**♿ Accessibility & Inclusion**")
            st.write("Minimizes transfers and avoids open autos when Senior/Accessibility mode is enabled.")
    with eth3:
        with st.container(border=True):
            st.markdown("**🌧️ Rain & Commuter Safety**")
            st.write("Blocks open Auto last-mile segments during Heavy Rain to keep commuters safe.")
    st.subheader("LG-05 Project Team")
    team_df = pd.DataFrame([
        ["Member 1", "Documentation & Project Setup"],
        ["Member 2", "Route Search & Constraint Solver"],
        ["Member 3", "Station Knowledge Base, Rules & Trip Planner"],
        ["Member 4", "Delay Risk Models & Streamlit UI"],
        ["Member 5", "Testing, Validation & Ethics Review"],
    ], columns=["Member", "Contribution"])
    st.table(team_df)
