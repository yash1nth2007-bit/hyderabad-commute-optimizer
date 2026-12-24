"""
app.py  (Owned by Member 4)
---------------------------
Interactive Streamlit Live Demo UI for:
"Smart Metro & Last-Mile Commute Optimizer (Hyderabad Context)"

Run locally with:
    pip install -r requirements.txt
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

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

st.set_page_config(
    page_title="Hyderabad Commute Optimizer",
    page_icon="🚇",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def get_kb():
    return load_knowledge_base()


@st.cache_resource
def get_ml_bundle():
    return train_delay_classifier()


def format_route_path(route: dict) -> str:
    if not route.get("found"):
        return "No route found"
    segments = route.get("segments", [])
    if not segments:
        return route["stations"][0]
    parts = [segments[0]["from"]]
    for seg in segments:
        label = f"{seg['mode']} {seg['line']}" if seg["mode"] == "Metro" else seg["mode"]
        parts.append(f"--[{label}]--> {seg['to']}")
    return " ".join(parts)


kb = get_kb()
ml_bundle = get_ml_bundle()
stations = get_station_names(kb)

st.title("🚇 Smart Metro & Last-Mile Commute Optimizer")
st.caption(
    "Hyderabad Context  •  Multi-Modal Route Planner  •  Offline Interactive App"
)

with st.sidebar:
    st.header("🧭 Trip Parameters")
    default_src_idx = stations.index("Uppal") if "Uppal" in stations else 0
    default_dst_idx = stations.index("Charminar") if "Charminar" in stations else 1
    source = st.selectbox("Source Station / Hub", stations, index=default_src_idx)
    destination = st.selectbox("Destination Station / Hub", stations, index=default_dst_idx)
    weather = st.selectbox(
        "Weather Condition",
        options=["Clear", "Rain", "Heavy_Rain"],
        index=0,
        help="Heavy_Rain blocks open Auto last-mile segments for commuter safety.",
    )
    peak_hour = st.toggle("Peak Hour Traffic (8–11 AM / 5–8 PM)", value=False)
    st.divider()
    st.subheader("Trip Preferences")
    max_budget = st.slider("Max Budget (₹)", min_value=10, max_value=200, value=80, step=5)
    max_transfers = st.slider("Max Transfers", min_value=0, max_value=4, value=2, step=1)
    accessibility = st.toggle("Accessibility / Senior Mode", value=False)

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

tab_dashboard, tab_planner, tab_kb, tab_about = st.tabs([
    "🚦 Route Optimizer",
    "🗺️ Step-by-Step Plan",
    "📚 Network Data & Insights",
    "ℹ️ About & Ethics",
])

with tab_dashboard:
    if source == destination:
        st.info(f"Source and destination are both **{source}**. Distance = 0 km, Fare = ₹0, Time = 0 min.")

    if not recommended_route["found"]:
        st.error("❌ **No valid route satisfies your current preferences.** " + " | ".join(primary_csp.get("violations", [])))
    elif used_fallback:
        st.warning(
            "⚠️ **Fastest route exceeded your limits**, so we found the best valid alternative! "
            f"(Issues: {'; '.join(primary_csp['violations'])})"
        )
    else:
        st.success(f"✅ **Recommended route meets all your preferences** (Weather: `{weather}`, Budget ≤ ₹{max_budget}, Transfers ≤ {max_transfers}).")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("⏱️ Total Time", f"{recommended_route['total_time_min']} min")
    c2.metric("📏 Total Distance", f"{recommended_route['total_distance_km']} km")
    c3.metric("💰 Total Fare", f"₹{recommended_route['total_fare_inr']:.0f}")
    c4.metric(
        "⚠️ Delay Risk",
        f"{bayesian_out['delay_risk_pct']}%",
        delta=f"{bayesian_out['risk_level']} Risk",
        delta_color="inverse" if bayesian_out["risk_level"] == "High" else "off",
    )

    st.subheader("1. Recommended Route")
    if recommended_route["found"]:
        st.markdown(f"**Selection Method:** `{recommended_route['algorithm']}`")
        st.code(format_route_path(recommended_route), language=None)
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
                    "Weather/Peak Time (min)": seg["adjusted_time_min"],
                    "Transfer Wait (min)": seg["transfer_min"],
                    "Fare (₹)": seg["fare_inr"],
                    "Last-Mile Risk": seg["last_mile_risk"],
                }
                for idx, seg in enumerate(recommended_route["segments"], start=1)
            ]
            st.dataframe(pd.DataFrame(seg_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("2. Route Comparison (Shortest Distance vs Fastest Time)")
    comp_routes = [ucs_route, astar_route] + ([recommended_route] if used_fallback else [])
    comp_rows = [
        {
            "Algorithm": r["algorithm"],
            "Route Path": " → ".join(r["stations"]) if r["found"] else "Not Found",
            "Distance (km)": r["total_distance_km"],
            "Time w/ Weather & Peak (min)": r["total_time_min"],
            "Fare (₹)": int(r["total_fare_inr"]),
            "Transfers": r["transfers"],
            "Uses Auto?": "Yes" if r["uses_auto"] else "No",
            "Nodes Expanded": r["nodes_expanded"],
        }
        for r in comp_routes
    ]
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    st.divider()
    left_col, right_col = st.columns(2)
    with left_col:
        st.subheader("3. Travel Advisories")
        fired = inference_result["fired_rules"]
        if fired:
            st.write(f"**{len(fired)} active advisory(s):**")
            for rule in fired:
                with st.container(border=True):
                    st.markdown(f"**{rule['rule_id']} — {rule['name']}**")
                    st.caption(f"{rule['condition']}  \n{rule['action']}")
                    if rule["advisory"]:
                        st.write(f"💡 {rule['advisory']}")
        else:
            st.info("No special travel advisories for the selected conditions.")

        st.subheader("4. Trip Constraint Check")
        st.markdown("**Primary Route Check:**")
        for check in primary_csp["constraints"]:
            st.write(f"- **{check['id']} ({check['name']}):** {'✅ PASS' if check['passed'] else '❌ FAIL'} — *{check['detail']}*")
        if used_fallback:
            st.markdown("**Alternative Route Check:**")
            for check in final_csp["constraints"]:
                st.write(f"- **{check['id']} ({check['name']}):** {'✅ PASS' if check['passed'] else '❌ FAIL'} — *{check['detail']}*")

    with right_col:
        st.subheader("5. Delay Risk Estimate")
        with st.container(border=True):
            b1, b2 = st.columns(2)
            b1.metric("Base Delay Probability", f"{bayesian_out['base_risk_pct']}%")
            b2.metric("Final Delay Risk", f"{bayesian_out['delay_risk_pct']}%")
            st.write(f"- **Factors:** Weather=`{bayesian_out['weather']}`, Peak=`{bayesian_out['peak_hour']}`, Mode=`{bayesian_out['mode']}`")
            st.write(f"- **Transfer Add-on:** +{bayesian_out['transfer_penalty_pct']}% | **Risk:** **{bayesian_out['risk_level']}**")

        st.subheader("6. Predicted Delay Category")
        with st.container(border=True):
            m1, m2 = st.columns(2)
            m1.metric("Predicted Category", ml_pred["predicted_category"])
            m2.metric("Model Accuracy", f"{ml_bundle['accuracy_pct']}%")
            prob_df = pd.DataFrame({
                "Category": list(ml_pred["class_probabilities_pct"].keys()),
                "Probability (%)": list(ml_pred["class_probabilities_pct"].values()),
            }).set_index("Category")
            st.bar_chart(prob_df, height=180)

with tab_planner:
    st.subheader("Step-by-Step Trip Plan")
    for step in state_plan:
        with st.container(border=True):
            st.markdown(f"**Step {step['step_no']} — `{step['phase']}`:** {step['action']}")
            p_col, e_col = st.columns(2)
            p_col.caption("**Preconditions:** " + ", ".join(f"`{p}`" for p in step["preconditions"]))
            e_col.caption("**Effects:** " + ", ".join(f"`{e}`" for e in step["effects"]))

with tab_kb:
    st.subheader("Hyderabad Stations & Hubs")
    station_rows = [
        {
            "Station / Hub": name,
            "Zone": frame["zone"],
            "Metro Lines": ", ".join(frame["lines"]) if frame["lines"] else "None (Last-Mile Only)",
            "Interchange?": "Yes" if frame["is_interchange"] else "No",
            "Accessibility (1-5)": frame["accessibility_score"],
            "Last-Mile Risk": frame["last_mile_risk"],
            "Landmark": frame["landmark"],
        }
        for name, frame in sorted(kb["stations"].items())
    ]
    st.dataframe(pd.DataFrame(station_rows), use_container_width=True, hide_index=True)
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Delay Probability Table")
        st.dataframe(get_cpt_dataframe(), use_container_width=True, hide_index=True)
    with c_right:
        st.subheader("Feature Importances")
        imp_df = pd.DataFrame({
            "Feature": list(ml_bundle["feature_importances"].keys()),
            "Importance": list(ml_bundle["feature_importances"].values()),
        }).set_index("Feature")
        st.bar_chart(imp_df, height=260)
    st.subheader("Historical Commute Dataset (`data/commute_history.csv`)")
    st.dataframe(ml_bundle["dataset"].drop(columns=["weather_code"], errors="ignore"), use_container_width=True, hide_index=True)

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