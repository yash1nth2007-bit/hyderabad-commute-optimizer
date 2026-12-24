"""
rules_and_planner.py  ( Member 3)
-----------------------------------------
- Module VI  : Knowledge Representation & Reasoning (JSON frames & slots)
- Module V   : Inferences (Forward Chaining Rule Engine)
- Module VII : State Space Planning (preconditions & effects)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_KB_PATH = Path(__file__).resolve().parent.parent / "data" / "stations_kb.json"




def load_knowledge_base(kb_path: Optional[Path | str] = None) -> Dict[str, Any]:
    path = Path(kb_path) if kb_path else DEFAULT_KB_PATH
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_station_names(kb: Dict[str, Any]) -> List[str]:
    return sorted(kb["stations"].keys())


def get_station_frame(kb: Dict[str, Any], station_name: str) -> Dict[str, Any]:
    if station_name not in kb["stations"]:
        raise ValueError(f"Station '{station_name}' not found in knowledge base.")
    return kb["stations"][station_name]


def build_graph(kb: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    graph: Dict[str, List[Dict[str, Any]]] = {name: [] for name in kb["stations"]}
    for conn in kb["connections"]:
        graph[conn["from"]].append(dict(conn))
        reverse_edge = dict(conn)
        reverse_edge["from"] = conn["to"]
        reverse_edge["to"] = conn["from"]
        graph[conn["to"]].append(reverse_edge)
    return graph




def _build_rules() -> List[Dict[str, Any]]:
    return [
        {
            "id": "R1",
            "name": "Monsoon Peak-Hour Safety",
            "cond_text": "IF Weather is Rain AND Peak Hour is ON",
            "act_text": "THEN Prefer Metro AND Avoid open Auto",
            "condition": lambda f: f["weather"] == "Rain" and f["peak_hour"],
            "action": lambda f: {
                "prefer_metro": True,
                "avoid_auto": True,
                "advisory": "Rain + Peak Hour detected: prefer covered Metro and avoid open Auto.",
            },
        },
        {
            "id": "R2",
            "name": "Heavy Rain Safety Rule",
            "cond_text": "IF Weather is Heavy_Rain",
            "act_text": "THEN Strictly Avoid open Auto AND Enable Rain Safety Alert",
            "condition": lambda f: f["weather"] == "Heavy_Rain",
            "action": lambda f: {
                "avoid_auto": True,
                "prefer_metro": True,
                "rain_safety_alert": True,
                "advisory": "Heavy Rain warning: open Auto last-mile is blocked for commuter safety.",
            },
        },
        {
            "id": "R3",
            "name": "Economy Mode Rule",
            "cond_text": "IF Max Budget < ₹60",
            "act_text": "THEN Enable Economy Mode (favor Metro/Bus fares)",
            "condition": lambda f: f["max_budget"] < 60,
            "action": lambda f: {
                "economy_mode": True,
                "advisory": "Budget under ₹60: Economy Mode enabled (prioritizing affordable Metro/Bus).",
            },
        },
        {
            "id": "R4",
            "name": "Senior & Accessibility Mode",
            "cond_text": "IF Accessibility / Senior toggle is ON",
            "act_text": "THEN Minimize transfers, Prefer Metro AND Avoid open Auto",
            "condition": lambda f: f["accessibility"],
            "action": lambda f: {
                "minimize_transfers": True,
                "prefer_metro": True,
                "avoid_auto": True,
                "advisory": "Accessibility mode ON: minimizing transfers and favoring lift-equipped Metro hubs.",
            },
        },
        {
            "id": "R5",
            "name": "Peak Hour Traffic Avoidance",
            "cond_text": "IF Peak Hour is ON AND Weather is Clear",
            "act_text": "THEN Prefer Metro to bypass road traffic",
            "condition": lambda f: f["peak_hour"] and f["weather"] == "Clear",
            "action": lambda f: {
                "prefer_metro": True,
                "advisory": "Clear Peak Hour: Metro bypasses Hyderabad junction traffic jams.",
            },
        },
        {
            "id": "R6",
            "name": "Chained Budget + Safety Policy",
            "cond_text": "IF Economy Mode is TRUE AND Avoid Auto is TRUE (derived facts)",
            "act_text": "THEN Recommend Metro + TSRTC Bus combination",
            "condition": lambda f: f.get("economy_mode", False) and f.get("avoid_auto", False),
            "action": lambda f: {
                "recommended_combo": "Metro + TSRTC Bus",
                "advisory": "Chained inference: Economy + Safe travel recommends Metro + TSRTC Bus.",
            },
        },
        {
            "id": "R7",
            "name": "Chained Low-Transfer Cap",
            "cond_text": "IF Minimize Transfers is TRUE AND Max Transfers > 1",
            "act_text": "THEN Suggest capping preferred transfers at 1",
            "condition": lambda f: f.get("minimize_transfers", False) and f["max_transfers"] > 1,
            "action": lambda f: {
                "suggested_transfer_cap": 1,
                "advisory": "Chained inference: Accessibility recommends aiming for at most 1 transfer.",
            },
        },
        {
            "id": "R8",
            "name": "Fast Off-Peak Commute",
            "cond_text": "IF Weather is Clear AND Peak Hour is OFF AND Budget >= ₹80 AND Accessibility is OFF",
            "act_text": "THEN Permit Auto last-mile shortcuts for speed",
            "condition": lambda f: (
                f["weather"] == "Clear"
                and not f["peak_hour"]
                and f["max_budget"] >= 80
                and not f["accessibility"]
            ),
            "action": lambda f: {
                "allow_fast_auto": True,
                "advisory": "Clear off-peak conditions with ₹80+ budget: Auto shortcuts are allowed.",
            },
        },
    ]


def run_forward_chaining(
    weather: str,
    peak_hour: bool,
    max_budget: float,
    max_transfers: int,
    accessibility: bool,
) -> Dict[str, Any]:
    facts: Dict[str, Any] = {
        "weather": weather,
        "peak_hour": bool(peak_hour),
        "max_budget": float(max_budget),
        "max_transfers": int(max_transfers),
        "accessibility": bool(accessibility),
        "prefer_metro": False,
        "avoid_auto": False,
        "economy_mode": False,
        "minimize_transfers": False,
        "rain_safety_alert": False,
        "allow_fast_auto": False,
    }

    rules = _build_rules()
    fired_ids = set()
    fired_rules: List[Dict[str, str]] = []
    advisories: List[str] = []

    changed = True
    pass_number = 0
    while changed:
        changed = False
        pass_number += 1
        for rule in rules:
            if rule["id"] in fired_ids:
                continue
            if rule["condition"](facts):
                derived = rule["action"](facts)
                advisory = derived.pop("advisory", "")
                for key, value in derived.items():
                    facts[key] = value
                fired_ids.add(rule["id"])
                if advisory:
                    advisories.append(advisory)
                fired_rules.append({
                    "rule_id": rule["id"],
                    "name": rule["name"],
                    "pass": pass_number,
                    "condition": rule["cond_text"],
                    "action": rule["act_text"],
                    "advisory": advisory,
                })
                changed = True

    return {
        "facts": facts,
        "fired_rules": fired_rules,
        "advisories": advisories,
        "passes": pass_number,
    }




def build_state_space_plan(
    source: str,
    destination: str,
    weather: str,
    peak_hour: bool,
    route: Dict[str, Any],
    inference_result: Dict[str, Any],
    csp_result: Dict[str, Any],
    delay_risk_pct: float,
) -> List[Dict[str, Any]]:
    plan: List[Dict[str, Any]] = []
    step_no = 1

    plan.append({
        "step_no": step_no,
        "phase": "Start",
        "action": f"Initialize trip request from {source} to {destination}.",
        "preconditions": [f"At({source})", f"StationExists({destination})"],
        "effects": ["RequestRegistered", f"ConditionsKnown(Weather={weather}, Peak={peak_hour})"],
    })
    step_no += 1

    fired_ids = [r["rule_id"] for r in inference_result.get("fired_rules", [])]
    fired_label = ", ".join(fired_ids) if fired_ids else "None"
    csp_label = "PASS" if csp_result.get("passed", False) else "FAIL"
    plan.append({
        "step_no": step_no,
        "phase": "Advisory Check",
        "action": f"Run forward chaining rules ({fired_label}) and verify CSP constraints ({csp_label}).",
        "preconditions": ["RequestRegistered", "KnowledgeBaseLoaded"],
        "effects": [f"AdvisoriesComputed(Count={len(fired_ids)})", f"RouteValidated(Status={csp_label})"],
    })
    step_no += 1

    if not route.get("found", False):
        plan.append({
            "step_no": step_no,
            "phase": "No Valid Route",
            "action": "Prompt commuter to relax budget, transfer limit, or weather restrictions.",
            "preconditions": ["NoFeasiblePathFound"],
            "effects": ["AwaitingRelaxedConstraints"],
        })
        return plan

    current_service = None
    for idx, seg in enumerate(route.get("segments", [])):
        is_last = idx == len(route["segments"]) - 1
        service_label = (
            f"{seg['mode']} ({seg['line']} Line)"
            if seg["mode"] == "Metro"
            else f"{seg['mode']} ({seg['line']})"
        )
        if seg.get("is_transfer", False) and current_service is not None:
            plan.append({
                "step_no": step_no,
                "phase": "Transfer Step",
                "action": f"Transfer at {seg['from']} from {current_service} to {service_label} (~{seg['transfer_min']} min buffer).",
                "preconditions": [f"At({seg['from']})", f"OnService({current_service})"],
                "effects": [f"ReadyToBoard({service_label})", "TransferCompleted"],
            })
            step_no += 1

        phase = "Last-Mile Step" if (is_last and seg["mode"] in ("Bus", "Auto")) else "Transit Step"
        plan.append({
            "step_no": step_no,
            "phase": phase,
            "action": f"Travel {seg['from']} → {seg['to']} via {service_label} ({seg['distance_km']} km, {seg['adjusted_time_min']} min, ₹{seg['fare_inr']}).",
            "preconditions": [f"At({seg['from']})", f"FareAvailable(₹{seg['fare_inr']})", f"ModeAllowed({seg['mode']})"],
            "effects": [f"At({seg['to']})", f"OnService({service_label})", f"FareDeducted(₹{seg['fare_inr']})"],
        })
        current_service = service_label
        step_no += 1

    plan.append({
        "step_no": step_no,
        "phase": "Arrival & Feedback",
        "action": (
            f"Arrive at {destination}. Total: {route['total_time_min']} min, "
            f"{route['total_distance_km']} km, ₹{route['total_fare_inr']}. "
            f"Log actual delay vs predicted risk ({delay_risk_pct:.1f}%) to improve ML model."
        ),
        "preconditions": [f"At({destination})"],
        "effects": ["GoalReached", "CommuteFeedbackLogged"],
    })
    return plan