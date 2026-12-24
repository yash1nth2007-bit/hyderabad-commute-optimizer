"""
search_and_csp.py  (Member 2)
--------------------------------------
Implements three Fundamentals of AI (FAI) modules for the Hyderabad Commute Optimizer:

- Module II  : Uninformed Search - Uniform Cost Search (UCS) minimizing distance/stops
- Module III : Informed Search   - A* Search minimizing weather/traffic-adjusted time
- Module IV  : CSP (Constraint Satisfaction Problem) - Constraint Checker & Backtracking Solver
"""

from __future__ import annotations

import heapq
import math
from typing import Any, Dict, List, Optional, Set, Tuple

from src.rules_and_planner import build_graph


# 0.85 km/min = 51 km/h (faster than any edge in our KB, so h(n) never overestimates!)
MAX_SPEED_KM_PER_MIN = 0.85




def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate straight-line (great-circle) distance between two GPS points in km."""
    radius_km = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return radius_km * c


def heuristic_time_min(station: str, goal: str, kb: Dict[str, Any]) -> float:
    """Admissible A* heuristic h(n) = straight_line_distance_km / MAX_SPEED_KM_PER_MIN."""
    s1 = kb["stations"][station]
    s2 = kb["stations"][goal]
    dist_km = haversine_km(s1["lat"], s1["lon"], s2["lat"], s2["lon"])
    return round(dist_km / MAX_SPEED_KM_PER_MIN, 2)


def get_service_key(edge: Dict[str, Any]) -> str:
    """Identify transit line/mode so transfers are detected accurately."""
    if edge["mode"] == "Metro":
        return f"Metro-{edge['line']}"
    return edge["mode"]


def compute_edge_time_min(
    edge: Dict[str, Any],
    weather: str,
    peak_hour: bool,
    kb: Dict[str, Any],
) -> float:
    """Compute travel time adjusted for weather and peak hour."""
    meta = kb["metadata"]
    weather_mult = meta["weather_multipliers"].get(weather, {}).get(edge["mode"], 1.0)
    peak_mult = meta["peak_hour_multipliers"].get(edge["mode"], 1.0) if peak_hour else 1.0
    return round(edge["time_min"] * weather_mult * peak_mult, 1)


def compute_transfer_time_min(prev_service: Optional[str], next_service: str, kb: Dict[str, Any]) -> float:
    """Return transfer penalty (minutes) when switching between lines or modes."""
    if prev_service is None or prev_service == next_service:
        return 0.0
    transfer_cfg = kb["metadata"]["transfer_time_min"]
    if prev_service.startswith("Metro-") and next_service.startswith("Metro-"):
        return float(transfer_cfg["metro_to_metro"])
    return float(transfer_cfg["mode_change"])


def _determine_primary_mode(segments: List[Dict[str, Any]]) -> str:
    """Pick the mode that covers the longest distance."""
    if not segments:
        return "Metro"
    distance_by_mode: Dict[str, float] = {}
    for seg in segments:
        distance_by_mode[seg["mode"]] = distance_by_mode.get(seg["mode"], 0.0) + seg["distance_km"]
    return max(distance_by_mode, key=distance_by_mode.get)


def build_route_summary(
    algorithm: str,
    source: str,
    edges: List[Dict[str, Any]],
    kb: Dict[str, Any],
    weather: str,
    peak_hour: bool,
    nodes_expanded: int,
) -> Dict[str, Any]:
    stations = [source]
    segments: List[Dict[str, Any]] = []
    total_distance = 0.0
    total_time = 0.0
    total_fare = 0.0
    transfers = 0
    uses_auto = False
    prev_service: Optional[str] = None

    for edge in edges:
        service = get_service_key(edge)
        is_transfer = prev_service is not None and prev_service != service
        transfer_min = compute_transfer_time_min(prev_service, service, kb)
        adj_time = compute_edge_time_min(edge, weather, peak_hour, kb)

        if is_transfer:
            transfers += 1
        if edge["mode"] == "Auto":
            uses_auto = True

        total_distance += edge["distance_km"]
        total_time += adj_time + transfer_min
        total_fare += edge["fare_inr"]

        stations.append(edge["to"])
        segments.append({
            "from": edge["from"],
            "to": edge["to"],
            "mode": edge["mode"],
            "line": edge["line"],
            "service": service,
            "distance_km": edge["distance_km"],
            "base_time_min": edge["time_min"],
            "adjusted_time_min": adj_time,
            "fare_inr": edge["fare_inr"],
            "last_mile_risk": edge["last_mile_risk"],
            "is_transfer": is_transfer,
            "transfer_min": transfer_min,
        })
        prev_service = service

    access_scores = [kb["stations"][s]["accessibility_score"] for s in stations]
    avg_access = round(sum(access_scores) / len(access_scores), 2) if access_scores else 0.0

    return {
        "algorithm": algorithm,
        "found": True,
        "stations": stations,
        "segments": segments,
        "total_distance_km": round(total_distance, 1),
        "total_time_min": round(total_time, 1),
        "total_fare_inr": round(total_fare, 0),
        "transfers": transfers,
        "stops": len(edges),
        "uses_auto": uses_auto,
        "nodes_expanded": nodes_expanded,
        "primary_mode": _determine_primary_mode(segments),
        "avg_accessibility": avg_access,
    }


def empty_route(algorithm: str, message: str = "No valid route found.") -> Dict[str, Any]:
    return {
        "algorithm": algorithm,
        "found": False,
        "message": message,
        "stations": [],
        "segments": [],
        "total_distance_km": 0.0,
        "total_time_min": 0.0,
        "total_fare_inr": 0.0,
        "transfers": 0,
        "stops": 0,
        "uses_auto": False,
        "nodes_expanded": 0,
        "primary_mode": "Metro",
        "avg_accessibility": 0.0,
    }


def _same_station_route(algorithm: str, station: str, kb: Dict[str, Any]) -> Dict[str, Any]:
    access = kb["stations"][station]["accessibility_score"]
    return {
        "algorithm": algorithm,
        "found": True,
        "stations": [station],
        "segments": [],
        "total_distance_km": 0.0,
        "total_time_min": 0.0,
        "total_fare_inr": 0.0,
        "transfers": 0,
        "stops": 0,
        "uses_auto": False,
        "nodes_expanded": 1,
        "primary_mode": "Metro" if kb["stations"][station]["is_metro"] else "Bus",
        "avg_accessibility": float(access),
    }



def uniform_cost_search(
    kb: Dict[str, Any],
    source: str,
    destination: str,
    weather: str = "Clear",
    peak_hour: bool = False,
) -> Dict[str, Any]:
    if source == destination:
        return _same_station_route("UCS (Uninformed - Shortest Distance)", source, kb)

    graph = build_graph(kb)
    counter = 0
    frontier: List[Tuple[float, int, int, str, List[Dict[str, Any]]]] = [
        (0.0, 0, counter, source, [])
    ]
    best_dist: Dict[str, float] = {}
    nodes_expanded = 0

    while frontier:
        dist, stops, _, current, path = heapq.heappop(frontier)
        if current in best_dist and dist >= best_dist[current]:
            continue
        best_dist[current] = dist
        nodes_expanded += 1

        if current == destination:
            return build_route_summary(
                algorithm="UCS (Uninformed - Shortest Distance)",
                source=source,
                edges=path,
                kb=kb,
                weather=weather,
                peak_hour=peak_hour,
                nodes_expanded=nodes_expanded,
            )

        for edge in graph[current]:
            neighbor = edge["to"]
            new_dist = round(dist + edge["distance_km"], 3)
            if neighbor not in best_dist or new_dist < best_dist[neighbor]:
                counter += 1
                heapq.heappush(
                    frontier,
                    (new_dist, stops + 1, counter, neighbor, path + [edge]),
                )

    return empty_route("UCS (Uninformed - Shortest Distance)", "No connecting path found.")



def a_star_search(
    kb: Dict[str, Any],
    source: str,
    destination: str,
    weather: str = "Clear",
    peak_hour: bool = False,
    forbidden_modes: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    if source == destination:
        return _same_station_route("A* (Informed - Fastest Time)", source, kb)

    graph = build_graph(kb)
    blocked = forbidden_modes or set()
    counter = 0

    start_h = heuristic_time_min(source, destination, kb)
    frontier: List[Tuple[float, float, int, str, Optional[str], List[Dict[str, Any]]]] = [
        (start_h, 0.0, counter, source, None, [])
    ]
    best_g: Dict[Tuple[str, Optional[str]], float] = {}
    nodes_expanded = 0

    while frontier:
        _, g_score, _, current, current_service, path = heapq.heappop(frontier)
        state = (current, current_service)

        if state in best_g and g_score >= best_g[state]:
            continue
        best_g[state] = g_score
        nodes_expanded += 1

        if current == destination:
            return build_route_summary(
                algorithm="A* (Informed - Fastest Time)",
                source=source,
                edges=path,
                kb=kb,
                weather=weather,
                peak_hour=peak_hour,
                nodes_expanded=nodes_expanded,
            )

        for edge in graph[current]:
            if edge["mode"] in blocked:
                continue

            next_station = edge["to"]
            next_service = get_service_key(edge)
            edge_time = compute_edge_time_min(edge, weather, peak_hour, kb)
            transfer_time = compute_transfer_time_min(current_service, next_service, kb)

            new_g = round(g_score + edge_time + transfer_time, 2)
            next_state = (next_station, next_service)

            if next_state not in best_g or new_g < best_g[next_state]:
                new_h = heuristic_time_min(next_station, destination, kb)
                new_f = round(new_g + new_h, 2)
                counter += 1
                heapq.heappush(
                    frontier,
                    (new_f, new_g, counter, next_station, next_service, path + [edge]),
                )

    return empty_route("A* (Informed - Fastest Time)", "No path found with current mode restrictions.")




def check_csp_constraints(
    route: Dict[str, Any],
    max_budget: float,
    max_transfers: int,
    weather: str,
    accessibility: bool = False,
    avoid_auto_rule: bool = False,
) -> Dict[str, Any]:
    if not route.get("found", False):
        return {
            "passed": False,
            "constraints": [],
            "violations": ["No candidate route exists to validate."],
        }

    constraints: List[Dict[str, Any]] = []
    violations: List[str] = []

    budget_ok = route["total_fare_inr"] <= max_budget
    constraints.append({
        "id": "C1",
        "name": "Max Budget (₹)",
        "passed": budget_ok,
        "detail": f"Fare ₹{route['total_fare_inr']:.0f} vs limit ₹{max_budget:.0f}",
    })
    if not budget_ok:
        violations.append(f"Budget exceeded: ₹{route['total_fare_inr']:.0f} > ₹{max_budget:.0f}")

    transfers_ok = route["transfers"] <= max_transfers
    constraints.append({
        "id": "C2",
        "name": "Max Transfers",
        "passed": transfers_ok,
        "detail": f"{route['transfers']} transfer(s) vs limit {max_transfers}",
    })
    if not transfers_ok:
        violations.append(f"Too many transfers: {route['transfers']} > {max_transfers}")

    if weather == "Heavy_Rain":
        rain_ok = not route["uses_auto"]
        constraints.append({
            "id": "C3",
            "name": "No Open Auto in Heavy Rain",
            "passed": rain_ok,
            "detail": "Auto-free (Safe)" if rain_ok else "Uses open Auto in Heavy Rain",
        })
        if not rain_ok:
            violations.append("Safety violation: open Auto used during Heavy_Rain.")
    else:
        constraints.append({
            "id": "C3",
            "name": "No Open Auto in Heavy Rain",
            "passed": True,
            "detail": f"Not triggered (Weather: {weather})",
        })

    if accessibility or (avoid_auto_rule and weather != "Heavy_Rain"):
        label = (
            "Accessibility Mode (Avoid Auto)"
            if accessibility
            else "Safety Rule (Avoid Auto in Rain + Peak)"
        )
        auto_ok = not route["uses_auto"]
        constraints.append({
            "id": "C4",
            "name": label,
            "passed": auto_ok,
            "detail": "Auto-free (Compliant)" if auto_ok else "Route includes Auto segment",
        })
        if not auto_ok:
            violations.append(f"{label} violated: route uses Auto.")

    return {
        "passed": len(violations) == 0,
        "constraints": constraints,
        "violations": violations,
    }


def _backtrack_csp(
    graph: Dict[str, List[Dict[str, Any]]],
    kb: Dict[str, Any],
    source: str,
    destination: str,
    weather: str,
    peak_hour: bool,
    max_budget: float,
    max_transfers: int,
    block_auto: bool,
    max_hops: int = 8,
) -> Tuple[Optional[List[Dict[str, Any]]], int]:
    best_edges: Optional[List[Dict[str, Any]]] = None
    best_time = float("inf")
    nodes_explored = 0

    def dfs(
        current: str,
        current_service: Optional[str],
        visited: Set[str],
        path: List[Dict[str, Any]],
        time_so_far: float,
        fare_so_far: float,
        transfers_so_far: int,
    ) -> None:
        nonlocal best_edges, best_time, nodes_explored
        nodes_explored += 1

        if current == destination:
            if time_so_far < best_time:
                best_time = time_so_far
                best_edges = list(path)
            return

        if len(path) >= max_hops:
            return

        candidates = []
        for edge in graph[current]:
            nxt = edge["to"]
            if nxt in visited:
                continue
            if block_auto and edge["mode"] == "Auto":
                continue

            next_service = get_service_key(edge)
            new_transfers = transfers_so_far + (
                1 if (current_service is not None and current_service != next_service) else 0
            )
            if new_transfers > max_transfers:
                continue

            new_fare = fare_so_far + edge["fare_inr"]
            if new_fare > max_budget:
                continue

            step_time = compute_edge_time_min(edge, weather, peak_hour, kb)
            t_wait = compute_transfer_time_min(current_service, next_service, kb)
            new_time = time_so_far + step_time + t_wait
            if new_time + heuristic_time_min(nxt, destination, kb) >= best_time:
                continue

            candidates.append((new_time, nxt, next_service, new_fare, new_transfers, edge))

        candidates.sort(key=lambda item: item[0])

        for new_time, nxt, next_service, new_fare, new_transfers, edge in candidates:
            visited.add(nxt)
            path.append(edge)
            dfs(nxt, next_service, visited, path, new_time, new_fare, new_transfers)
            path.pop()
            visited.remove(nxt)

    dfs(source, None, {source}, [], 0.0, 0.0, 0)
    return best_edges, nodes_explored


def solve_csp_fallback(
    kb: Dict[str, Any],
    source: str,
    destination: str,
    weather: str,
    peak_hour: bool,
    max_budget: float,
    max_transfers: int,
    accessibility: bool = False,
    avoid_auto_rule: bool = False,
) -> Dict[str, Any]:
    if source == destination:
        return _same_station_route("CSP Backtracking Fallback", source, kb)

    graph = build_graph(kb)
    strict_block_auto = (weather == "Heavy_Rain") or accessibility or avoid_auto_rule

    edges, expanded = _backtrack_csp(
        graph=graph,
        kb=kb,
        source=source,
        destination=destination,
        weather=weather,
        peak_hour=peak_hour,
        max_budget=max_budget,
        max_transfers=max_transfers,
        block_auto=strict_block_auto,
    )

    if edges is not None:
        return build_route_summary(
            algorithm="CSP Backtracking (Valid Alternative)",
            source=source,
            edges=edges,
            kb=kb,
            weather=weather,
            peak_hour=peak_hour,
            nodes_expanded=expanded,
        )

    if strict_block_auto and weather != "Heavy_Rain":
        edges, expanded_retry = _backtrack_csp(
            graph=graph,
            kb=kb,
            source=source,
            destination=destination,
            weather=weather,
            peak_hour=peak_hour,
            max_budget=max_budget,
            max_transfers=max_transfers,
            block_auto=False,
        )
        if edges is not None:
            return build_route_summary(
                algorithm="CSP Backtracking (Hard Constraints Only)",
                source=source,
                edges=edges,
                kb=kb,
                weather=weather,
                peak_hour=peak_hour,
                nodes_expanded=expanded + expanded_retry,
            )

    return empty_route(
        "CSP Backtracking (Valid Alternative)",
        "No route satisfies the current budget, transfer, and rain-safety constraints.",
    )