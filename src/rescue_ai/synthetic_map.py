
import math

import networkx as nx

# Fictional coordinates for the synthetic intersections, laid out loosely to
# match the road lengths below (around central Delhi so the sample incident in
# output/crash2 falls inside the map). Demonstration data only.
NODE_COORDINATES = {
    "A": (28.698983, 77.215000),
    "B": (28.690000, 77.215000),
    "C": (28.690000, 77.223192),
    "D": (28.681915, 77.215000),
    "E": (28.685624, 77.218759),
    "F": (28.693414, 77.211672),
    # Outlying locations (single road each, so they create no shortcuts between
    # the core intersections). Far enough to need a wider search radius.
    "G": (28.640000, 77.230000),
    "H": (28.600000, 77.260000),
}

# An incident further than this from every intersection is outside the map.
MAX_SNAP_DISTANCE_M = 5000.0


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres."""
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def nearest_node(
    latitude: float,
    longitude: float,
    graph: "nx.Graph | None" = None,
    max_distance_m: float = MAX_SNAP_DISTANCE_M,
) -> tuple[str, float]:
    """Snap a GPS position to the closest intersection.

    Returns (node_id, distance_in_metres). Raises ValueError when the position
    is invalid or further than `max_distance_m` from every intersection, rather
    than silently routing an out-of-area incident from the wrong place.
    """
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError(f"Invalid coordinates: ({latitude}, {longitude})")
    graph = graph if graph is not None else create_synthetic_map()

    best_node, best_dist = None, math.inf
    for node, data in graph.nodes(data=True):
        if "lat" not in data or "lon" not in data:
            continue
        d = haversine_m(latitude, longitude, data["lat"], data["lon"])
        if d < best_dist:
            best_node, best_dist = node, d

    if best_node is None:
        raise ValueError("The road map has no georeferenced intersections.")
    if best_dist > max_distance_m:
        raise ValueError(
            f"Location ({latitude:.5f}, {longitude:.5f}) is {best_dist / 1000:.1f} km from "
            f"the nearest mapped intersection; it is outside the synthetic map."
        )
    return best_node, round(best_dist, 1)


def create_synthetic_map() -> nx.Graph:
    """Create a fictional road network for RESCUE-AI."""

    road_map = nx.Graph()
         
    # Fictional road intersections
    intersections = {
        "A": "North Junction",
        "B": "Central Junction",
        "C": "East Junction",
        "D": "South Junction",
        "E": "Hospital Junction",
        "F": "West Junction",
        "G": "Southern Depot",
        "H": "Outer Ring Station",
    }

    for node, name in intersections.items():
        lat, lon = NODE_COORDINATES[node]
        road_map.add_node(node, name=name, lat=lat, lon=lon)
       
    # start, end, distance (meters), estimated travel time (seconds)
    roads = [
        ("A", "B", 1000, 120),
        ("A", "F", 700, 100),
        ("F", "B", 500, 60),
        ("B", "C", 800, 100),
        ("B", "D", 900, 120),
        ("C", "E", 600, 80),
        ("D", "E", 500, 70),
        ("F", "D", 1000, 130),
        ("D", "G", 7000, 560),    # ~7.5 km from the hospital junction
        ("G", "H", 6500, 520),    # ~14 km from the hospital junction
    ]
    
    for start, end, distance, travel_time in roads:
        road_map.add_edge(
            start,
            end,
            distance_m=distance,
            travel_time_s=travel_time,
        )
        
    return road_map


if __name__ == "__main__":
    graph = create_synthetic_map()

    print("RESCUE-AI Synthetic Road Map")
    print("Intersections:", graph.number_of_nodes())
    print("Roads:", graph.number_of_edges())
    print("Nodes:", list(graph.nodes))
