
import networkx as nx

from .synthetic_map import create_synthetic_map


class RouteAgent:
    """Find the fastest route through the synthetic road network."""

    def __init__(self):
        self.road_map = create_synthetic_map()
        self._blocked_roads: dict[frozenset, dict] = {}

    def block_road(self, node_a: str, node_b: str) -> None:
        """Close a road (e.g. after a new obstruction). Routes avoid it."""
        if not self.road_map.has_edge(node_a, node_b):
            if frozenset((node_a, node_b)) in self._blocked_roads:
                return  # already blocked
            raise ValueError(f"No road between {node_a} and {node_b}.")
        self._blocked_roads[frozenset((node_a, node_b))] = dict(
            self.road_map[node_a][node_b]
        )
        self.road_map.remove_edge(node_a, node_b)

    def unblock_road(self, node_a: str, node_b: str) -> None:
        """Re-open a road previously closed with block_road()."""
        key = frozenset((node_a, node_b))
        if key not in self._blocked_roads:
            raise ValueError(f"Road {node_a}-{node_b} is not currently blocked.")
        self.road_map.add_edge(node_a, node_b, **self._blocked_roads.pop(key))

    @property
    def blocked_roads(self) -> list[tuple[str, ...]]:
        return sorted(tuple(sorted(k)) for k in self._blocked_roads)

    def calculate_route(self, origin: str, destination: str) -> dict:
        """
        Calculate the fastest route.

        Args:
            origin: Starting intersection ID, such as A.
            destination: Destination intersection ID, such as E.
        """

        if origin not in self.road_map:
            raise ValueError(f"Unknown origin intersection: {origin}")

        if destination not in self.road_map:
            raise ValueError(f"Unknown destination intersection: {destination}")

        try:
            path = nx.shortest_path(
                self.road_map,
                source=origin,
                target=destination,
                weight="travel_time_s",
                method="dijkstra",
            )
        except nx.NetworkXNoPath as exc:
            raise ValueError("No road route connects these intersections.") from exc

        total_distance = 0
        total_time = 0

        for start, end in zip(path, path[1:]):
            road = self.road_map[start][end]
            total_distance += road["distance_m"]
            total_time += road["travel_time_s"]

        return {
            "origin": origin,
            "destination": destination,
            "route": path,
            "distance_m": total_distance,
            "travel_time_seconds": total_time,
            "eta_minutes": round(total_time / 60, 2),
            "algorithm": "Dijkstra",
            "map_type": "synthetic",
        }


if __name__ == "__main__":
    agent = RouteAgent()

    result = agent.calculate_route("A", "E")

    print("RESCUE-AI Route Agent")
    print("-" * 30)
    print("Origin:", result["origin"])
    print("Destination:", result["destination"])
    print("Fastest route:", " -> ".join(result["route"]))
    print("Distance:", result["distance_m"], "meters")
    print("Estimated travel time:", result["eta_minutes"], "minutes")
    