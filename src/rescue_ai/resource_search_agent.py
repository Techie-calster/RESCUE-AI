
import copy

from .route_agent import RouteAgent


# Fictional ambulance records for testing.
# Locations must match nodes in synthetic_map.py.
AMBULANCES = [
    {
        "ambulance_id": "AMB-101",
        "location": "A",
        "status": "available",
        "capabilities": ["ALS", "oxygen", "monitor"],
    },
    {
        "ambulance_id": "AMB-102",
        "location": "B",
        "status": "available",
        "capabilities": ["BLS", "oxygen"],
    },
    {
        "ambulance_id": "AMB-103",
        "location": "F",
        "status": "busy",
        "capabilities": ["ALS", "oxygen", "monitor"],
    },
    {
        "ambulance_id": "AMB-104",
        "location": "D",
        "status": "available",
        "capabilities": ["ALS", "oxygen", "monitor"],
    },
    {
        "ambulance_id": "AMB-105",
        "location": "G",
        "status": "available",
        "capabilities": ["ALS", "oxygen", "monitor"],
    },
    {
        "ambulance_id": "AMB-106",
        "location": "H",
        "status": "available",
        "capabilities": ["ALS", "oxygen", "monitor"],
    },
    {
        "ambulance_id": "AMB-107",
        "location": "C",
        "status": "available",
        "capabilities": ["BLS", "oxygen"],
    },
    {
        "ambulance_id": "AMB-108",
        "location": "E",
        "status": "available",
        "capabilities": ["BLS", "oxygen"],
    },
]


HOSPITALS = [
    {
        "hospital_id": "HOSP-101",
        "name": "Central Trauma Hospital",
        "location": "E",
        "status": "open",
        "available_beds": 5,
        "capabilities": ["EMERGENCY", "TRAUMA"],
    },
    {
        "hospital_id": "HOSP-102",
        "name": "Community Hospital",
        "location": "C",
        "status": "open",
        "available_beds": 3,
        "capabilities": ["EMERGENCY"],
    },
    {
        "hospital_id": "HOSP-103",
        "name": "South Medical Center",
        "location": "D",
        "status": "open",
        "available_beds": 0,
        "capabilities": ["EMERGENCY", "TRAUMA"],
    },
    {
        "hospital_id": "HOSP-104",
        "name": "Regional Trauma Centre",
        "location": "G",
        "status": "open",
        "available_beds": 12,
        "capabilities": ["EMERGENCY", "TRAUMA"],
    },
    {
        "hospital_id": "HOSP-105",
        "name": "Riverside Clinic",
        "location": "A",
        "status": "open",
        "available_beds": 4,
        "capabilities": ["EMERGENCY"],
    },
]

# Search radii (km of road distance) tried in order until enough resources are
# found. Matches the project plan: 5 km, then 10 km, then 15 km.
DEFAULT_SEARCH_RADII_KM = (5.0, 10.0, 15.0)



class ResourceSearchAgent:
    """Find and rank eligible ambulances using route travel times."""
    
    def __init__(self, ambulances=None, hospitals=None):
        self.route_agent = RouteAgent()
        # Each agent works on its own copy so simulated events (an ambulance
        # breaking down, a hospital filling up) never leak into the shared
        # module-level sample data or into other agents.
        self.ambulances = copy.deepcopy(AMBULANCES if ambulances is None else ambulances)
        self.hospitals = copy.deepcopy(HOSPITALS if hospitals is None else hospitals)
     
    def search_ambulances(
        self,
        incident_location: str,
        required_capabilities: list[str],
        *,
        max_distance_m: float | None = None,
        exclude_ids=None,
        only_ids=None,
    ) -> list[dict]:
        """Return eligible ambulances ranked by estimated travel time.

        Optional filters (all keyword-only, default = no filtering):
            max_distance_m: only units within this road distance of the incident.
            exclude_ids:    units to ignore (e.g. assigned to another incident).
            only_ids:       consider only these units.
        """
                    
        if incident_location not in self.route_agent.road_map:
            raise ValueError(
                f"Unknown incident location: {incident_location}"
            )
    
        candidates = []

        for ambulance in self.ambulances:
            # 1. Ignore busy or unavailable ambulances.
            if ambulance["status"] != "available":
                continue
            if exclude_ids and ambulance["ambulance_id"] in exclude_ids:
                continue
            if only_ids is not None and ambulance["ambulance_id"] not in only_ids:
                continue

            # 2. Check whether all required capabilities are available.
            if not set(required_capabilities).issubset(
                set(ambulance["capabilities"])
            ):
                continue

            # 3. Calculate the route from the ambulance to the incident.
            try:
                route = self.route_agent.calculate_route(
                    ambulance["location"],
                    incident_location,
                )
            except ValueError:
                continue

            if max_distance_m is not None and route["distance_m"] > max_distance_m:
                continue

            # 4. Build the candidate response.
            candidates.append({
                "ambulance_id": ambulance["ambulance_id"],
                "location": ambulance["location"],
                "capabilities": ambulance["capabilities"],
                "distance_m": route["distance_m"],
                "eta_minutes": route["eta_minutes"],
                "route": route["route"],
            })

        # 5. Rank the fastest candidates first.
        candidates.sort(key=lambda item: item["eta_minutes"])

        return candidates

    
    def search_hospitals(
        self,
        incident_location: str,
        required_capabilities: list[str],
        *,
        max_distance_m: float | None = None,
        reserved_beds=None,
    ) -> list[dict]:
        """Find and rank suitable hospitals by estimated travel time.

        Optional filters (keyword-only, default = no filtering):
            max_distance_m: only hospitals within this road distance.
            reserved_beds:  {hospital_id: beds} already promised to other
                            incidents; they are subtracted from availability.
        """

        if incident_location not in self.route_agent.road_map:
            raise ValueError(
                f"Unknown incident location: {incident_location}"
            )

        candidates = []

        for hospital in self.hospitals:
            # Exclude closed hospitals and hospitals with no reported beds.
            if hospital["status"] != "open":
                continue

            free_beds = hospital["available_beds"] - (
                (reserved_beds or {}).get(hospital["hospital_id"], 0)
            )
            if free_beds <= 0:
                continue

            # Ensure the hospital has all requested capabilities.
            if not set(required_capabilities).issubset(
                set(hospital["capabilities"])
            ):
                continue

            try:
                route = self.route_agent.calculate_route(
                    incident_location,
                    hospital["location"],
                )
            except ValueError:
                continue

            if max_distance_m is not None and route["distance_m"] > max_distance_m:
                continue

            candidates.append({
                "hospital_id": hospital["hospital_id"],
                "name": hospital["name"],
                "location": hospital["location"],
                "available_beds": free_beds,
                "capabilities": hospital["capabilities"],
                "distance_m": route["distance_m"],
                "eta_minutes": route["eta_minutes"],
                "route": route["route"],
            })

        candidates.sort(key=lambda item: item["eta_minutes"])
        return candidates

    # ------------------------------------------------------------------
    # Radius expansion (5 km -> 10 km -> 15 km)
    # ------------------------------------------------------------------
    @staticmethod
    def _expand(search, is_sufficient, radii_km) -> dict:
        radii = sorted(float(r) for r in radii_km)
        if not radii or radii[0] <= 0:
            raise ValueError("radii_km must contain positive distances.")
        tried, candidates = [], []
        for radius in radii:
            tried.append(radius)
            candidates = search(radius * 1000.0)
            if is_sufficient(candidates):
                return {"candidates": candidates, "radius_km": radius,
                        "radii_tried_km": tried, "sufficient": True}
        # Nothing sufficient even at the widest radius: return what was found
        # and say so, rather than pretending the need was met.
        return {"candidates": candidates, "radius_km": radii[-1],
                "radii_tried_km": tried, "sufficient": False}

<<<<<<< HEAD
=======
    def search_ambulances_expanding(
        self,
        incident_location: str,
        required_capabilities: list[str],
        is_sufficient,
        *,
        radii_km=DEFAULT_SEARCH_RADII_KM,
        exclude_ids=None,
    ) -> dict:
        """Search ambulances within the smallest radius that satisfies
        `is_sufficient(candidates)`, widening 5 -> 10 -> 15 km as needed.

        Returns {"candidates", "radius_km", "radii_tried_km", "sufficient"}.
        """
        return self._expand(
            lambda max_m: self.search_ambulances(
                incident_location, required_capabilities,
                max_distance_m=max_m, exclude_ids=exclude_ids),
            is_sufficient, radii_km,
        )

    def search_hospitals_expanding(
        self,
        incident_location: str,
        required_capabilities: list[str],
        is_sufficient,
        *,
        radii_km=DEFAULT_SEARCH_RADII_KM,
        reserved_beds=None,
    ) -> dict:
        """Hospital counterpart of `search_ambulances_expanding`."""
        return self._expand(
            lambda max_m: self.search_hospitals(
                incident_location, required_capabilities,
                max_distance_m=max_m, reserved_beds=reserved_beds),
            is_sufficient, radii_km,
        )


>>>>>>> d2638b8df3b91fd6b5d3cecc8d0ddfc86e33b08b
if __name__ == "__main__":
    agent = ResourceSearchAgent()

    results = agent.search_ambulances(
        incident_location="E",
        required_capabilities=["ALS"],
    )

    print("RESCUE-AI Resource Search Agent")
    print("-" * 35)

    if not results:
        print("No eligible ambulances found.")
    else:
        for rank, ambulance in enumerate(results, start=1):
            print(f"\nRank: {rank}")
            print("Ambulance:", ambulance["ambulance_id"])
            print("Location:", ambulance["location"])
            print("ETA:", ambulance["eta_minutes"], "minutes")
            print("Distance:", ambulance["distance_m"], "meters")
            print("Route:", " -> ".join(ambulance["route"]))

    
    
    print("\nRESCUE-AI Hospital Search")
    print("-" * 35)

    hospitals = agent.search_hospitals(
        incident_location="A",
        required_capabilities=["TRAUMA"],
    )

    for rank, hospital in enumerate(hospitals, start=1):
        print(f"\nRank: {rank}")
        print("Hospital:", hospital["name"])
        print("Location:", hospital["location"])
        print("Available beds:", hospital["available_beds"])
        print("ETA:", hospital["eta_minutes"], "minutes")
        print("Route:", " -> ".join(hospital["route"]))
        
