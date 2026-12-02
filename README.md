# 🚨 RESCUE-AI – Emergency Response Coordination System

**An intelligent multi-agent system for emergency resource discovery, route optimization, and emergency response coordination.**

RESCUE-AI is a research prototype designed to demonstrate how intelligent agents can support emergency response coordination by identifying suitable emergency resources and calculating efficient routes.

The system currently implements a synthetic road network, ambulance and hospital resource search, shortest-time route calculation, and REST API integration using Python and FastAPI.

---

## 📌 Project Overview

During emergencies, identifying suitable resources and determining efficient routes are important parts of response coordination.

RESCUE-AI explores a multi-agent approach to this problem through specialized agents that work together to:

- Identify available emergency ambulances.
- Filter resources according to required medical capabilities.
- Search for suitable hospitals based on capabilities and reported bed availability.
- Calculate routes between locations.
- Estimate travel distance and travel time.
- Rank suitable resources based on estimated travel time.
- Expose agent functionality through REST APIs.

**Current implementation:** A research prototype using synthetic road-network and resource data. It is not connected to live emergency services.

---

## 🎯 Project Objectives

1. Develop specialized agents for emergency resource search and route calculation.
2. Represent a road network using graph-based structures.
3. Apply Dijkstra's shortest-path algorithm for travel-time optimization.
4. Identify suitable ambulances based on availability and capabilities.
5. Identify hospitals based on status, capabilities, and reported bed availability.
6. Provide API endpoints for communication between system components.
7. Build a foundation for integration with the RESCUE-AI Coordinator Agent.

---

## 🏗️ System Architecture

The current implementation consists of the following components:

```text
                 RESCUE-AI
                     |
             Emergency Incident
                     |
                     v
          Resource Search Agent
                     |
              +------+------+
              |             |
              v             v
        Ambulance Search  Hospital Search
              |             |
              +------+------+
                     |
                     v
                Route Agent
                     |
                     v
             Synthetic Road Map
                     |
                     v
             Dijkstra Algorithm
                     |
                     v
          Distance and ETA Calculation
                     |
                     v
           Ranked Recommendations
                     |
                     v
             Coordinator Integration
```

### Agent Responsibilities

#### 1. Route Agent

The Route Agent calculates the fastest route between two intersections using Dijkstra's shortest-path algorithm.

**Responsibilities:**
- Read the synthetic road network.
- Identify available paths between intersections.
- Calculate the minimum travel-time path.
- Calculate total route distance.
- Estimate travel time.
- Return structured route information.

**Example:**

```json
{
  "origin": "A",
  "destination": "E",
  "route": ["A", "F", "D", "E"],
  "distance_m": 2200,
  "travel_time_seconds": 300,
  "eta_minutes": 5.0,
  "algorithm": "Dijkstra",
  "map_type": "synthetic"
}
```


#### 2. Resource Search Agent

The Resource Search Agent identifies and ranks suitable emergency resources.

**Ambulance Search:**
- Checks ambulance availability.
- Filters by required medical capabilities.
- Calculates estimated travel time.
- Ranks eligible ambulances by ETA.

**Hospital Search:**
- Checks hospital operational status.
- Checks reported available beds.
- Filters by required medical capabilities.
- Calculates estimated travel time.
- Ranks eligible hospitals by ETA.

The agent returns candidate recommendations for further coordination.

---

## 🗺️ Synthetic Map Approach

The current prototype uses a synthetic road network built with NetworkX.

Instead of downloading real-world map data, the project creates fictional intersections and roads for controlled testing.

### Road Network

The synthetic map contains:

- 8 intersections (6 core + 2 outlying).
- 10 roads.
- Distance information for each road.
- Estimated travel time for each road.

### Sample Intersections

| ID | Intersection |
|---|---|
| A | North Junction |
| B | Central Junction |
| C | East Junction |
| D | South Junction |
| E | Hospital Junction |
| F | West Junction |
| G | Southern Depot (outlying, ~7.5 km from E by road) |
| H | Outer Ring Station (outlying, ~14 km from E by road) |

G and H hang off the core network by a single road each, so they create no shortcuts. They exist so the 5 -> 10 -> 15 km search-radius expansion has something to find. Every intersection has a fictional GPS position (`NODE_COORDINATES`), used by `nearest_node()` to map an incident's lat/lon onto the map.

Each intersection represents a graph node, and each road represents an edge.

Each edge stores:

- `distance_m` – road distance in meters.
- `travel_time_s` – estimated travel time in seconds.

### Routing Algorithm

The Route Agent uses Dijkstra's algorithm with `travel_time_s` as the edge weight.

This means the selected route minimizes estimated travel time rather than simply minimizing physical distance.

**Note:** All roads, locations, distances, and travel times are fictional demonstration data.

---

## 🚑 Sample Resource Data

The prototype includes fictional ambulance records.

| Ambulance ID | Location | Status | Capability |
|---|---|---|---|
| AMB-101 | A | Available | ALS |
| AMB-102 | B | Available | BLS |
| AMB-103 | F | Busy | ALS |
| AMB-104 | D | Available | ALS |
| AMB-105 | G | Available | ALS |
| AMB-106 | H | Available | ALS |
| AMB-107 | C | Available | BLS |
| AMB-108 | E | Available | BLS |

### Sample Hospital Data

| Hospital ID | Hospital Name | Location | Available Beds | Capability |
|---|---|---|---:|---|
| HOSP-101 | Central Trauma Hospital | E | 5 | Emergency, Trauma |
| HOSP-102 | Community Hospital | C | 3 | Emergency |
| HOSP-103 | South Medical Center | D | 0 | Emergency, Trauma |
| HOSP-104 | Regional Trauma Centre | G | 12 | Emergency, Trauma |
| HOSP-105 | Riverside Clinic | A | 4 | Emergency |

These records are stored in memory and are used only for prototype testing.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Main programming language |
| NetworkX | Synthetic graph and road-network representation |
| FastAPI | REST API development |
| Uvicorn | API server |
| Pydantic | Request validation |
| Pytest | Automated testing |
| HTTPX | API testing through FastAPI TestClient |
| Git & GitHub | Version control and collaboration |

---

## 📂 Project Structure

```text
RESCUE-AI/
│
├── src/
│   └── rescue_ai/
│       ├── __init__.py
│       ├── synthetic_map.py
│       ├── route_agent.py
│       ├── resource_search_agent.py
│       ├── severity_resource_demand.py   # Model 2
│       ├── api.py
│       └── coordinator/                  # trained Coordinator + replanning
│           ├── agent.py, model.py, optimizer.py, simulator.py
│           ├── features.py, train.py, evaluation.py
│           ├── adapter.py, replanning.py, demo.py
│           └── schemas.py
│
├── models/
│   ├── coordinator.joblib            # trained coordinator
│   └── coordinator_metrics.json
│
├── tests/
│   ├── test_agents.py
│   ├── test_api.py
│   ├── test_coordinator.py
│   ├── test_coordinator_api.py
│   └── test_replanning.py
│
├── .venv/
├── .gitignore
├── README.md
└── requirements.txt
```

---

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.12 or compatible Python 3 version.
- Git.
- Visual Studio Code (recommended).

### 1. Clone the Repository

```bash
git clone https://github.com/Techie-calster/RESCUE-AI.git
```

### 2. Navigate to the Project

```bash
cd RESCUE-AI
```

### 3. Create a Virtual Environment

**Windows:**

```powershell
python -m venv .venv
```

### 4. Activate the Environment

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
python -m pip install --upgrade pip

python -m pip install -e . --group dev      # or: uv sync
```

### 6. Run the Whole Project (one command)

```bash
streamlit run integration.py
```

The incident form opens in your browser. Fill it in, pick the location and upload an accident photo, then submit. The page then walks through every stage and shows what each produced:

1. **Vision models** - accident, people and wounds found (with the annotated image).
2. **Model 2** - severity and the ambulances / paramedic teams needed.
3. **Resource search** - nearest ambulances and hospitals (search widens 5 -> 10 -> 15 km if needed).
4. **Coordinator Agent** - the response plan: which ambulances, which hospital(s), actions, and anything a dispatcher should double-check.
5. **Replanning** - a tab to simulate changes (ambulance breaks down, road blocked, hospital full, more casualties, fire) and watch the plan adapt.

Sidebar: operator inputs (fire at the scene, road congestion) and a button to clear demo data. Incidents are saved to `data/rescue_ai.sqlite` (override with the `RESCUE_AI_DB` environment variable) and are shared with the API server, so both show the same incidents. The first photo is slow because the vision models load once.

If the incident location is outside the demo map (central Delhi), the page asks you to pick an intersection instead of failing.

### 7. Run the Synthetic Map

```bash
python -m src.rescue_ai.synthetic_map
```

### 8. Run the Route Agent

```bash
python -m src.rescue_ai.route_agent
```

### 9. Run the Resource Search Agent

```bash
python -m src.rescue_ai.resource_search_agent
```

---

## 🚀 Running the FastAPI Server

Start the API server from the project root:

```bash
python -m uvicorn src.rescue_ai.api:app --reload
```

The API will be available at:

**Base URL:** `http://127.0.0.1:8000`

**Interactive API Documentation:**

http://127.0.0.1:8000/docs

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check API health |
| POST | `/agents/route` | Calculate fastest route |
| POST | `/agents/ambulances/search` | Search suitable ambulances |
| POST | `/agents/hospitals/search` | Search suitable hospitals |
| POST | `/agents/emergency/recommend` | Get combined resource recommendations |

### 1. Health Check

```http
GET /health
```

### 2. Route Calculation

```http
POST /agents/route
```

Request:

```json
{
  "origin": "A",
  "destination": "E"
}
```

### 3. Ambulance Search

```http
POST /agents/ambulances/search
```

Request:

```json
{
  "incident_location": "E",
  "required_capabilities": ["ALS"]
}
```
### 4. Hospital Search

```http
POST /agents/hospitals/search
```

Request:

```json
{
  "incident_location": "A",
  "required_capabilities": ["TRAUMA"]
}
```

### 5. Combined Emergency Recommendation

```http
POST /agents/emergency/recommend
```

Request:

```json
{
  "incident_location": "E",
  "required_capabilities": ["ALS"]
}
```

The combined endpoint returns ambulance candidates, hospital candidates, and a coordinator status indicating that further decision-making is required.

No actual dispatch is performed.

### 6. Coordinator Decision (trained model)

`POST /agents/coordinator/decide` - one-shot decision. Give a map node **or** GPS position, plus casualties (or a Model 2 result):

```json
{"latitude": 28.687149, "longitude": 77.214207,
 "severe_patients": 1, "non_severe_patients": 2,
 "fire_reported": false, "traffic_level": 0.3}
```

### 7. Incidents (several at once) and event-driven replanning

All open incidents share one world: the same ambulances, hospitals and roads. No ambulance or bed is promised twice. If an incident still lacks ambulances, units may be moved from a strictly lower-priority incident (conservative policy; reported and flagged for human review).

- `POST /agents/coordinator/incidents` - open an incident, get the initial plan (same body as above, optional `incident_id`). Response also lists `reallocations` and `other_incidents` that changed.
- `GET /agents/coordinator/incidents` - all incidents with headline plans.
- `POST /agents/coordinator/incidents/{id}/events` - report a change, get this incident's updated plan (plus `other_incidents`, `reallocations`).
- `POST /agents/coordinator/events` - report a change to the shared world (no incident addressed). Only affected incidents replan.
- `POST /agents/coordinator/incidents/{id}/close` - finish an incident; its ambulances and beds are released and waiting incidents replan.
- `GET /agents/coordinator/incidents/{id}` - current plan, blocked roads, replan history.
- `GET /agents/coordinator/incidents/{id}/audit` - the exact plans returned at the time.
- `GET /agents/coordinator/operations` - who holds which ambulances/beds, blocked roads, database status and any replay warnings.

Event types: `ambulance_unavailable`, `ambulance_available`, `road_blocked`, `road_cleared`, `hospital_full`, `hospital_capacity_changed` (world events) and `casualties_increased`, `fire_detected` (incident events).

**Persistence:** incidents are stored in a SQLite event log (default `data/rescue_ai.sqlite`, override with the `RESCUE_AI_DB` environment variable) and are rebuilt on startup, so they survive restarts. Several server processes can share one database file. See `COORDINATOR.md` for details and limits.

---

## 🧪 Testing

The project uses Pytest for automated testing.

Run all tests:

```bash
python -m pytest tests -v
```

Current local testing results:

**191 tests passed successfully** (13 original + 178 for the coordinator, replanning, multi-incident operations, persistence, the report pipeline, the API and the Streamlit app).

The tests cover:

- Fastest route calculation.
- Invalid intersection handling.
- Ambulance availability filtering.
- Ambulance capability filtering.
- Ambulance ETA ranking.
- Hospital capacity filtering.
- Hospital capability filtering.
- Hospital ETA ranking.
- API health check.
- Route API.
- Ambulance search API.
- Hospital search API.
- Combined emergency recommendation API.
- Coordinator: optimizer rules, safety guard, fallback, model save/load, feasibility.
- GPS-to-map-node mapping and out-of-area rejection.
- Replanning: dependency table, ambulance failure, hospital full, road blocked, casualty increase, fire.
- Coordinator and incident API endpoints, including error cases.
- Streamlit app (headless): form, dispatcher view, replanning controls, several incidents, outside-map handling, demo reset.
- Search-radius expansion, patient splitting, multi-incident contention and reallocation (including a randomized invariant stress test), and SQLite persistence (restart, concurrent OS processes, rollback, fingerprint warnings).

---

## 🔮 Future Scope

The following are planned improvements and are not yet implemented in the current prototype:

- Integration with real-world OpenStreetMap road-network data.
- Live ambulance GPS tracking.
- Integration with real ambulance availability databases.
- Integration with hospital information systems.
- Real-time hospital bed and emergency department capacity updates.
- Re-training the coordinator against split-hospital plans and multi-incident contention (they are handled by rules after the learned decision).
- Snapshots for the event log (replay time grows with its length) and a database suited to multi-machine deployment.
- Taking beds from lower-priority incidents (only ambulances can be reallocated today).
- Interactive emergency response map dashboard.
- Deployment and production infrastructure.

---

## ⚠️ Limitations and Safety Disclaimer

RESCUE-AI is currently a research and educational prototype.

- Road-network data is synthetic.
- Ambulance and hospital records are fictional.
- Travel times are predefined estimates.
- Hospital capacity is represented by sample data.
- No real emergency services are connected.
- No live GPS tracking or actual dispatch functionality is implemented.
- Recommendations have not been validated for clinical or operational use.

The system must not be used to make real emergency dispatch or medical decisions.

---

## 👥 Team and Collaboration

**Project:** RESCUE-AI – Emergency Response Coordination System

**GitHub Repository:**  
https://github.com/Techie-calster/RESCUE-AI

The project is developed collaboratively using Git and GitHub.

---

## 📄 License

Add the license selected by the project team before distributing the project publicly.

---

**RESCUE-AI – Towards Smarter Emergency Response Coordination.**