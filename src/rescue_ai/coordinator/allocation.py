"""
Patient allocation across hospitals.

The learned coordinator picks ONE primary hospital. When that hospital does not
have enough free beds for every patient, the remainder must go elsewhere. This
step is deterministic (not learned):

  1. Severe patients are placed first: primary hospital, then the best other
     hospitals ranked by the same cost the optimizer uses (so trauma-capable and
     closer hospitals win).
  2. Non-severe patients fill what is left: primary hospital first (keep people
     together), then the nearest other hospitals, mildly avoiding trauma beds so
     they stay free for severe cases.
  3. Anyone who still has no bed is reported as `unplaced`, never silently dropped.

Bed counts come from the hospital candidates, which already exclude beds
reserved by other incidents.
"""

from __future__ import annotations

from .optimizer import DEFAULT_COSTS, CostConfig, hospital_cost
from .schemas import IncidentState


def allocate_patients(
    state: IncidentState,
    primary_id: str | None,
    cfg: CostConfig = DEFAULT_COSTS,
) -> tuple[list[dict], int]:
    """Return (allocation entries, unplaced patient count)."""
    severe = state.severe_patients
    non_severe = state.non_severe_patients
    if severe + non_severe == 0:
        non_severe = 1          # provisional single bed, same as patients_to_transport
    total = severe + non_severe

    hospitals = {h.hospital_id: h for h in state.feasible_hospitals()}
    if not hospitals or primary_id not in hospitals:
        return [], total

    beds = {hid: h.available_beds for hid, h in hospitals.items()}
    others = [h for hid, h in hospitals.items() if hid != primary_id]
    inflate = 1.0 + cfg.traffic_eta_inflation * state.traffic_level

    def severe_key(h):
        return (hospital_cost(state, h, cfg), h.hospital_id)

    def mild_key(h):
        penalty = cfg.trauma_bed_preservation_penalty if h.trauma else 0.0
        return (h.eta_minutes * inflate + penalty, h.hospital_id)

    placed: dict[str, list[int]] = {}

    def fill(count: int, order, idx: int) -> int:
        for h in order:
            if count == 0:
                break
            take = min(count, beds[h.hospital_id])
            if take:
                beds[h.hospital_id] -= take
                placed.setdefault(h.hospital_id, [0, 0])[idx] += take
                count -= take
        return count

    primary = hospitals[primary_id]
    left_severe = fill(severe, [primary] + sorted(others, key=severe_key), 0)
    left_mild = fill(non_severe, [primary] + sorted(others, key=mild_key), 1)

    entries = []
    for hid in sorted(placed, key=lambda i: (i != primary_id, -sum(placed[i]), i)):
        h = hospitals[hid]
        sev, mild = placed[hid]
        entries.append({
            "hospital_id": hid,
            "name": h.name,
            "trauma_capable": h.trauma,
            "eta_minutes": h.eta_minutes,
            "patients": sev + mild,
            "severe": sev,
            "non_severe": mild,
            "available_beds": h.available_beds,
        })
    return entries, left_severe + left_mild
