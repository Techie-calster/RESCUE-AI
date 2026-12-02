"""
Shared ledger of who holds what, so simultaneous incidents never double-book.

* Ambulances: each unit belongs to at most one incident at a time.
* Beds: each incident reserves the beds its plan allocates; other incidents see
  hospital capacity net of those reservations.

An incident always sees its OWN holdings as available (its plan stays stable);
it only loses sight of what other incidents hold.
"""

from __future__ import annotations

from typing import Iterable, Mapping


class ResourceLedger:
    def __init__(self) -> None:
        self._ambulance_owner: dict[str, str] = {}
        self._beds: dict[str, dict[str, int]] = {}      # hospital_id -> {incident_id: beds}

    # ---------------------------------------------------------------- queries
    def ambulances_held_by_others(self, incident_id: str) -> set[str]:
        return {a for a, owner in self._ambulance_owner.items() if owner != incident_id}

    def beds_held_by_others(self, incident_id: str) -> dict[str, int]:
        held: dict[str, int] = {}
        for hospital_id, owners in self._beds.items():
            n = sum(beds for owner, beds in owners.items() if owner != incident_id)
            if n:
                held[hospital_id] = n
        return held

    def owner_of(self, ambulance_id: str) -> str | None:
        return self._ambulance_owner.get(ambulance_id)

    def ambulances_of(self, incident_id: str) -> list[str]:
        return sorted(a for a, o in self._ambulance_owner.items() if o == incident_id)

    def beds_of(self, incident_id: str) -> dict[str, int]:
        return {h: owners[incident_id] for h, owners in self._beds.items()
                if incident_id in owners}

    # --------------------------------------------------------------- mutation
    def commit(self, incident_id: str, ambulance_ids: Iterable[str],
               beds: Mapping[str, int]) -> None:
        """Replace this incident's holdings with its latest plan."""
        self.release(incident_id)
        for amb in ambulance_ids:
            owner = self._ambulance_owner.get(amb)
            if owner not in (None, incident_id):
                raise ValueError(
                    f"Ambulance {amb} is already held by incident {owner}; "
                    "use transfer() to reassign it.")
            self._ambulance_owner[amb] = incident_id
        for hospital_id, n in beds.items():
            if n > 0:
                self._beds.setdefault(hospital_id, {})[incident_id] = int(n)

    def transfer(self, ambulance_ids: Iterable[str], to_incident: str) -> None:
        """Move units to another incident (priority-based reallocation)."""
        for amb in ambulance_ids:
            if amb not in self._ambulance_owner:
                raise ValueError(f"Ambulance {amb} is not held by any incident.")
            self._ambulance_owner[amb] = to_incident

    def release(self, incident_id: str) -> None:
        for amb in [a for a, o in self._ambulance_owner.items() if o == incident_id]:
            del self._ambulance_owner[amb]
        for hospital_id in list(self._beds):
            self._beds[hospital_id].pop(incident_id, None)
            if not self._beds[hospital_id]:
                del self._beds[hospital_id]

    # --------------------------------------------------------------- snapshot
    def snapshot(self) -> dict:
        return {
            "ambulances": dict(sorted(self._ambulance_owner.items())),
            "beds": {h: dict(sorted(o.items())) for h, o in sorted(self._beds.items())},
        }
