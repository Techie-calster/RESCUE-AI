"""
The trained decision model at the heart of the Coordinator Agent.

Three supervised models, all trained on (state -> optimizer decision) pairs:

    priority_clf  : incident features            -> LOW/MEDIUM/HIGH/CRITICAL
    ambulance_clf : ambulance candidate features -> P(selected by optimizer)
    hospital_clf  : hospital candidate features  -> P(chosen by optimizer)

Two model families are supported so the best can be chosen on validation data,
as the PDF proposes: "random_forest" and "gradient_boosting"
(scikit-learn's HistGradientBoosting - same idea as XGBoost, no extra install).
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from .features import (
    AMBULANCE_FEATURES, HOSPITAL_FEATURES, INCIDENT_FEATURES,
    ambulance_matrix, hospital_matrix, incident_vector,
)
from .optimizer import CostConfig, DEFAULT_COSTS, solve
from .schemas import IncidentState

FAMILIES = ("random_forest", "gradient_boosting")


def _make_classifier(family: str, seed: int):
    if family == "random_forest":
        return RandomForestClassifier(
            n_estimators=120, max_depth=14, min_samples_leaf=3,
            n_jobs=-1, random_state=seed,
        )
    if family == "gradient_boosting":
        return HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.1, random_state=seed,
        )
    raise ValueError(f"unknown model family {family!r}; choose from {FAMILIES}")


@dataclass
class TrainingSet:
    X_incident: np.ndarray
    y_priority: np.ndarray
    X_ambulance: np.ndarray
    y_ambulance: np.ndarray
    X_hospital: np.ndarray
    y_hospital: np.ndarray

    @classmethod
    def from_states(
        cls, states: Iterable[IncidentState], cfg: CostConfig = DEFAULT_COSTS
    ) -> "TrainingSet":
        Xi, yp, Xa, ya, Xh, yh = [], [], [], [], [], []
        for state in states:
            plan = solve(state, cfg)
            Xi.append(incident_vector(state))
            yp.append(plan.priority)

            ids, mat = ambulance_matrix(state)
            if len(ids):
                Xa.append(mat)
                ya.extend(int(i in plan.ambulance_ids) for i in ids)

            ids, mat = hospital_matrix(state)
            if len(ids):
                Xh.append(mat)
                yh.extend(int(i == plan.hospital_id) for i in ids)

        def stack(parts, width):
            return np.vstack(parts) if parts else np.empty((0, width))

        return cls(
            np.asarray(Xi, dtype=float), np.asarray(yp),
            stack(Xa, len(AMBULANCE_FEATURES)), np.asarray(ya, dtype=int),
            stack(Xh, len(HOSPITAL_FEATURES)), np.asarray(yh, dtype=int),
        )


@dataclass
class CoordinatorModel:
    priority_clf: Any
    ambulance_clf: Any
    hospital_clf: Any
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ training
    @classmethod
    def fit(
        cls, data: TrainingSet, family: str = "random_forest", seed: int = 0
    ) -> "CoordinatorModel":
        priority = _make_classifier(family, seed).fit(data.X_incident, data.y_priority)
        ambulance = _make_classifier(family, seed).fit(data.X_ambulance, data.y_ambulance)
        hospital = _make_classifier(family, seed).fit(data.X_hospital, data.y_hospital)
        meta = {
            "family": family,
            "seed": seed,
            "n_incidents": int(len(data.X_incident)),
            "trained_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "sklearn_version": sklearn.__version__,
            "feature_names": {
                "incident": INCIDENT_FEATURES,
                "ambulance": AMBULANCE_FEATURES,
                "hospital": HOSPITAL_FEATURES,
            },
        }
        return cls(priority, ambulance, hospital, meta)

    # ----------------------------------------------------------------- inference
    def predict_priority(self, state: IncidentState) -> tuple[str, float]:
        x = np.asarray([incident_vector(state)], dtype=float)
        proba = self.priority_clf.predict_proba(x)[0]
        k = int(np.argmax(proba))
        return str(self.priority_clf.classes_[k]), float(proba[k])

    @staticmethod
    def _positive_proba(clf, X: np.ndarray) -> np.ndarray:
        """P(class == 1), robust to a classifier that only ever saw one class."""
        proba = clf.predict_proba(X)
        classes = list(clf.classes_)
        if 1 not in classes:
            return np.zeros(len(X))
        return proba[:, classes.index(1)]

    def score_ambulances(self, state: IncidentState) -> dict[str, float]:
        ids, X = ambulance_matrix(state)
        if not ids:
            return {}
        return dict(zip(ids, map(float, self._positive_proba(self.ambulance_clf, X))))

    def score_hospitals(self, state: IncidentState) -> dict[str, float]:
        ids, X = hospital_matrix(state)
        if not ids:
            return {}
        return dict(zip(ids, map(float, self._positive_proba(self.hospital_clf, X))))

    # --------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        """Store plain scikit-learn objects + metadata (no project classes), so the
        file loads regardless of how the package is imported."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "format": 1,
                "priority_clf": self.priority_clf,
                "ambulance_clf": self.ambulance_clf,
                "hospital_clf": self.hospital_clf,
                "meta": self.meta,
            },
            path, compress=3,
        )

    @classmethod
    def load(cls, path: str | Path) -> "CoordinatorModel":
        payload = joblib.load(path)
        if not isinstance(payload, dict) or payload.get("format") != 1:
            raise TypeError(f"{path} is not a coordinator model file")
        model = cls(
            payload["priority_clf"], payload["ambulance_clf"],
            payload["hospital_clf"], payload["meta"],
        )
        trained_with = model.meta.get("sklearn_version")
        if trained_with and trained_with != sklearn.__version__:
            import warnings
            warnings.warn(
                f"Coordinator model was trained with scikit-learn {trained_with} "
                f"but {sklearn.__version__} is installed; retrain if loading misbehaves "
                "(python -m src.rescue_ai.coordinator.train).",
                RuntimeWarning, stacklevel=2,
            )
        return model
