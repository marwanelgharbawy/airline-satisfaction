"""Load the trained airline satisfaction network for CPU inference."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

from .preprocessing import rating_cols

DEPARTURE_DELAY = "Departure Delay in Minutes"
ARRIVAL_DELAY = "Arrival Delay in Minutes"
FLIGHT_DISTANCE = "Flight Distance"
SERVICE_RATING = "Inflight service"
FALLBACK_COLUMNS = [FLIGHT_DISTANCE, DEPARTURE_DELAY, SERVICE_RATING]
RATING_COLUMNS = [*rating_cols, SERVICE_RATING]
SATISFIED_THRESHOLD = 0.5


class SatisfactionPredictor:
    def __init__(self, artifact_dir: Path):
        self.preprocessor = joblib.load(artifact_dir / "preprocessor.joblib")
        config = json.loads((artifact_dir / "best_config.json").read_text(encoding="utf-8"))

        layers = []
        previous_width = len(self.preprocessor.feature_names)
        for width in config["widths"]:
            layers.append(nn.Linear(previous_width, width))
            if config["bn"]:
                layers.append(nn.BatchNorm1d(width))
            layers.extend([nn.ReLU(), nn.Dropout(config["dropout"])])
            previous_width = width
        layers.append(nn.Linear(previous_width, 1))

        self.model = nn.Sequential(*layers).cpu()
        weights = torch.load(artifact_dir / "weights.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(weights)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, passengers: pd.DataFrame) -> np.ndarray:
        features = self.preprocessor.transform(passengers)
        logits = self.model(torch.from_numpy(features))
        return torch.sigmoid(logits).flatten().numpy()

    def predict_passenger(self, answers, training_medians):
        """Score one form submission and list the fields supplied by defaults."""
        row = {column: answers.get(column, np.nan) for column in self.preprocessor.columns}
        missing = [column for column, value in row.items() if pd.isna(value)]
        row.update(dict.fromkeys(missing, np.nan))
        unrated = [column for column in rating_cols if row[column] == 0]
        for column in FALLBACK_COLUMNS:
            if column in missing:
                row[column] = training_medians[column]

        probability = self.predict(pd.DataFrame([row], columns=self.preprocessor.columns))[0]
        used_medians = [
            column for column in missing
            if column in [*FALLBACK_COLUMNS, ARRIVAL_DELAY, *rating_cols]
        ]
        return float(probability), used_medians, unrated
