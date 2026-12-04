"""Fitted preprocessing for the airline satisfaction network."""
import numpy as np
from sklearn.preprocessing import StandardScaler
from .preprocessing import rating_cols, numeric_cols, create_engineered_features


class AirlinePreprocessor:
    scales = numeric_cols + ["Total_Delay", "Delay_Difference", "Mean_Rating"]
    mappings = {"Gender": {"Male": 1, "Female": 0},
                "Customer Type": {"Loyal Customer": 1, "disloyal Customer": 0},
                "Type of Travel": {"Business travel": 1, "Personal Travel": 0},
                "Class": {"Eco": 0, "Eco Plus": 1, "Business": 2}}

    def fit(self, frame):
        self.columns = [c for c in frame if c not in ("id", "satisfaction") and not c.startswith("Unnamed:")]
        self.arrival = frame["Arrival Delay in Minutes"].median()
        ratings = frame[rating_cols].replace(0, np.nan)
        self.medians = ratings.median()
        features = self._features(frame)
        self.feature_names = list(features)
        self.scaler = StandardScaler().fit(features[self.scales])
        return self

    def _features(self, frame):
        x = frame[self.columns].copy()
        for col, mapping in self.mappings.items():
            x[col] = x[col].map(mapping).fillna(-1)
        x["Arrival Delay in Minutes"] = x["Arrival Delay in Minutes"].fillna(self.arrival)
        for col in rating_cols:
            x[col + "_not_rated"] = x[col].eq(0).astype(int)
            x[col] = x[col].replace(0, np.nan).fillna(self.medians[col])
        return create_engineered_features(x)

    def transform(self, frame):
        x = self._features(frame).astype("float32")
        x[self.scales] = self.scaler.transform(x[self.scales])
        values = np.ascontiguousarray(x[self.feature_names], dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Unexpected non-finite airline feature")
        return values
