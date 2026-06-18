import numpy as np
import pandas as pd
import logging
from typing import Tuple, List
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from dataclasses import dataclass, field

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class PoisonReport:
    total_samples: int
    num_anomalies: int
    anomaly_ratio: float
    anomaly_indices: List[int] = field(default_factory=list)
    model_type: str = ""
    is_poisoned: bool = False


class DatasetPoisonDetector:
    def __init__(self, contamination: float = 0.1, method: str = "isolation_forest"):
        if method not in ("isolation_forest", "one_class_svm"):
            raise ValueError(f"Unknown method: {method}. Use 'isolation_forest' or 'one_class_svm'.")
        self.contamination = contamination
        self.method = method
        self.scaler = StandardScaler()
        self._model = None

    def _build_model(self):
        if self.method == "isolation_forest":
            return IsolationForest(
                contamination=self.contamination,
                n_estimators=200,
                random_state=42,
                n_jobs=-1,
            )
        return OneClassSVM(kernel="rbf", gamma="scale", nu=self.contamination)

    def fit_detect(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if X.ndim != 2:
            raise ValueError(f"Expected 2D array, got {X.ndim}D array.")

        X_scaled = self.scaler.fit_transform(X)
        self._model = self._build_model()
        self._model.fit(X_scaled)
        predictions = self._model.predict(X_scaled)
        anomaly_indices = np.where(predictions == -1)[0]
        return predictions, anomaly_indices

    def detect_from_dataframe(self, df: pd.DataFrame, exclude_columns: List[str] | None = None) -> PoisonReport:
        exclude_columns = exclude_columns or []
        numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude_columns]

        if len(numeric_cols) == 0:
            raise ValueError("No numeric columns found for anomaly detection.")

        X = df[numeric_cols].values
        predictions, anomaly_indices = self.fit_detect(X)

        num_anomalies = len(anomaly_indices)
        total_samples = len(X)
        anomaly_ratio = num_anomalies / total_samples if total_samples > 0 else 0.0

        report = PoisonReport(
            total_samples=total_samples,
            num_anomalies=num_anomalies,
            anomaly_ratio=round(anomaly_ratio, 4),
            anomaly_indices=anomaly_indices.tolist(),
            model_type=self.method,
            is_poisoned=anomaly_ratio > self.contamination,
        )

        logger.info(
            "Scan complete: %d/%d anomalies detected (%.2f%%). Poisoned=%s",
            num_anomalies,
            total_samples,
            anomaly_ratio * 100,
            report.is_poisoned,
        )

        return report

    def detect_from_numpy(self, X: np.ndarray) -> PoisonReport:
        predictions, anomaly_indices = self.fit_detect(X)

        num_anomalies = len(anomaly_indices)
        total_samples = len(X)
        anomaly_ratio = num_anomalies / total_samples if total_samples > 0 else 0.0

        report = PoisonReport(
            total_samples=total_samples,
            num_anomalies=num_anomalies,
            anomaly_ratio=round(anomaly_ratio, 4),
            anomaly_indices=anomaly_indices.tolist(),
            model_type=self.method,
            is_poisoned=anomaly_ratio > self.contamination,
        )

        logger.info(
            "Scan complete: %d/%d anomalies detected (%.2f%%). Poisoned=%s",
            num_anomalies,
            total_samples,
            anomaly_ratio * 100,
            report.is_poisoned,
        )
        return report


def create_synthetic_poisoned_dataset(
    n_clean: int = 900,
    n_poisoned: int = 100,
    n_features: int = 4,
    poison_scale: float = 5.0,
    seed: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.RandomState(seed)
    clean = rng.randn(n_clean, n_features)
    poisoned = rng.randn(n_poisoned, n_features) * poison_scale + poison_scale
    X = np.vstack([clean, poisoned])
    labels = np.array([0] * n_clean + [1] * n_poisoned)
    columns = [f"feature_{i}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=columns)
    return df, labels


if __name__ == "__main__":
    df, true_labels = create_synthetic_poisoned_dataset()
    detector = DatasetPoisonDetector(contamination=0.1, method="isolation_forest")
    report = detector.detect_from_dataframe(df)

    print(f"\n{'='*50}")
    print(f"Total samples:  {report.total_samples}")
    print(f"Anomalies:      {report.num_anomalies}")
    print(f"Anomaly ratio:  {report.anomaly_ratio:.2%}")
    print(f"Poisoned flag:  {report.is_poisoned}")
    print(f"{'='*50}")

    true_positive = sum(1 for i in report.anomaly_indices if true_labels[i] == 1)
    print(f"True positives: {true_positive}/{sum(true_labels)}")
