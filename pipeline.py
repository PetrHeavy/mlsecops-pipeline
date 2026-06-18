import json
import time
import os
import tempfile
import pickle
import logging
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Any

import numpy as np
import pandas as pd
import torch
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from dataset_poison_detector import DatasetPoisonDetector, PoisonReport, create_synthetic_poisoned_dataset
from model_vulnerability_scanner import ModelVulnerabilityScanner, ScanResult, MaliciousPayload
from adversarial_tester import AdversarialTester, AdversarialReport, SimpleClassifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("pipeline")


class PipelineStage:
    PASS = "PASS"
    FAIL = "FAIL"
    WARNING = "WARNING"
    SKIP = "SKIP"


@dataclass
class StageResult:
    stage: str
    status: str
    message: str
    data: Optional[dict] = None
    duration_sec: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["data"] is None:
            del d["data"]
        return d


@dataclass
class PipelineReport:
    pipeline_name: str
    total_duration_sec: float
    overall_status: str
    stages: List[StageResult] = field(default_factory=list)
    summary: str = ""

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(asdict(self), indent=indent, ensure_ascii=False, default=str)

    def to_dict(self) -> dict:
        return asdict(self)


class MLSecOpsPipeline:
    def __init__(self, pipeline_name: str = "MLSecOps Pipeline v1.0"):
        self.pipeline_name = pipeline_name
        self.stages: List[StageResult] = []

    def _run_stage(self, name: str, func, *args, **kwargs) -> StageResult:
        logger.info("▸ Starting stage: %s", name)
        t0 = time.time()

        try:
            result = func(*args, **kwargs)
            duration = time.time() - t0
            result.duration_sec = round(duration, 3)
            self.stages.append(result)
            logger.info("  ✓ %s completed in %.2fs — %s", name, duration, result.status)
            return result
        except Exception as e:
            duration = time.time() - t0
            stage_result = StageResult(
                stage=name,
                status=PipelineStage.FAIL,
                message=f"Unhandled exception: {e}",
                duration_sec=round(duration, 3),
            )
            self.stages.append(stage_result)
            logger.error("  ✗ %s failed in %.2fs — %s", name, duration, e)
            return stage_result

    def stage_dataset_check(
        self,
        df: Optional[pd.DataFrame] = None,
        contamination: float = 0.1,
    ) -> StageResult:
        if df is None:
            df, _ = create_synthetic_poisoned_dataset()

        detector = DatasetPoisonDetector(contamination=contamination)
        report = detector.detect_from_dataframe(df)

        data = {
            "total_samples": report.total_samples,
            "num_anomalies": report.num_anomalies,
            "anomaly_ratio": report.anomaly_ratio,
            "is_poisoned": report.is_poisoned,
        }

        if report.is_poisoned:
            status = PipelineStage.WARNING
            message = f"Dataset potentially poisoned: {report.anomaly_ratio:.2%} anomalies detected."
        else:
            status = PipelineStage.PASS
            message = f"Dataset clean: {report.anomaly_ratio:.2%} anomalies (within tolerance)."

        return StageResult(stage="Dataset Poison Check", status=status, message=message, data=data)

    def stage_model_scan(self, malicious_model: bool = False) -> StageResult:
        model_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pkl")
        try:
            if malicious_model:
                payload = MaliciousPayload()
            else:
                payload = {"weights": [0.1, 0.2], "bias": 0.0}

            pickle.dump(payload, model_file)
            model_file.close()

            scanner = ModelVulnerabilityScanner()
            result = scanner.scan(model_file.name)

            data = {
                "file_path": result.file_path,
                "is_safe": result.is_safe,
                "total_vulnerabilities": result.total_vulnerabilities,
                "scanner": result.scanner,
                "vulnerabilities": [
                    {"severity": v.severity, "description": v.description, "library": v.library}
                    for v in result.vulnerabilities
                ],
            }

            if result.is_safe:
                status = PipelineStage.PASS
                message = "No vulnerabilities detected in model file."
            else:
                status = PipelineStage.FAIL
                message = f"ALERT: {result.total_vulnerabilities} vulnerabilities found!"

            return StageResult(stage="Model Vulnerability Scan", status=status, message=message, data=data)
        finally:
            if os.path.exists(model_file.name):
                os.unlink(model_file.name)

    def stage_adversarial_test(
        self,
        epsilon: float = 0.1,
        alert_threshold: float = 50.0,
    ) -> StageResult:
        data_iris = load_iris()
        X = data_iris.data.astype(np.float32)
        y = data_iris.target.astype(np.int64)

        scaler = StandardScaler()
        X = scaler.fit_transform(X).astype(np.float32)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )

        input_dim = X.shape[1]
        num_classes = len(np.unique(y))

        model = SimpleClassifier(input_dim, num_classes)
        tester = AdversarialTester(model, input_dim, num_classes)

        tester.train_model(X_train, y_train, epochs=30, batch_size=32)
        report = tester.test_robustness(X_test, y_test, epsilon=epsilon, alert_threshold=alert_threshold)

        data = {
            "clean_accuracy": report.clean_accuracy,
            "adversarial_accuracy": report.adversarial_accuracy,
            "accuracy_drop": report.accuracy_drop,
            "alert_triggered": report.alert_triggered,
            "threshold": report.threshold,
            "epsilon": report.epsilon,
            "attack_method": report.attack_method,
        }

        if report.alert_triggered:
            status = PipelineStage.FAIL
            message = f"ALERT: Accuracy {report.adversarial_accuracy:.2f}% < {alert_threshold}% threshold!"
        else:
            status = PipelineStage.PASS
            message = f"Adversarial robustness OK: {report.adversarial_accuracy:.2f}% accuracy (threshold: {alert_threshold}%)"

        return StageResult(stage="Adversarial Robustness Test", status=status, message=message, data=data)

    def run(
        self,
        dataset: Optional[pd.DataFrame] = None,
        contamination: float = 0.1,
        malicious_model: bool = False,
        adversarial_epsilon: float = 0.1,
        adversarial_threshold: float = 50.0,
    ) -> PipelineReport:
        t0 = time.time()
        logger.info("=" * 60)
        logger.info("Starting %s", self.pipeline_name)
        logger.info("=" * 60)

        self._run_stage("Dataset Poison Check", self.stage_dataset_check, dataset, contamination)
        self._run_stage("Model Vulnerability Scan", self.stage_model_scan, malicious_model)
        self._run_stage("Adversarial Robustness Test", self.stage_adversarial_test, adversarial_epsilon, adversarial_threshold)

        total_duration = time.time() - t0
        statuses = [s.status for s in self.stages]

        if PipelineStage.FAIL in statuses:
            overall = "FAIL — Pipeline halted. Security issues detected."
        elif PipelineStage.WARNING in statuses:
            overall = "WARNING — Pipeline completed with warnings."
        else:
            overall = "PASS — All security checks passed."

        report = PipelineReport(
            pipeline_name=self.pipeline_name,
            total_duration_sec=round(total_duration, 3),
            overall_status=overall,
            stages=self.stages,
            summary=overall,
        )

        logger.info("=" * 60)
        logger.info("Pipeline finished in %.2fs", total_duration)
        logger.info("Overall status: %s", overall)
        logger.info("=" * 60)

        return report


def run_pipeline(
    output_path: Optional[str] = None,
    malicious_model: bool = False,
) -> PipelineReport:
    pipeline = MLSecOpsPipeline()
    report = pipeline.run(
        contamination=0.1,
        malicious_model=malicious_model,
        adversarial_epsilon=0.1,
        adversarial_threshold=50.0,
    )

    json_report = report.to_json(indent=2)

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(json_report)
        logger.info("Report saved to: %s", output_path)

    print(json_report)
    return report


if __name__ == "__main__":
    run_pipeline(output_path="pipeline_report.json", malicious_model=False)
