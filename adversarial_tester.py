import numpy as np
import logging
from dataclasses import dataclass, field
from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class SimpleClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            return torch.argmax(logits, dim=1)


@dataclass
class AdversarialReport:
    clean_accuracy: float
    adversarial_accuracy: float
    accuracy_drop: float
    alert_triggered: bool
    threshold: float
    num_test_samples: int
    num_adversarial_samples: int
    epsilon: float
    attack_method: str
    details: str = ""


class AdversarialTester:
    def __init__(
        self,
        model: nn.Module,
        input_dim: int,
        num_classes: int,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.input_dim = input_dim
        self.num_classes = num_classes

    @staticmethod
    def fgsm_attack(
        model: nn.Module,
        x: torch.Tensor,
        y: torch.Tensor,
        epsilon: float,
        device: str = "cpu",
    ) -> torch.Tensor:
        model.eval()
        x_adv = x.clone().detach().to(device).requires_grad_(True)
        y_target = y.clone().detach().to(device)

        logits = model(x_adv)
        loss = nn.CrossEntropyLoss()(logits, y_target)
        model.zero_grad()
        loss.backward()

        with torch.no_grad():
            x_adv = x_adv + epsilon * x_adv.grad.sign()
            x_adv = torch.clamp(x_adv, x.min().item(), x.max().item())

        return x_adv.detach()

    def train_model(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 50,
        batch_size: int = 32,
        lr: float = 0.001,
    ) -> None:
        X_tensor = torch.FloatTensor(X_train).to(self.device)
        y_tensor = torch.LongTensor(y_train).to(self.device)

        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.model.train()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            total_loss = 0.0
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                logits = self.model(batch_X)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            if (epoch + 1) % 10 == 0:
                avg_loss = total_loss / len(loader)
                logger.info("Epoch %d/%d — Loss: %.4f", epoch + 1, epochs, avg_loss)

    def test_robustness(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        epsilon: float = 0.1,
        alert_threshold: float = 50.0,
    ) -> AdversarialReport:
        X_tensor = torch.FloatTensor(X_test).to(self.device)
        y_tensor = torch.LongTensor(y_test).to(self.device)

        self.model.eval()
        with torch.no_grad():
            clean_preds = self.model.predict(X_tensor)

        clean_acc = accuracy_score(y_test, clean_preds.cpu().numpy()) * 100
        logger.info("Clean accuracy: %.2f%%", clean_acc)

        X_adv = self.fgsm_attack(self.model, X_tensor, y_tensor, epsilon, self.device)

        with torch.no_grad():
            adv_preds = self.model.predict(X_adv)

        adv_acc = accuracy_score(y_test, adv_preds.cpu().numpy()) * 100
        accuracy_drop = clean_acc - adv_acc
        alert_triggered = adv_acc < alert_threshold

        report = AdversarialReport(
            clean_accuracy=round(clean_acc, 2),
            adversarial_accuracy=round(adv_acc, 2),
            accuracy_drop=round(accuracy_drop, 2),
            alert_triggered=alert_triggered,
            threshold=alert_threshold,
            num_test_samples=len(X_test),
            num_adversarial_samples=len(X_test),
            epsilon=epsilon,
            attack_method="FGSM",
            details=(
                f"ALERT: Accuracy dropped below {alert_threshold}% threshold!"
                if alert_triggered
                else "Model is robust enough for deployment."
            ),
        )

        logger.info("Adversarial accuracy: %.2f%% (drop: %.2f%%)", adv_acc, accuracy_drop)

        if alert_triggered:
            logger.warning("SECURITY ALERT: Accuracy %.2f%% < %.2f%% threshold!", adv_acc, alert_threshold)

        return report

    def evaluate_with_epsilon_sweep(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        epsilons: Tuple[float, ...] = (0.01, 0.05, 0.1, 0.15, 0.2),
        alert_threshold: float = 50.0,
    ) -> list:
        results = []
        for eps in epsilons:
            report = self.test_robustness(X_test, y_test, epsilon=eps, alert_threshold=alert_threshold)
            results.append(report)
            print(f"  ε={eps:.2f} | Clean={report.clean_accuracy:.1f}% | "
                  f"Adv={report.adversarial_accuracy:.1f}% | Drop={report.accuracy_drop:.1f}% | "
                  f"Alert={'YES' if report.alert_triggered else 'no'}")
        return results


def load_iris_dataset() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    data = load_iris()
    X = data.data.astype(np.float32)
    y = data.target.astype(np.int64)

    scaler = StandardScaler()
    X = scaler.fit_transform(X).astype(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    return X_train, X_test, y_train, y_test, X.shape[1], len(np.unique(y))


def run_full_adversarial_test() -> AdversarialReport:
    X_train, X_test, y_train, y_test, input_dim, num_classes = load_iris_dataset()

    model = SimpleClassifier(input_dim, num_classes)
    tester = AdversarialTester(model, input_dim, num_classes)

    print("=" * 60)
    print("Training model on Iris dataset...")
    print("=" * 60)
    tester.train_model(X_train, y_train, epochs=50)

    print("\n" + "=" * 60)
    print("Running FGSM adversarial attack...")
    print("=" * 60)
    report = tester.test_robustness(X_test, y_test, epsilon=0.1, alert_threshold=50.0)

    print(f"\n{'='*60}")
    print(f"CLEAN ACCURACY:     {report.clean_accuracy:.2f}%")
    print(f"ADVERSARIAL ACC:    {report.adversarial_accuracy:.2f}%")
    print(f"ACCURACY DROP:      {report.accuracy_drop:.2f}%")
    print(f"ALERT TRIGGERED:    {report.alert_triggered}")
    print(f"DETAILS:            {report.details}")
    print(f"{'='*60}")

    print("\nEpsilon sweep:")
    tester.evaluate_with_epsilon_sweep(X_test, y_test)

    return report


if __name__ == "__main__":
    run_full_adversarial_test()
