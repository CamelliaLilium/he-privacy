"""Encrypted inference using CKKS homomorphic encryption."""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from he.ckks import CKKSContext, CKKSVector
from .train import LogisticClassifier


@dataclass
class EncryptedInference:
    ctx: CKKSContext
    weights: list[float]  # plaintext weights (server side)
    bias: float

    @classmethod
    def from_classifier(
        cls, ctx: CKKSContext, clf: LogisticClassifier
    ) -> "EncryptedInference":
        return cls(ctx=ctx, weights=clf.weights.tolist(), bias=clf.bias)

    def predict(self, x_scaled: list[float]) -> int:
        """Predict label for a single scaled feature vector.

        x_scaled must already be normalized (apply scaler before calling).
        The score dot(w, x) + b is computed homomorphically (dot part),
        then bias is added in plaintext after decryption.
        No sigmoid needed: label = 1 if score > 0 else 0.
        """
        enc_x = CKKSVector.encrypt(self.ctx, x_scaled)
        enc_dot = enc_x.dot(self.weights)
        dot_val = enc_dot.decrypt()[0]
        # dot_val = w·x (computed homomorphically); bias is plaintext
        score = dot_val + self.bias
        return 1 if score > 0 else 0

    def evaluate(
        self, X_test_scaled: np.ndarray, y_test: np.ndarray
    ) -> dict:
        """Evaluate encrypted inference on test set. Returns accuracy and timing."""
        correct = 0
        latencies = []
        for x, y_true in zip(X_test_scaled, y_test):
            t0 = time.perf_counter()
            pred = self.predict(x.tolist())
            latencies.append(time.perf_counter() - t0)
            if pred == int(y_true):
                correct += 1
        return {
            "accuracy": correct / len(y_test),
            "num_samples": len(y_test),
            "latency_mean_s": float(np.mean(latencies)),
            "latency_std_s": float(np.std(latencies)),
        }
