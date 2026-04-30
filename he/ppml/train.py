"""Plaintext logistic regression training on breast_cancer dataset."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class LogisticClassifier:
    weights: np.ndarray   # shape (n_features,)
    bias: float
    scaler: StandardScaler
    train_accuracy: float
    test_accuracy: float

    @classmethod
    def train(
        cls,
        test_size: float = 0.2,
        random_state: int = 42,
        max_iter: int = 200,
    ) -> "LogisticClassifier":
        """Train on breast_cancer, return classifier with weights/bias/scaler."""
        X, y = load_breast_cancer(return_X_y=True)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        lr = LogisticRegression(max_iter=max_iter, random_state=random_state)
        lr.fit(X_train_s, y_train)

        weights = lr.coef_[0]  # shape (30,)
        bias = float(lr.intercept_[0])
        train_acc = lr.score(X_train_s, y_train)
        test_acc = lr.score(X_test_s, y_test)

        return cls(
            weights=weights,
            bias=bias,
            scaler=scaler,
            train_accuracy=train_acc,
            test_accuracy=test_acc,
        )

    def predict_plaintext(self, x: np.ndarray) -> int:
        """Predict label in plaintext (reference for comparison)."""
        x_s = self.scaler.transform(x.reshape(1, -1))[0]
        score = float(np.dot(self.weights, x_s) + self.bias)
        return 1 if score > 0 else 0
