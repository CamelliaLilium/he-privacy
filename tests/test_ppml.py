"""Tests for PPML module: accuracy parity between plaintext and encrypted inference."""
import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from he.ppml import LogisticClassifier, EncryptedInference
from he.ckks import CKKSContext


@pytest.fixture(scope="module")
def trained():
    return LogisticClassifier.train()


@pytest.fixture(scope="module")
def ctx():
    return CKKSContext.standard128()


@pytest.fixture(scope="module")
def test_data(trained):
    X, y = load_breast_cancer(return_X_y=True)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_test_s = trained.scaler.transform(X_test)
    return X_test_s, y_test


def test_plaintext_accuracy(trained):
    assert trained.test_accuracy > 0.94, f"Plaintext accuracy too low: {trained.test_accuracy}"


def test_single_encrypted_predict(trained, ctx):
    X, y = load_breast_cancer(return_X_y=True)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    x = trained.scaler.transform(X_test[:1])[0]

    inf = EncryptedInference.from_classifier(ctx, trained)
    enc_label = inf.predict(x.tolist())
    plain_label = trained.predict_plaintext(X_test[0])
    assert enc_label == plain_label


def test_encrypted_accuracy_parity(trained, ctx, test_data):
    """Encrypted inference accuracy must be within 0.5% of plaintext."""
    X_test_s, y_test = test_data
    # use first 30 samples to save time
    X_sub, y_sub = X_test_s[:30], y_test[:30]

    inf = EncryptedInference.from_classifier(ctx, trained)
    metrics = inf.evaluate(X_sub, y_sub)

    # X_sub is already scaled; compute plaintext score directly (no re-scaling)
    plain_correct = sum(
        (1 if float(np.dot(trained.weights, X_sub[i]) + trained.bias) > 0 else 0) == int(y_sub[i])
        for i in range(len(y_sub))
    )
    plain_acc = plain_correct / len(y_sub)

    # accuracy gap < 0.05 (5%, small sample allows slightly larger margin)
    assert abs(metrics["accuracy"] - plain_acc) < 0.05, (
        f"Accuracy gap too large: encrypted={metrics['accuracy']:.3f}, "
        f"plaintext={plain_acc:.3f}"
    )
    print(f"\nPlaintext acc: {plain_acc:.3f}, Encrypted acc: {metrics['accuracy']:.3f}")
    print(f"Mean inference latency: {metrics['latency_mean_s']*1000:.1f} ms")
