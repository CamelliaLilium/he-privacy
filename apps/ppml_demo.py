#!/usr/bin/env python3
"""Demo: privacy-preserving logistic regression inference (PPML).

Scenario:
  - Server holds a trained logistic regression model (weights + bias).
  - Client holds feature data (medical test results).
  - Client encrypts features, sends ciphertext to server.
  - Server computes dot(w, enc_x) homomorphically — never sees plaintext.
  - Client decrypts the score and gets the prediction.
  - No plaintext features are ever exposed to the server.
"""
import time
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import track
from he.ppml import LogisticClassifier, EncryptedInference
from he.ckks import CKKSContext

console = Console()
N_DEMO_SAMPLES = 10


def run():
    console.rule("[bold blue]Privacy-Preserving ML Inference Demo (PPML)")
    console.print(Panel(
        "A medical diagnosis model is deployed on the server.\n"
        "Patients encrypt their test data locally.\n"
        "The server predicts malignancy [bold]without seeing any plaintext features[/bold].\n"
        "Dataset: Wisconsin Breast Cancer (30 features, binary classification)",
        title="Scenario"
    ))

    # Step 1: Train plaintext model
    console.print("\n[bold]Step 1 - Train Plaintext Model (Server)[/bold]")
    clf = LogisticClassifier.train()
    console.print(f"  Train accuracy : {clf.train_accuracy:.1%}")
    console.print(f"  Test accuracy  : {clf.test_accuracy:.1%}")
    console.print(f"  Model weights  : {clf.weights.shape[0]} features")

    # Step 2: Setup CKKS context
    console.print("\n[bold]Step 2 - Setup CKKS Encryption Context (Client)[/bold]")
    t0 = time.perf_counter()
    ctx = CKKSContext.standard128()
    console.print(
        f"  CKKS context ready in {(time.perf_counter()-t0)*1000:.0f} ms  "
        f"[dim](poly_degree=8192, 128-bit security)[/dim]"
    )

    # Step 3: Load test data
    X, y = load_breast_cancer(return_X_y=True)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_test_s = clf.scaler.transform(X_test)

    # Step 4: Encrypted inference on N_DEMO_SAMPLES
    console.print(f"\n[bold]Step 3 - Encrypted Inference on {N_DEMO_SAMPLES} Samples[/bold]")
    inf = EncryptedInference.from_classifier(ctx, clf)

    results_table = Table(title="Inference Results")
    results_table.add_column("#", style="dim")
    results_table.add_column("True Label", justify="center")
    results_table.add_column("Encrypted Pred", justify="center")
    results_table.add_column("Latency (ms)", justify="right")
    results_table.add_column("Match?", justify="center")

    for i in track(range(N_DEMO_SAMPLES), description="Encrypting and inferring..."):
        x = X_test_s[i]
        plain_label = int(y_test[i])
        label_str = "Benign (1)" if plain_label == 1 else "Malignant (0)"

        t0 = time.perf_counter()
        enc_pred = inf.predict(x.tolist())
        latency_ms = (time.perf_counter() - t0) * 1000

        pred_str = "Benign (1)" if enc_pred == 1 else "Malignant (0)"
        match_str = "YES" if enc_pred == plain_label else "NO"
        results_table.add_row(str(i), label_str, pred_str, f"{latency_ms:.1f}", match_str)

    console.print(results_table)

    # Step 5: Full evaluation
    console.print(f"\n[bold]Step 4 - Full Evaluation ({len(X_test_s)} samples)[/bold]")
    metrics = inf.evaluate(X_test_s, y_test)

    summary = Table(title="Evaluation Summary")
    summary.add_column("Metric", style="cyan bold")
    summary.add_column("Value", justify="right")
    summary.add_row("Plaintext accuracy", f"{clf.test_accuracy:.1%}")
    summary.add_row("Encrypted accuracy", f"{metrics['accuracy']:.1%}")
    summary.add_row(
        "Accuracy gap",
        f"{abs(metrics['accuracy'] - clf.test_accuracy):.1%}"
    )
    summary.add_row("Mean inference latency", f"{metrics['latency_mean_s']*1000:.1f} ms")
    summary.add_row("Total test samples", str(metrics["num_samples"]))
    console.print(summary)

    console.print(Panel(
        "Key Result: Encrypted inference matches plaintext accuracy.\n"
        "The server NEVER saw any patient data in plaintext.\n"
        "This is Privacy-Preserving Machine Learning (PPML) via Homomorphic Encryption.",
        title="Conclusion"
    ))


if __name__ == "__main__":
    run()
