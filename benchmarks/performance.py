#!/usr/bin/env python3
"""Performance benchmarks: latency and ciphertext size comparison."""
import time
import random
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
from rich.console import Console
from rich.table import Table
from he.paillier import PaillierKeyPair
from he.ckks import CKKSContext, CKKSVector

console = Console()
FIGURES_DIR = Path(__file__).parent.parent / "report" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def bench_paillier(bits_list: list = None, n: int = 30) -> list:
    if bits_list is None:
        bits_list = [512, 1024, 2048]
    results = []
    for bits in bits_list:
        console.print(f"  Benchmarking Paillier bits={bits}...")

        # keygen
        t0 = time.perf_counter()
        for _ in range(5):
            kp = PaillierKeyPair.generate(bits=bits)
        keygen_ms = (time.perf_counter() - t0) / 5 * 1000

        kp = PaillierKeyPair.generate(bits=bits)

        # encrypt
        t0 = time.perf_counter()
        cts = [kp.public.encrypt(random.randint(0, 10000)) for _ in range(n)]
        enc_ms = (time.perf_counter() - t0) / n * 1000

        # decrypt
        t0 = time.perf_counter()
        for ct in cts:
            kp.private.decrypt(ct)
        dec_ms = (time.perf_counter() - t0) / n * 1000

        # homomorphic add
        t0 = time.perf_counter()
        for i in range(0, n - 1, 2):
            _ = cts[i] + cts[i + 1]
        add_ms = (time.perf_counter() - t0) / (n // 2) * 1000

        # ciphertext size (bytes)
        ct_size = len(str(int(cts[0].value)).encode())  # approximate

        results.append({
            "scheme": f"Paillier-{bits}",
            "keygen_ms": keygen_ms,
            "enc_ms": enc_ms,
            "dec_ms": dec_ms,
            "add_ms": add_ms,
            "ct_size_bytes": ct_size,
        })
    return results


def bench_ckks(vec_sizes: list = None, n: int = 20) -> list:
    if vec_sizes is None:
        vec_sizes = [64, 256, 1024]
    ctx = CKKSContext.standard128()
    results = []
    for size in vec_sizes:
        console.print(f"  Benchmarking CKKS vec_size={size}...")
        data = [random.uniform(-1, 1) for _ in range(size)]
        weights = [random.uniform(-1, 1) for _ in range(size)]

        # encrypt
        t0 = time.perf_counter()
        encs = [CKKSVector.encrypt(ctx, data) for _ in range(n)]
        enc_ms = (time.perf_counter() - t0) / n * 1000

        # decrypt
        t0 = time.perf_counter()
        for enc in encs:
            enc.decrypt()
        dec_ms = (time.perf_counter() - t0) / n * 1000

        # add
        t0 = time.perf_counter()
        for i in range(0, n - 1, 2):
            _ = encs[i] + encs[i + 1]
        add_ms = (time.perf_counter() - t0) / (n // 2) * 1000

        # dot
        t0 = time.perf_counter()
        for enc in encs:
            enc.dot(weights)
        dot_ms = (time.perf_counter() - t0) / n * 1000

        results.append({
            "scheme": f"CKKS-{size}",
            "enc_ms": enc_ms,
            "dec_ms": dec_ms,
            "add_ms": add_ms,
            "dot_ms": dot_ms,
        })
    return results


def save_csv(results: list, name: str):
    path = FIGURES_DIR / f"{name}.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    console.print(f"  Saved {path}")


def plot_latency(paillier_results: list, ckks_results: list):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Paillier bar chart
    labels = [r["scheme"] for r in paillier_results]
    enc_vals = [r["enc_ms"] for r in paillier_results]
    dec_vals = [r["dec_ms"] for r in paillier_results]
    x = np.arange(len(labels))
    width = 0.3
    ax1.bar(x - width / 2, enc_vals, width, label="Encrypt", color="#4C72B0")
    ax1.bar(x + width / 2, dec_vals, width, label="Decrypt", color="#DD8452")
    ax1.set_xlabel("Paillier Key Size")
    ax1.set_ylabel("Latency (ms)")
    ax1.set_title("Paillier PHE Latency")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    # CKKS bar chart
    labels2 = [r["scheme"] for r in ckks_results]
    enc_vals2 = [r["enc_ms"] for r in ckks_results]
    dot_vals2 = [r.get("dot_ms", 0) for r in ckks_results]
    x2 = np.arange(len(labels2))
    ax2.bar(x2 - width / 2, enc_vals2, width, label="Encrypt", color="#4C72B0")
    ax2.bar(x2 + width / 2, dot_vals2, width, label="Dot Product", color="#55A868")
    ax2.set_xlabel("CKKS Vector Size")
    ax2.set_ylabel("Latency (ms)")
    ax2.set_title("CKKS FHE Latency")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels2)
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = FIGURES_DIR / "benchmark.pdf"
    plt.savefig(out, format="pdf", bbox_inches="tight")
    plt.savefig(str(out).replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    console.print(f"  Saved benchmark charts to {FIGURES_DIR}")


if __name__ == "__main__":
    console.rule("[bold blue]Performance Benchmark")

    console.print("\n[bold]Paillier PHE[/bold]")
    p_results = bench_paillier()
    save_csv(p_results, "paillier_bench")

    console.print("\n[bold]CKKS FHE[/bold]")
    c_results = bench_ckks()
    save_csv(c_results, "ckks_bench")

    console.print("\n[bold]Generating charts...[/bold]")
    plot_latency(p_results, c_results)

    # Print summary table
    table = Table(title="Benchmark Summary")
    table.add_column("Scheme", style="cyan")
    table.add_column("Encrypt (ms)")
    table.add_column("Decrypt (ms)")
    table.add_column("Op (ms)")
    for r in p_results:
        table.add_row(r["scheme"], f"{r['enc_ms']:.2f}", f"{r['dec_ms']:.2f}", f"{r['add_ms']:.2f} (add)")
    for r in c_results:
        table.add_row(r["scheme"], f"{r['enc_ms']:.2f}", f"{r['dec_ms']:.2f}", f"{r.get('dot_ms', 0):.2f} (dot)")
    console.print(table)
