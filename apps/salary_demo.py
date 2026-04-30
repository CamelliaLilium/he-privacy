#!/usr/bin/env python3
"""Demo: privacy-preserving salary aggregation using Paillier PHE.

Scenario: 5 employees encrypt their salaries individually.
The aggregator computes the total homomorphically.
Individual salaries are never revealed to the aggregator.
"""
import random
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from he.paillier import PaillierKeyPair

console = Console()

EMPLOYEE_NAMES = ["Alice", "Bob", "Carol", "Dave", "Eve"]


def run():
    console.rule("[bold blue]Privacy-Preserving Salary Aggregation")
    console.print(Panel(
        "Each employee encrypts their own salary.\n"
        "The server computes the total [bold]without seeing any individual salary[/bold].",
        title="Scenario"
    ))

    console.print("\n[bold]Step 1: Key Generation[/bold]")
    kp = PaillierKeyPair.generate(bits=1024)
    console.print(f"  Public key n: {str(int(kp.public.n))[:40]}...")

    console.print("\n[bold]Step 2: Employee Salary Encryption[/bold]")
    salaries = [random.randint(8000, 30000) for _ in EMPLOYEE_NAMES]
    ciphertexts = [kp.public.encrypt(s) for s in salaries]

    table = Table(title="Encrypted Salaries (Server View)")
    table.add_column("Employee", style="cyan")
    table.add_column("Ciphertext (truncated)", style="dim")
    for name, ct in zip(EMPLOYEE_NAMES, ciphertexts):
        table.add_row(name, str(int(ct.value))[:50] + "...")
    console.print(table)

    console.print("\n[bold]Step 3: Homomorphic Aggregation (Server)[/bold]")
    total_ct = ciphertexts[0]
    for ct in ciphertexts[1:]:
        total_ct = total_ct + ct
    console.print("  Server computed Enc(sum) without decrypting individual salaries.")

    console.print("\n[bold]Step 4: Decryption[/bold]")
    total = kp.private.decrypt(total_ct)
    expected = sum(salaries)

    result_table = Table(title="Aggregation Result")
    result_table.add_column("", style="bold")
    result_table.add_column("Value")
    result_table.add_row("Decrypted Total", f"{total:,}")
    result_table.add_row("Ground Truth", f"{expected:,}")
    result_table.add_row(
        "Correct?",
        "[green]YES[/green]" if total == expected else "[red]NO[/red]"
    )
    console.print(result_table)

    console.print("\n[dim]Individual salaries are NEVER revealed to the aggregator.[/dim]")


if __name__ == "__main__":
    run()
