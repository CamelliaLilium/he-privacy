#!/usr/bin/env python3
"""Correctness verification: compare plaintext vs homomorphic results."""
import random
import numpy as np
from rich.console import Console
from rich.table import Table
from he.paillier import PaillierKeyPair
from he.ckks import CKKSContext, CKKSVector

console = Console()


def verify_paillier(n_trials: int = 100) -> bool:
    console.print("[bold]Paillier PHE Correctness[/bold]")
    kp = PaillierKeyPair.generate(bits=512)  # 512 for speed in verification

    passed = 0
    for _ in range(n_trials):
        m1 = random.randint(0, 10_000)
        m2 = random.randint(0, 10_000)
        k = random.randint(2, 50)

        # Homomorphic add
        ct_sum = kp.public.encrypt(m1) + kp.public.encrypt(m2)
        assert kp.private.decrypt(ct_sum) == m1 + m2

        # Scalar mul
        ct_mul = kp.public.encrypt(m1) * k
        assert kp.private.decrypt(ct_mul) == m1 * k

        passed += 1

    console.print(f"  [green]PASS Paillier: {passed}/{n_trials} passed[/green]")
    return True


def verify_ckks(n_trials: int = 50) -> bool:
    console.print("[bold]CKKS Correctness[/bold]")
    ctx = CKKSContext.standard128()

    passed_add = 0
    passed_dot = 0

    for _ in range(n_trials):
        size = random.randint(4, 16)
        a = [random.uniform(-5, 5) for _ in range(size)]
        b = [random.uniform(-5, 5) for _ in range(size)]
        w = [random.uniform(-1, 1) for _ in range(size)]

        # Homomorphic add
        result_add = (CKKSVector.encrypt(ctx, a) + CKKSVector.encrypt(ctx, b)).decrypt()
        expected_add = [a[i] + b[i] for i in range(size)]
        np.testing.assert_allclose(result_add[:size], expected_add, atol=1e-2)
        passed_add += 1

        # Dot product
        result_dot = CKKSVector.encrypt(ctx, a).dot(w).decrypt()
        expected_dot = sum(a[i] * w[i] for i in range(size))
        np.testing.assert_allclose(result_dot[0], expected_dot, atol=1e-1)
        passed_dot += 1

    console.print(f"  [green]PASS CKKS add: {passed_add}/{n_trials} passed[/green]")
    console.print(f"  [green]PASS CKKS dot: {passed_dot}/{n_trials} passed[/green]")
    return True


if __name__ == "__main__":
    console.rule("[bold blue]Correctness Verification")
    ok_p = verify_paillier()
    ok_c = verify_ckks()
    if ok_p and ok_c:
        console.print("\n[bold green]All checks passed![/bold green]")
    else:
        console.print("\n[bold red]Some checks failed![/bold red]")
        raise SystemExit(1)
