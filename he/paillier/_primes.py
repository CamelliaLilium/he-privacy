"""Large prime generation via Miller-Rabin primality test."""
import random
import gmpy2
from gmpy2 import mpz


def is_prime(n: mpz, rounds: int = 20) -> bool:
    """Miller-Rabin primality test.

    Args:
        n: Candidate integer to test.
        rounds: Number of witness rounds; 20 is sufficient for cryptographic use.

    Returns:
        True if n is probably prime, False if definitely composite.
    """
    if n < 2:
        return False
    if n == 2 or n == 3:
        return True
    if n % 2 == 0:
        return False

    # Write n-1 as 2^r * d with d odd
    r, d = 0, n - 1
    while d % 2 == 0:
        r += 1
        d //= 2

    n_int = int(n)
    for _ in range(rounds):
        a = mpz(random.randint(2, n_int - 2))
        x = gmpy2.powmod(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(r - 1):
            x = gmpy2.powmod(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def generate_prime(bits: int) -> mpz:
    """Generate a random prime of exactly `bits` bits.

    Args:
        bits: Bit length of the prime to generate.

    Returns:
        A probable prime p with 2^(bits-1) <= p < 2^bits.
    """
    while True:
        # Ensure high bit and low bit are set (odd, correct bit length)
        candidate = mpz(random.getrandbits(bits) | (1 << (bits - 1)) | 1)
        if is_prime(candidate):
            return candidate
