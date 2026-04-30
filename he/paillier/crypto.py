"""Paillier encryption/decryption and homomorphic operations."""
from dataclasses import dataclass
import random
import gmpy2
from gmpy2 import mpz
from .keys import PaillierPublicKey, PaillierPrivateKey


@dataclass
class CipherText:
    value: mpz
    pub: PaillierPublicKey

    def __add__(self, other: "CipherText") -> "CipherText":
        """Homomorphic addition: Enc(m1 + m2) = Enc(m1) * Enc(m2) mod n^2."""
        assert self.pub.n == other.pub.n, "Ciphertexts must share the same public key"
        return CipherText(
            value=gmpy2.mpz(self.value * other.value % self.pub.n_sq),
            pub=self.pub,
        )

    def __mul__(self, scalar: int) -> "CipherText":
        """Scalar multiplication: Enc(m * k) = Enc(m)^k mod n^2.

        Supports negative scalars via modular inverse of the ciphertext.
        """
        n_sq = self.pub.n_sq
        if scalar >= 0:
            new_val = gmpy2.powmod(self.value, mpz(scalar), n_sq)
        else:
            # Enc(-m) = modular inverse of Enc(m)
            inv = gmpy2.invert(self.value, n_sq)
            new_val = gmpy2.powmod(inv, mpz(-scalar), n_sq)
        return CipherText(value=gmpy2.mpz(new_val), pub=self.pub)

    def __rmul__(self, scalar: int) -> "CipherText":
        return self.__mul__(scalar)


def encrypt(pub: PaillierPublicKey, plaintext: int) -> CipherText:
    """Encrypt an integer plaintext with the given public key.

    Uses the g = n+1 simplification:
        g^m mod n^2 = (1 + n)^m mod n^2 = 1 + m*n  (first two terms of binomial)
    So: c = (1 + m*n) * r^n mod n^2

    Args:
        pub: Paillier public key.
        plaintext: Non-negative integer in [0, n).

    Returns:
        A CipherText wrapping the encrypted value.
    """
    m = mpz(plaintext)
    n, n_sq = pub.n, pub.n_sq

    # g^m mod n^2 using g=n+1 shortcut: (1 + n)^m mod n^2 = 1 + m*n
    gm = (1 + m * n) % n_sq

    # Choose random r in [2, n-1] with gcd(r, n) = 1
    while True:
        r = mpz(random.randint(2, int(n) - 1))
        if gmpy2.gcd(r, n) == 1:
            break

    rn = gmpy2.powmod(r, n, n_sq)
    c = gmpy2.mpz(gm * rn % n_sq)
    return CipherText(value=c, pub=pub)


def decrypt(priv: PaillierPrivateKey, ct: CipherText) -> int:
    """Decrypt a ciphertext with the given private key.

    m = L(c^lambda mod n^2) * mu mod n
    where L(x) = (x - 1) // n

    Args:
        priv: Paillier private key.
        ct: CipherText to decrypt.

    Returns:
        The decrypted integer plaintext.
    """
    n, n_sq = priv.n, priv.n_sq
    cl = gmpy2.powmod(ct.value, priv.lam, n_sq)
    l_cl = (cl - 1) // n
    m = gmpy2.mpz(l_cl * priv.mu % n)
    return int(m)
