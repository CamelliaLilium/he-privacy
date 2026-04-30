"""Paillier key generation."""
from dataclasses import dataclass
import gmpy2
from gmpy2 import mpz
from ._primes import generate_prime


@dataclass(frozen=True)
class PaillierPublicKey:
    n: mpz
    n_sq: mpz  # n^2, pre-computed

    def encrypt(self, plaintext: int) -> "CipherText":
        """Encrypt a plaintext integer. Imported lazily to avoid circular import."""
        from .crypto import encrypt
        return encrypt(self, plaintext)


@dataclass(frozen=True)
class PaillierPrivateKey:
    lam: mpz   # lambda = lcm(p-1, q-1)
    mu: mpz    # mu = L(g^lambda mod n^2)^{-1} mod n
    n: mpz
    n_sq: mpz

    def decrypt(self, ct: "CipherText") -> int:
        """Decrypt a ciphertext. Imported lazily to avoid circular import."""
        from .crypto import decrypt
        return decrypt(self, ct)


@dataclass(frozen=True)
class PaillierKeyPair:
    public: PaillierPublicKey
    private: PaillierPrivateKey

    @classmethod
    def generate(cls, bits: int = 2048) -> "PaillierKeyPair":
        """Generate a Paillier key pair.

        Args:
            bits: Security parameter; total key size is bits bits (p and q are bits//2 each).

        Returns:
            A PaillierKeyPair containing matching public and private keys.
        """
        half = bits // 2

        # Generate two distinct primes of equal bit length
        p = generate_prime(half)
        q = generate_prime(half)
        while q == p:
            q = generate_prime(half)

        n = p * q
        n_sq = n * n

        # lambda = lcm(p-1, q-1) = (p-1)*(q-1) // gcd(p-1, q-1)
        p1, q1 = p - 1, q - 1
        lam = p1 * q1 // gmpy2.gcd(p1, q1)

        # g = n + 1 (simplified Paillier; g^m mod n^2 = 1 + m*n via binomial theorem)
        g = n + 1

        # L(x) = (x - 1) // n
        gl = gmpy2.powmod(g, lam, n_sq)
        l_gl = (gl - 1) // n

        # mu = L(g^lambda mod n^2)^{-1} mod n
        mu = gmpy2.invert(l_gl, n)

        pub = PaillierPublicKey(n=n, n_sq=n_sq)
        priv = PaillierPrivateKey(lam=lam, mu=mu, n=n, n_sq=n_sq)
        return cls(public=pub, private=priv)
