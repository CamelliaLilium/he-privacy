"""Tests for the Paillier PHE module."""
import random
import pytest
from he.paillier import PaillierKeyPair


# Use bits=512 for fast tests; production uses 2048.

@pytest.fixture(scope="module")
def kp():
    return PaillierKeyPair.generate(bits=512)


def test_encrypt_decrypt(kp):
    for m in [0, 1, 100, 2**31 - 1]:
        ct = kp.public.encrypt(m)
        assert kp.private.decrypt(ct) == m


def test_homomorphic_add(kp):
    for _ in range(20):
        m1, m2 = random.randint(0, 10000), random.randint(0, 10000)
        ct_sum = kp.public.encrypt(m1) + kp.public.encrypt(m2)
        assert kp.private.decrypt(ct_sum) == m1 + m2


def test_scalar_mul(kp):
    for _ in range(20):
        m = random.randint(1, 10000)
        k = random.randint(2, 100)
        ct = kp.public.encrypt(m) * k
        assert kp.private.decrypt(ct) == m * k


def test_chained_add(kp):
    values = list(range(1, 11))  # 1..10, sum=55
    cts = [kp.public.encrypt(v) for v in values]
    total = cts[0]
    for ct in cts[1:]:
        total = total + ct
    assert kp.private.decrypt(total) == 55


def test_randomized_ciphertext(kp):
    # Same plaintext, two encryptions must produce different ciphertexts
    ct1 = kp.public.encrypt(42)
    ct2 = kp.public.encrypt(42)
    assert ct1.value != ct2.value
    assert kp.private.decrypt(ct1) == kp.private.decrypt(ct2) == 42
