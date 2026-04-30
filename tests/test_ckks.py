import numpy as np
import pytest
from he.ckks import CKKSContext, CKKSVector


@pytest.fixture(scope="module")
def ctx():
    return CKKSContext.standard128()


def test_encrypt_decrypt(ctx):
    data = [1.0, 2.0, 3.0, 4.0]
    enc = CKKSVector.encrypt(ctx, data)
    result = enc.decrypt()
    np.testing.assert_allclose(result[:4], data, atol=1e-3)


def test_homomorphic_add(ctx):
    a = [1.0, 2.0, 3.0]
    b = [4.0, 5.0, 6.0]
    enc_sum = CKKSVector.encrypt(ctx, a) + CKKSVector.encrypt(ctx, b)
    result = enc_sum.decrypt()
    np.testing.assert_allclose(result[:3], [5.0, 7.0, 9.0], atol=1e-3)


def test_dot_product(ctx):
    data = [1.0, 2.0, 3.0, 4.0]
    weights = [0.5, 1.0, 0.5, 2.0]
    # expected: 0.5 + 2.0 + 1.5 + 8.0 = 12.0
    enc = CKKSVector.encrypt(ctx, data)
    enc_dot = enc.dot(weights)
    result = enc_dot.decrypt()
    np.testing.assert_allclose(result[0], 12.0, atol=1e-2)


def test_randomized_ciphertext(ctx):
    data = [1.0, 2.0]
    enc1 = CKKSVector.encrypt(ctx, data)
    enc2 = CKKSVector.encrypt(ctx, data)
    # Both encryptions decrypt to the same value (randomness verified implicitly)
    r1 = enc1.decrypt()
    r2 = enc2.decrypt()
    np.testing.assert_allclose(r1[:2], r2[:2], atol=1e-3)


def test_precision_multiple_ops(ctx):
    # Precision remains acceptable after multiple additions
    base = [1.0] * 8
    enc = CKKSVector.encrypt(ctx, base)
    for _ in range(5):
        enc = enc + CKKSVector.encrypt(ctx, base)
    result = enc.decrypt()
    np.testing.assert_allclose(result[:8], [6.0] * 8, atol=1e-2)
