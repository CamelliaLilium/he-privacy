"""CKKS encrypted vector operations."""
from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING
import tenseal as ts

if TYPE_CHECKING:
    from .context import CKKSContext


@dataclass
class CKKSVector:
    _vec: object  # tenseal.CKKSVector, not exposed externally

    @classmethod
    def encrypt(cls, ctx: "CKKSContext", data: list[float]) -> "CKKSVector":
        vec = ts.ckks_vector(ctx._ctx, data)
        return cls(_vec=vec)

    def decrypt(self) -> list[float]:
        result = self._vec.decrypt()
        # tenseal >= 0.3.14 returns list directly; older versions return ndarray
        if hasattr(result, "tolist"):
            return result.tolist()
        return list(result)

    def __add__(self, other: "CKKSVector") -> "CKKSVector":
        return CKKSVector(_vec=self._vec + other._vec)

    def __mul__(self, other: "CKKSVector") -> "CKKSVector":
        # element-wise multiply (requires multiplicative depth)
        return CKKSVector(_vec=self._vec * other._vec)

    def dot(self, plain: list[float]) -> "CKKSVector":
        """Dot product with a plaintext vector (most efficient for PPML)."""
        try:
            return CKKSVector(_vec=self._vec.dot(plain))
        except Exception:
            plain_tensor = ts.plain_tensor(plain)
            return CKKSVector(_vec=self._vec.dot(plain_tensor))

    def __len__(self) -> int:
        return len(self._vec)
