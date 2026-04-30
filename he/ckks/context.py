"""CKKS context factory with preset security parameters."""
from dataclasses import dataclass
import tenseal as ts


@dataclass(frozen=True)
class CKKSContext:
    _ctx: object  # tenseal.Context, not exposed externally

    @classmethod
    def standard128(cls) -> "CKKSContext":
        """128-bit security level (HomomorphicEncryption.org standard).

        poly_modulus_degree=8192 -> 128-bit security with coeff_mod total ~218 bits.
        Multiplicative depth: 2 (sufficient for dot product in PPML).
        """
        ctx = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=8192,
            coeff_mod_bit_sizes=[60, 40, 40, 60],
        )
        ctx.generate_galois_keys()
        ctx.global_scale = 2**40
        return cls(_ctx=ctx)

    @classmethod
    def standard192(cls) -> "CKKSContext":
        """192-bit security level (larger, slower).

        poly_modulus_degree=16384.
        """
        ctx = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=16384,
            coeff_mod_bit_sizes=[60, 40, 40, 40, 60],
        )
        ctx.generate_galois_keys()
        ctx.global_scale = 2**40
        return cls(_ctx=ctx)
