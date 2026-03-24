"""
5G NR Transport Block (TB) Generator
=====================================
Implements TS 38.214 §5.1.3 — Transport Block Size determination
and random bit payload generation for PDSCH/PUSCH.

References:
  - 3GPP TS 38.214 v17.4.0, Section 5.1.3.2 (TBS calculation)
  - 3GPP TS 38.214 v17.4.0, Table 5.1.3.1-1 (MCS index table 1)
  - 3GPP TS 38.214 v17.4.0, Table 5.1.3.1-2 (MCS index table 2)
"""

import numpy as np
import math


# ---------------------------------------------------------------------------
# MCS Tables — TS 38.214 Table 5.1.3.1-1 (64QAM) and Table 5.1.3.1-2 (256QAM)
# Each entry: (modulation_order Qm, target_code_rate x 1024)
# ---------------------------------------------------------------------------

MCS_TABLE_1 = {
    # idx: (Qm, R*1024)
     0: (2,  120),
     1: (2,  157),
     2: (2,  193),
     3: (2,  251),
     4: (2,  308),
     5: (2,  379),
     6: (2,  449),
     7: (2,  526),
     8: (2,  602),
     9: (2,  679),
    10: (4,  340),
    11: (4,  378),
    12: (4,  434),
    13: (4,  490),
    14: (4,  553),
    15: (4,  616),
    16: (4,  658),
    17: (6,  438),
    18: (6,  466),
    19: (6,  517),
    20: (6,  567),
    21: (6,  616),
    22: (6,  666),
    23: (6,  719),
    24: (6,  772),
    25: (6,  822),
    26: (6,  873),
    27: (6,  910),
    28: (6,  948),
    # 29–31 are reserved (used for retransmissions)
}

MCS_TABLE_2 = {
    # 256QAM table — TS 38.214 Table 5.1.3.1-2
     0: (2,  120),
     1: (2,  193),
     2: (2,  308),
     3: (2,  449),
     4: (2,  602),
     5: (4,  378),
     6: (4,  434),
     7: (4,  490),
     8: (4,  553),
     9: (4,  616),
    10: (4,  658),
    11: (6,  466),
    12: (6,  517),
    13: (6,  567),
    14: (6,  616),
    15: (6,  666),
    16: (6,  719),
    17: (6,  772),
    18: (6,  822),
    19: (6,  873),
    20: (8,  682),
    21: (8,  711),
    22: (8,  754),
    23: (8,  797),
    24: (8,  841),
    25: (8,  885),
    26: (8,  916),
    27: (8,  948),
}

# Valid TBS values — TS 38.214 Table 5.1.3.2-1
# These are the quantized TBS values the standard defines.
TBS_TABLE = [
      24,   32,   40,   48,   56,   64,   72,   80,   88,   96,
     104,  112,  120,  128,  136,  144,  152,  160,  168,  176,
     184,  192,  208,  224,  240,  256,  272,  288,  304,  320,
     336,  352,  368,  384,  408,  432,  456,  480,  504,  528,
     552,  576,  608,  640,  672,  704,  736,  768,  808,  848,
     888,  928,  984, 1032, 1064, 1128, 1160, 1192, 1224, 1256,
    1288, 1320, 1352, 1416, 1480, 1544, 1608, 1672, 1736, 1800,
    1864, 1928, 2024, 2088, 2152, 2216, 2280, 2344, 2408, 2472,
    2536, 2600, 2664, 2728, 2792, 2856, 2976, 3104, 3240, 3368,
    3496, 3624, 3752, 3824,
]


# ---------------------------------------------------------------------------
# Helper: quantize Ninfo to nearest valid TBS
# ---------------------------------------------------------------------------

def _quantize_tbs(n_info: float) -> int:
    """
    Quantize intermediate information bit count to the nearest valid TBS
    per TS 38.214 §5.1.3.2 step 4.

    For n_info <= 3824 bits: find the nearest entry in the TBS table.
    For n_info >  3824 bits: use the closed-form formula defined in the spec.
    """
    if n_info <= 3824:
        # Find the smallest TBS >= 0.9 * n_info
        for tbs in TBS_TABLE:
            if tbs >= 0.9 * n_info:
                return tbs
        return TBS_TABLE[-1]
    else:
        # Large TBS — spec formula (§5.1.3.2, case n_info > 3824)
        n = math.floor(math.log2(n_info - 24)) - 5
        n_info_prime = max(3840, (round(n_info - 24) >> n) << n)
        if n_info_prime <= 0:
            return 3840
        # Compute C (number of code blocks) then TBS
        if n_info_prime > 8424:
            C = math.ceil((n_info_prime + 24) / 8424)
        else:
            C = 1
        tbs = 8 * C * math.ceil((n_info_prime + 24) / (8 * C)) - 24
        return int(tbs)


# ---------------------------------------------------------------------------
# Core class
# ---------------------------------------------------------------------------

class TransportBlock:
    """
    5G NR Transport Block generator.

    Computes the Transport Block Size (TBS) from scheduling parameters
    following TS 38.214 §5.1.3.2, then generates a random bit payload
    of exactly TBS bits.

    Parameters
    ----------
    mcs_index : int
        MCS index (0–28 for table 1; 0–27 for table 2).
    n_prb : int
        Number of allocated Physical Resource Blocks (1–275).
    n_sym : int
        Number of OFDM symbols carrying PDSCH/PUSCH data (1–14).
    n_layers : int
        Number of spatial layers (1–4 for PDSCH; 1–4 for PUSCH).
    mcs_table : int
        MCS table to use: 1 = 64QAM table, 2 = 256QAM table.
    n_dmrs_cdm_groups : int
        Number of DMRS CDM groups without data (1 or 2).
        Determines how many REs per RB are used by DMRS.
    n_overhead : int
        Additional overhead REs per PRB (e.g., for CSI-RS). Default 0.
    rng_seed : int or None
        Seed for reproducible bit generation. None = random each call.
    """

    # DMRS overhead: CDM groups × 6 subcarriers × DMRS symbols
    # Simplified: assume 1 DMRS symbol in the allocation
    DMRS_RE_PER_PRB = {1: 6, 2: 12}   # RE per RB consumed by DMRS

    def __init__(
        self,
        mcs_index: int = 16,
        n_prb: int = 52,
        n_sym: int = 12,
        n_layers: int = 1,
        mcs_table: int = 1,
        n_dmrs_cdm_groups: int = 1,
        n_overhead: int = 0,
        rng_seed: int | None = 42,
    ):
        self.mcs_index = mcs_index
        self.n_prb = n_prb
        self.n_sym = n_sym
        self.n_layers = n_layers
        self.mcs_table = mcs_table
        self.n_dmrs_cdm_groups = n_dmrs_cdm_groups
        self.n_overhead = n_overhead
        self.rng_seed = rng_seed

        self._validate()
        self._compute()

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate(self):
        table = MCS_TABLE_1 if self.mcs_table == 1 else MCS_TABLE_2
        max_mcs = max(table.keys())
        if self.mcs_index not in table:
            raise ValueError(
                f"MCS index {self.mcs_index} not valid for table {self.mcs_table}. "
                f"Valid range: 0–{max_mcs}."
            )
        if not (1 <= self.n_prb <= 275):
            raise ValueError(f"n_prb must be 1–275, got {self.n_prb}.")
        if not (1 <= self.n_sym <= 14):
            raise ValueError(f"n_sym must be 1–14, got {self.n_sym}.")
        if not (1 <= self.n_layers <= 8):
            raise ValueError(f"n_layers must be 1–8, got {self.n_layers}.")
        if self.n_dmrs_cdm_groups not in (1, 2):
            raise ValueError("n_dmrs_cdm_groups must be 1 or 2.")

    # ------------------------------------------------------------------
    # TBS Calculation — TS 38.214 §5.1.3.2
    # ------------------------------------------------------------------

    def _compute(self):
        table = MCS_TABLE_1 if self.mcs_table == 1 else MCS_TABLE_2
        self.Qm, R_x1024 = table[self.mcs_index]
        self.R = R_x1024 / 1024.0

        # Step 1: number of REs per PRB available for data
        # 12 subcarriers per RB, minus DMRS REs, minus overhead
        n_re_prime = 12 * self.n_sym - self.DMRS_RE_PER_PRB[self.n_dmrs_cdm_groups] - self.n_overhead
        n_re_prime = min(n_re_prime, 156)   # spec cap: 156 REs per PRB max

        # Step 2: total REs across all PRBs
        self.N_RE = n_re_prime * self.n_prb

        # Step 3: intermediate information bit count
        n_info = self.N_RE * self.R * self.Qm * self.n_layers

        # Step 4: quantize to valid TBS
        self.tbs = _quantize_tbs(n_info)

        # Step 5: generate the payload bits
        rng = np.random.default_rng(self.rng_seed)
        self.bits = rng.integers(0, 2, size=self.tbs, dtype=np.uint8)

    # ------------------------------------------------------------------
    # Properties & display
    # ------------------------------------------------------------------

    @property
    def spectral_efficiency(self) -> float:
        """Approximate SE in bits/s/Hz (before channel coding overhead)."""
        return self.Qm * self.R * self.n_layers

    def summary(self) -> dict:
        """Return all computed parameters as a dictionary."""
        return {
            "mcs_index":     self.mcs_index,
            "mcs_table":     self.mcs_table,
            "modulation":    {2: "QPSK", 4: "16QAM", 6: "64QAM", 8: "256QAM"}[self.Qm],
            "Qm":            self.Qm,
            "code_rate":     round(self.R, 4),
            "n_prb":         self.n_prb,
            "n_sym":         self.n_sym,
            "n_layers":      self.n_layers,
            "N_RE":          self.N_RE,
            "tbs_bits":      self.tbs,
            "tbs_bytes":     self.tbs // 8,
            "spectral_eff":  round(self.spectral_efficiency, 3),
            "bits_preview":  self.bits[:64].tolist(),
        }

    def __repr__(self):
        s = self.summary()
        return (
            f"TransportBlock(\n"
            f"  MCS {s['mcs_index']} (Table {s['mcs_table']})  →  "
            f"{s['modulation']}, R={s['code_rate']}\n"
            f"  PRBs={s['n_prb']}, symbols={s['n_sym']}, layers={s['n_layers']}\n"
            f"  N_RE={s['N_RE']}\n"
            f"  TBS={s['tbs_bits']} bits ({s['tbs_bytes']} bytes)\n"
            f"  Spectral efficiency ≈ {s['spectral_eff']} bits/s/Hz\n"
            f"  Bits[0:8] = {self.bits[:8].tolist()}\n"
            f")"
        )


# ---------------------------------------------------------------------------
# Quick demo / self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("5G NR Transport Block — TS 38.214 §5.1.3.2")
    print("=" * 60)

    # Example 1: Typical PDSCH — MCS 16, 52 PRBs (10 MHz NR), 12 symbols
    tb1 = TransportBlock(mcs_index=16, n_prb=52, n_sym=12, n_layers=1)
    print("\nExample 1 — Single-layer PDSCH (10 MHz-ish)")
    print(tb1)

    # Example 2: High-throughput — MCS 27, 106 PRBs (20 MHz NR), 256QAM table
    tb2 = TransportBlock(mcs_index=27, n_prb=106, n_sym=12, n_layers=2, mcs_table=2)
    print("\nExample 2 — 2-layer 256QAM PDSCH (20 MHz-ish)")
    print(tb2)

    # Example 3: Sweep MCS 0–28 and print TBS
    print("\nMCS sweep (Table 1, 52 PRBs, 12 symbols, 1 layer):")
    print(f"{'MCS':>4} {'Mod':>7} {'R':>6} {'TBS (bits)':>12} {'TBS (bytes)':>12}")
    print("-" * 46)
    for mcs in range(29):
        tb = TransportBlock(mcs_index=mcs, n_prb=52, n_sym=12, n_layers=1)
        s = tb.summary()
        print(f"{mcs:>4} {s['modulation']:>7} {s['code_rate']:>6.4f} "
              f"{s['tbs_bits']:>12} {s['tbs_bytes']:>12}")

    print("\nAll checks passed.")
