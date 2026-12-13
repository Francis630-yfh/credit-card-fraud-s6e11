"""Published low-fraud regions as a transparent ranking postprocessor.

Zone definitions and refitting adapted from kabartay's zones.py, commit
7e7e6be6a4c9d82e51b32d3dbe2f73a0d1a6ce9b. The shapes and velocity
thresholds were originally discovered using all competition training labels.
Refitting merchant-risk edges does not remove that selection bias.

MIT License -- Copyright (c) 2026 Mukharbek Organokov
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np

SOURCE_URL = "https://github.com/kabartay/playground-series-s6e11/blob/7e7e6be6a4c9d82e51b32d3dbe2f73a0d1a6ce9b/src/zones.py"
ZERO_FLAGS = ("cvv_retry_count", "prior_disputes", "is_new_merchant",
              "is_foreign_transaction", "used_vpn", "ip_country_mismatch",
              "billing_shipping_mismatch", "is_ai_generated_scam_attempt")


@dataclass(frozen=True)
class Zone:
    name: str
    published: float
    strict: bool
    velocity: float | None = None
    flags_clear: bool = False

    def base(self, frame):
        mask = np.ones(len(frame), dtype=bool)
        if self.velocity is not None:
            mask &= frame.velocity_score.to_numpy() <= self.velocity
        if self.flags_clear:
            for col in ZERO_FLAGS:
                mask &= frame[col].to_numpy() == 0
        return mask


ZONES = (Zone("zone1", 13.1, True), Zone("zone2", 20.0, False, 4.1),
         Zone("zone3", 33.8, False, 4.1, True),
         Zone("zone4", 25.0, False, 6.0, True))

# Declared before evaluating this round's OOF. No candidate/weight search.
CANDIDATES = (
    {"name": "zone1_refit", "zones": [0], "risk_margin": 0.0, "factor": 1e-6},
    {"name": "zones4_refit", "zones": [0, 1, 2, 3], "risk_margin": 0.0, "factor": 1e-6},
    {"name": "zones4_conservative", "zones": [0, 1, 2, 3], "risk_margin": 1.0, "factor": 1e-6},
)


def fit_zones(frame, y, indices=(0, 1, 2, 3), risk_margin=0.0):
    """Fit each risk edge on supplied training labels, capped at published edge.

    A positive margin shrinks the whole cap by a fixed risk-score amount;
    the conservative control uses one predeclared unit, never OOF-tuned.
    """
    y = np.asarray(y)
    if len(y) != len(frame) or risk_margin < 0:
        raise ValueError("Matching labels and a nonnegative margin required")
    risk = frame.merchant_risk_score.to_numpy(dtype=float)
    fitted = []
    for index in indices:
        zone = ZONES[index]
        base = zone.base(frame)
        positive = base & (y == 1)
        lowest = float(risk[positive].min()) if positive.any() else None
        hits_fraud = lowest is not None and lowest <= zone.published
        edge = (lowest if hits_fraud else zone.published) - risk_margin
        strict = True if hits_fraud else zone.strict
        inside = base & ((risk < edge) if strict else (risk <= edge))
        fitted.append({"zone": asdict(zone), "edge": edge, "strict": strict,
                       "risk_margin": risk_margin, "fit_rows": len(frame),
                       "fit_zone_rows": int(inside.sum()),
                       "fit_zone_frauds": int(y[inside].sum()),
                       "lowest_fraud_risk_inside_base": lowest})
    return fitted


def zone_mask(frame, fitted):
    risk = frame.merchant_risk_score.to_numpy(dtype=float)
    union = np.zeros(len(frame), dtype=bool)
    individual = {}
    for spec in fitted:
        zone = Zone(**spec["zone"])
        mask = zone.base(frame) & ((risk < spec["edge"]) if spec["strict"]
                                  else (risk <= spec["edge"]))
        individual[zone.name] = mask
        union |= mask
    return union, individual


def apply_zones(prediction, mask, factor=1e-6):
    """Public test formula, preserving within-zone ordering and nonzero scores.

    Uses the same operation on OOF and test. Published OOF code instead ties
    all affected rows below the minimum; the caller reports that discrepancy.
    """
    result = np.asarray(prediction, dtype="float64").copy()
    mask = np.asarray(mask, dtype=bool)
    if result.shape != mask.shape or not 0 < factor < 1:
        raise ValueError("Matching prediction/mask and factor in (0, 1) required")
    if not np.isfinite(result).all() or not ((result > 0) & (result < 1)).all():
        raise ValueError("Finite probabilities strictly inside (0, 1) required")
    result[mask] *= factor
    if not np.isfinite(result).all() or not ((result > 0) & (result < 1)).all():
        raise ValueError("Probability underflow or invalid output")
    return result
