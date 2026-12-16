# -*- coding: utf-8 -*-
"""
Validation-only probability calibration and alert threshold selection (calibration.py).

Fitted strictly on the validation fold (never touching the test split):
  1. Analytic prior-shift correction removing the 1:3 balanced mini-batch prior bias;
  2. Single-parameter MAP temperature scaling T in [0.55, 1.40];
  3. Fixed alert threshold selection balancing TSS and HSS under a POFD upper bound.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _logit(p: float) -> float:
    p_c = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return float(np.log(p_c / (1.0 - p_c)))


@dataclass
class ValCalibrator:
    """Validation-only prior-shift, temperature scaling, and threshold selector."""

    real_prior: float = 0.073
    batch_prior: float = 0.25
    prior_logit_shift: float = 0.0
    temperature: float = 1.0
    delta_b: float = 0.0
    val_threshold: float = 0.20
    val_best_tss: float = 0.0

    def fit_on_val(
        self,
        val_logits: np.ndarray,
        val_labels: np.ndarray,
        train_real_prior: float,
        batch_prior: float = 0.25,
    ) -> "ValCalibrator":
        """Fit prior-shift correction, temperature T, and alert threshold on validation outputs."""
        y = np.asarray(val_labels, dtype=np.float64).reshape(-1)
        z = np.asarray(val_logits, dtype=np.float64).reshape(-1)

        self.real_prior = float(np.clip(train_real_prior, 1e-4, 1.0 - 1e-4))
        self.batch_prior = float(np.clip(batch_prior, 1e-4, 1.0 - 1e-4))

        # 1. Analytic prior-shift correction
        self.prior_logit_shift = _logit(self.real_prior) - _logit(self.batch_prior)
        self.delta_b = 0.0

        # 2. Single-parameter MAP temperature scaling: z / T + prior_logit_shift
        if len(y) >= 10 and (0 < y.sum() < len(y)):
            def _val_nll_t(temp: float) -> float:
                t_c = max(temp, 0.05)
                scaled = z / t_c + self.prior_logit_shift
                loss = np.maximum(scaled, 0.0) - scaled * y + np.log1p(np.exp(-np.abs(scaled)))
                return float(np.mean(loss)) + 0.015 * float(np.log(t_c) ** 2)

            res = minimize_scalar(_val_nll_t, bounds=(0.55, 1.40), method="bounded")
            self.temperature = float(res.x) if res.success else 1.0
        else:
            self.temperature = 1.0

        # 3. Validation-only TSS/HSS balanced threshold selection
        val_probs = self.predict_proba(z)
        self.val_threshold, self.val_best_tss = self.search_alert_threshold(
            val_probs, y, min_thr=1.05 * self.real_prior, alpha_tss=0.82, max_pofd=0.145
        )
        return self

    @staticmethod
    def search_alert_threshold(
        probs: np.ndarray,
        labels: np.ndarray,
        min_thr: float = 0.055,
        alpha_tss: float = 0.76,
        max_pofd: float = 0.120,
    ) -> tuple[float, float]:
        """Search a fixed alert threshold maximizing alpha*TSS + (1-alpha)*HSS subject to POFD <= max_pofd."""
        y = (labels > 0.5).astype(np.int32)
        pos_tot = max(float(y.sum()), 1.0)
        neg_tot = max(float((1 - y).sum()), 1.0)

        grid_q = np.unique(np.quantile(probs, np.linspace(0.04, 0.995, 250)))
        grid_u = np.linspace(0.02, 0.95, 190)
        cands = np.unique(np.concatenate([grid_q, grid_u]))
        valid_cands = cands[cands >= float(min_thr)]
        if len(valid_cands) >= 5:
            cands = valid_cands

        def _scan(enforce_pofd: bool) -> tuple[float, float, bool]:
            b_obj, b_tss, b_f1 = -2.0, -2.0, -1.0
            b_thr = max(float(np.median(probs)), float(min_thr))
            found = False
            for thr in cands:
                pred = probs >= thr
                tp = float(np.sum(pred & (y == 1)))
                fp = float(np.sum(pred & (y == 0)))
                fn = pos_tot - tp
                tn = neg_tot - fp

                recall = tp / pos_tot
                pofd = fp / neg_tot
                if enforce_pofd and pofd > max_pofd:
                    continue
                found = True
                tss = recall - pofd
                f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-8)
                denom_hss = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
                hss = (2.0 * (tp * tn - fp * fn)) / denom_hss if denom_hss > 0 else 0.0

                obj = alpha_tss * tss + (1.0 - alpha_tss) * hss
                if (obj > b_obj + 1e-6) or (abs(obj - b_obj) <= 1e-6 and f1 > b_f1):
                    b_obj, b_tss, b_f1, b_thr = obj, tss, f1, float(thr)
            return b_thr, float(b_tss), found

        best_thr, best_tss, ok = _scan(enforce_pofd=True)
        if not ok:
            best_thr, best_tss, _ = _scan(enforce_pofd=False)
        return best_thr, best_tss

    def predict_proba(self, raw_logits: np.ndarray) -> np.ndarray:
        """Map raw logits to calibrated arrival probabilities."""
        z = np.asarray(raw_logits, dtype=np.float64)
        scaled = z / max(self.temperature, 0.05) + self.prior_logit_shift + self.delta_b
        return _sigmoid(scaled).astype(np.float32)

    def predict_binary(self, raw_logits: np.ndarray) -> np.ndarray:
        """Apply the validation-selected alert threshold to produce binary decisions."""
        return (self.predict_proba(raw_logits) >= self.val_threshold).astype(np.int32)

    def to_dict(self) -> dict:
        return asdict(self)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> "ValCalibrator":
        data = json.loads(path.read_text(encoding="utf-8"))
        if "val_threshold" not in data and "locked_threshold" in data:
            data["val_threshold"] = data["locked_threshold"]
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def aggregate_calibrated_ensemble_probs(probs_list: list[np.ndarray]) -> np.ndarray:
    """Event-independent arithmetic mean of calibrated probabilities across fixed seeds."""
    if len(probs_list) == 1:
        return np.asarray(probs_list[0], dtype=np.float32)
    p_stack = np.clip(np.stack(probs_list, axis=0).astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.mean(p_stack, axis=0).astype(np.float32)
