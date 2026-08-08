# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""QPLS training-time loss plugin.

QPLS (Quality-Phase Loss Scheduling) changes only detection loss component
weights during training. It does not change assignment, architecture, or
inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch

from ultralytics.utils import LOGGER
from ultralytics.utils.loss import E2ELoss as _BaseE2ELoss
from ultralytics.utils.loss import v8DetectionLoss as _BaseDetectionLoss


@dataclass(frozen=True)
class QPLSConfig:
    """Configuration for quality-phase loss scheduling."""

    enabled: bool = False
    start: float = 0.50
    end: float = 1.00
    o2m_box: float = 1.05
    o2o_box: float = 1.15
    det_box: float = 1.10
    cls: float = 0.95
    dfl: float = 1.05


_ACTIVE_CONFIG = QPLSConfig()


class QPLSDetectionLoss:
    """Loss wrapper that phase-schedules [box, cls, dfl] component weights."""

    def __init__(
        self,
        model,
        tal_topk: int = 10,
        tal_topk2: int | None = None,
        *,
        branch: str = "det",
        loss_fn: Callable = _BaseDetectionLoss,
        qpls_cfg: QPLSConfig | None = None,
    ):
        self.base = loss_fn(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self.branch = branch
        self.qpls_cfg = qpls_cfg or _ACTIVE_CONFIG
        self.progress = 0.0
        self.updates = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base, name)

    def set_progress(self, progress: float) -> None:
        """Set normalized training progress in [0, 1]."""
        self.progress = float(max(0.0, min(1.0, progress)))

    def update(self) -> None:
        """Support non-end2end criteria where the trainer calls criterion.update()."""
        self.updates += 1
        epochs = max(float(getattr(self.hyp, "epochs", 1) - 1), 1.0)
        self.set_progress(self.updates / epochs)

    def _phase(self) -> float:
        cfg = self.qpls_cfg
        if self.progress <= cfg.start:
            return 0.0
        span = max(cfg.end - cfg.start, 1e-9)
        return min((self.progress - cfg.start) / span, 1.0)

    def _target_box_gain(self) -> float:
        cfg = self.qpls_cfg
        if self.branch == "o2m":
            return cfg.o2m_box
        if self.branch == "o2o":
            return cfg.o2o_box
        return cfg.det_box

    def _weights(self, loss: torch.Tensor) -> torch.Tensor:
        """Return component weights matching YOLO detect loss layout."""
        phase = self._phase()
        box = 1.0 + (self._target_box_gain() - 1.0) * phase
        cls = 1.0 + (self.qpls_cfg.cls - 1.0) * phase
        dfl = 1.0 + (self.qpls_cfg.dfl - 1.0) * phase

        weights = torch.ones_like(loss)
        if loss.numel() >= 1:
            weights[0] = box
        if loss.numel() == 3:
            weights[1] = cls
            weights[2] = dfl
        elif loss.numel() >= 4:
            # Common layouts: [box, seg/pose, cls, dfl] or [box, seg, cls, dfl, ...].
            weights[-2] = cls
            weights[-1] = dfl
        return weights

    def parse_output(self, preds):
        """Delegate output parsing to the wrapped loss."""
        return self.base.parse_output(preds)

    def __call__(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate scheduled detection loss."""
        return self.loss(self.parse_output(preds), batch)

    def loss(self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply QPLS component weights to the wrapped loss output."""
        loss, loss_detach = self.base.loss(preds, batch)
        weights = self._weights(loss)
        return loss * weights, loss_detach * weights.detach()


class QPLSv8DetectionLoss(QPLSDetectionLoss):
    """Default YOLO detection loss with QPLS scheduling."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk, tal_topk2, branch="det", loss_fn=_BaseDetectionLoss)


class QPLSE2ELoss(_BaseE2ELoss):
    """End-to-end loss with branch-specific QPLS scheduling."""

    def __init__(self, model, loss_fn=_BaseDetectionLoss):
        self.one2many = QPLSDetectionLoss(model, tal_topk=10, branch="o2m", loss_fn=loss_fn)
        self.one2one = QPLSDetectionLoss(model, tal_topk=7, tal_topk2=1, branch="o2o", loss_fn=loss_fn)
        self.updates = 0
        self.total = 1.0
        self.o2m = 0.8
        self.o2o = self.total - self.o2m
        self.o2m_copy = self.o2m
        self.final_o2m = 0.1

    def update(self) -> None:
        """Update E2E branch balance and QPLS phase progress."""
        super().update()
        progress = self.updates / max(float(self.one2one.hyp.epochs - 1), 1.0)
        self.one2many.set_progress(progress)
        self.one2one.set_progress(progress)


def install_qpls(cfg: QPLSConfig) -> None:
    """Install QPLS loss classes into the current training process."""
    global _ACTIVE_CONFIG
    _ACTIVE_CONFIG = cfg

    import ultralytics.nn.tasks as tasks

    tasks.E2ELoss = QPLSE2ELoss
    tasks.v8DetectionLoss = QPLSv8DetectionLoss
    LOGGER.info(
        "QPLS enabled: "
        f"start={cfg.start}, end={cfg.end}, o2m_box={cfg.o2m_box}, o2o_box={cfg.o2o_box}, "
        f"det_box={cfg.det_box}, cls={cfg.cls}, dfl={cfg.dfl}"
    )
