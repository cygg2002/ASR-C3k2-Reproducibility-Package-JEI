# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""ALRS training-time loss plugin.

ALRS (Adaptive Loss-Rate Stabilization) changes only detection loss component
weights during training. It keeps assignment, architecture, and inference
unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch

from ultralytics.utils import LOGGER
from ultralytics.utils.loss import E2ELoss as _BaseE2ELoss
from ultralytics.utils.loss import v8DetectionLoss as _BaseDetectionLoss


@dataclass(frozen=True)
class ALRSConfig:
    """Configuration for adaptive loss-rate stabilization."""

    enabled: bool = False
    start: float = 0.15
    ema: float = 0.98
    strength: float = 0.50
    min_gain: float = 0.90
    max_gain: float = 1.10
    eps: float = 1e-9


_ACTIVE_CONFIG = ALRSConfig()


class ALRSDetectionLoss:
    """Loss wrapper that adaptively stabilizes [box, cls, dfl] loss rates."""

    def __init__(
        self,
        model,
        tal_topk: int = 10,
        tal_topk2: int | None = None,
        *,
        branch: str = "det",
        loss_fn: Callable = _BaseDetectionLoss,
        alrs_cfg: ALRSConfig | None = None,
    ):
        self.base = loss_fn(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self.branch = branch
        self.alrs_cfg = alrs_cfg or _ACTIVE_CONFIG
        self.progress = 0.0
        self.updates = 0
        self.ema_loss: torch.Tensor | None = None
        self.ref_loss: torch.Tensor | None = None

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

    def _update_ema(self, loss_detach: torch.Tensor) -> None:
        current = loss_detach.detach().abs().float()
        if self.ema_loss is None or self.ema_loss.shape != current.shape:
            self.ema_loss = current.clone()
            return

        beta = float(self.alrs_cfg.ema)
        self.ema_loss.mul_(beta).add_(current, alpha=1.0 - beta)

    def _weights(self, loss: torch.Tensor) -> torch.Tensor:
        """Return component weights that counter relative loss-rate drift."""
        cfg = self.alrs_cfg
        weights = torch.ones_like(loss)
        if self.ema_loss is None or self.progress < cfg.start:
            return weights

        if self.ref_loss is None or self.ref_loss.shape != self.ema_loss.shape:
            self.ref_loss = self.ema_loss.detach().clone().clamp_min(cfg.eps)

        ref = self.ref_loss.to(device=loss.device, dtype=torch.float32)
        ema = self.ema_loss.to(device=loss.device, dtype=torch.float32).clamp_min(cfg.eps)
        active = torch.isfinite(ref) & torch.isfinite(ema) & (ref > cfg.eps)
        if int(active.sum().item()) <= 1:
            return weights

        rel = ema / ref
        center = rel[active].mean().clamp_min(cfg.eps)
        gains = torch.ones_like(rel)
        gains[active] = (center / rel[active].clamp_min(cfg.eps)).pow(float(cfg.strength))
        gains[active] = gains[active].clamp(float(cfg.min_gain), float(cfg.max_gain))
        gains[active] = gains[active] / gains[active].mean().clamp_min(cfg.eps)
        gains[active] = gains[active].clamp(float(cfg.min_gain), float(cfg.max_gain))
        return weights * gains.to(device=loss.device, dtype=loss.dtype)

    def parse_output(self, preds):
        """Delegate output parsing to the wrapped loss."""
        return self.base.parse_output(preds)

    def __call__(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate adaptively stabilized detection loss."""
        return self.loss(self.parse_output(preds), batch)

    def loss(self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply ALRS component weights to the wrapped loss output."""
        loss, loss_detach = self.base.loss(preds, batch)
        self._update_ema(loss_detach)
        weights = self._weights(loss)
        return loss * weights, loss_detach * weights.detach()


class ALRSv8DetectionLoss(ALRSDetectionLoss):
    """Default YOLO detection loss with ALRS."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk, tal_topk2, branch="det", loss_fn=_BaseDetectionLoss)


class ALRSE2ELoss(_BaseE2ELoss):
    """End-to-end loss with branch-specific ALRS wrappers."""

    def __init__(self, model, loss_fn=_BaseDetectionLoss):
        self.one2many = ALRSDetectionLoss(model, tal_topk=10, branch="o2m", loss_fn=loss_fn)
        self.one2one = ALRSDetectionLoss(model, tal_topk=7, tal_topk2=1, branch="o2o", loss_fn=loss_fn)
        self.updates = 0
        self.total = 1.0
        self.o2m = 0.8
        self.o2o = self.total - self.o2m
        self.o2m_copy = self.o2m
        self.final_o2m = 0.1

    def update(self) -> None:
        """Update E2E branch balance and ALRS phase progress."""
        super().update()
        progress = self.updates / max(float(self.one2one.hyp.epochs - 1), 1.0)
        self.one2many.set_progress(progress)
        self.one2one.set_progress(progress)


def install_alrs(cfg: ALRSConfig) -> None:
    """Install ALRS loss classes into the current training process."""
    global _ACTIVE_CONFIG
    _ACTIVE_CONFIG = cfg

    import ultralytics.nn.tasks as tasks

    tasks.E2ELoss = ALRSE2ELoss
    tasks.v8DetectionLoss = ALRSv8DetectionLoss
    LOGGER.info(
        "ALRS enabled: "
        f"start={cfg.start}, ema={cfg.ema}, strength={cfg.strength}, "
        f"gain=[{cfg.min_gain},{cfg.max_gain}]"
    )
