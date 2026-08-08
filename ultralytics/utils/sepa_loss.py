# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""SEPA training-time loss plugin.

SEPA (Scale-Equilibrated Progressive Assignment) modifies only the training
label assignment. It does not change model architecture or inference.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ultralytics.utils import LOGGER
from ultralytics.utils.loss import E2ELoss as _BaseE2ELoss
from ultralytics.utils.loss import v8DetectionLoss as _BaseDetectionLoss
from ultralytics.utils.tal import TaskAlignedAssigner


@dataclass(frozen=True)
class SEPAConfig:
    """Configuration for scale-equilibrated progressive assignment."""

    enabled: bool = False
    delta: int = 4
    large_delta: int = 2
    min_topk: int = 4
    max_topk: int = 16
    anneal: float = 1.0
    small_thr: float = 32.0
    large_thr: float = 96.0
    scope: str = "o2m"


_ACTIVE_CONFIG = SEPAConfig()


class SEPATaskAlignedAssigner(TaskAlignedAssigner):
    """Task-aligned assigner with progressive scale-aware top-k selection."""

    def __init__(self, *args, sepa_cfg: SEPAConfig | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.sepa_cfg = sepa_cfg or _ACTIVE_CONFIG
        self.progress = 0.0

    def set_progress(self, progress: float) -> None:
        """Set normalized training progress in [0, 1]."""
        self.progress = float(max(0.0, min(1.0, progress)))

    def _tau(self) -> float:
        """Annealing factor. 1 early in training, 0 after the anneal window."""
        anneal = max(float(self.sepa_cfg.anneal), 1e-9)
        return max(1.0 - self.progress / anneal, 0.0)

    def _scale_topk(self, gt_bboxes: torch.Tensor, mask_gt: torch.Tensor) -> torch.Tensor:
        """Return per-GT top-k values based on COCO-style object scale."""
        cfg = self.sepa_cfg
        tau = self._tau()
        small_bonus = int(round(float(cfg.delta) * tau))
        large_penalty = int(round(float(cfg.large_delta) * tau))

        wh = (gt_bboxes[..., 2:4] - gt_bboxes[..., 0:2]).clamp_(min=0)
        side = torch.sqrt((wh[..., 0] * wh[..., 1]).clamp_(min=0))
        valid = mask_gt.squeeze(-1).bool()

        topk = torch.full(side.shape, int(self.topk), dtype=torch.long, device=gt_bboxes.device)
        topk = torch.where(side < float(cfg.small_thr), topk + small_bonus, topk)
        topk = torch.where(side >= float(cfg.large_thr), topk - large_penalty, topk)
        topk = topk.clamp_(min=int(cfg.min_topk), max=min(int(cfg.max_topk), int(self.topk) + max(int(cfg.delta), 0)))
        return torch.where(valid, topk, torch.zeros_like(topk))

    def _select_topk_candidates_sepa(
        self, metrics: torch.Tensor, gt_bboxes: torch.Tensor, mask_gt: torch.Tensor
    ) -> torch.Tensor:
        """Select top-k candidates with per-GT scale-aware top-k values."""
        topk_per_gt = self._scale_topk(gt_bboxes, mask_gt)
        max_topk = int(topk_per_gt.max().item()) if topk_per_gt.numel() else int(self.topk)
        max_topk = max(1, min(max_topk, metrics.shape[-1]))

        topk_metrics, topk_idxs = torch.topk(metrics, max_topk, dim=-1, largest=True)
        rank = torch.arange(max_topk, device=metrics.device).view(1, 1, -1)
        keep = (rank < topk_per_gt.unsqueeze(-1)) & (topk_metrics > self.eps)
        topk_idxs = topk_idxs.masked_fill(~keep, 0)

        count_tensor = torch.zeros(metrics.shape, dtype=torch.int8, device=topk_idxs.device)
        ones = torch.ones_like(topk_idxs[:, :, :1], dtype=torch.int8, device=topk_idxs.device)
        for k in range(max_topk):
            count_tensor.scatter_add_(-1, topk_idxs[:, :, k : k + 1], ones * keep[:, :, k : k + 1].to(torch.int8))
        count_tensor.masked_fill_(count_tensor > 1, 0)
        return count_tensor.to(metrics.dtype)

    def get_pos_mask(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt):
        """Get positive mask using SEPA scale-aware progressive top-k."""
        mask_in_gts = self.select_candidates_in_gts(anc_points, gt_bboxes, mask_gt)
        align_metric, overlaps = self.get_box_metrics(pd_scores, pd_bboxes, gt_labels, gt_bboxes, mask_in_gts * mask_gt)
        mask_topk = self._select_topk_candidates_sepa(align_metric, gt_bboxes, mask_gt)
        mask_pos = mask_topk * mask_in_gts * mask_gt
        return mask_pos, align_metric, overlaps


class SEPAv8DetectionLoss(_BaseDetectionLoss):
    """YOLO detection loss that swaps TAL for SEPA assignment."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk, tal_topk2)
        self.assigner = SEPATaskAlignedAssigner(
            topk=tal_topk,
            num_classes=self.nc,
            alpha=0.5,
            beta=6.0,
            stride=self.stride.tolist(),
            topk2=tal_topk2,
            sepa_cfg=_ACTIVE_CONFIG,
        )


class SEPAE2ELoss(_BaseE2ELoss):
    """End-to-end loss with SEPA on the one-to-many branch only."""

    def __init__(self, model):
        super().__init__(model, loss_fn=SEPAv8DetectionLoss)
        # Keep one-to-one matching unchanged for end-to-end score calibration.
        self.one2one = _BaseDetectionLoss(model, tal_topk=7, tal_topk2=1)

    def update(self) -> None:
        """Update one-to-many/one-to-one weights and SEPA training progress."""
        super().update()
        progress = self.updates / max(float(self.one2one.hyp.epochs - 1), 1.0)
        if hasattr(self.one2many.assigner, "set_progress"):
            self.one2many.assigner.set_progress(progress)


def install_sepa(cfg: SEPAConfig) -> None:
    """Install SEPA loss classes into the current training process."""
    global _ACTIVE_CONFIG
    _ACTIVE_CONFIG = cfg

    import ultralytics.nn.tasks as tasks

    tasks.E2ELoss = SEPAE2ELoss
    tasks.v8DetectionLoss = SEPAv8DetectionLoss
    LOGGER.info(
        "SEPA enabled: "
        f"delta={cfg.delta}, large_delta={cfg.large_delta}, topk=[{cfg.min_topk},{cfg.max_topk}], "
        f"anneal={cfg.anneal}, small/large={cfg.small_thr}/{cfg.large_thr}, scope={cfg.scope}"
    )
