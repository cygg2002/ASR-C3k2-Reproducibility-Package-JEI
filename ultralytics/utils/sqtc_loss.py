# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""SQTC training-time loss plugin.

SQTC (Scale-robust Quality Target Calibration) changes only the classification
quality target used by positive samples during training. It keeps assignment,
architecture, and inference unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ultralytics.utils import LOGGER
from ultralytics.utils.loss import E2ELoss as _BaseE2ELoss
from ultralytics.utils.loss import v8DetectionLoss as _BaseDetectionLoss
from ultralytics.utils.ops import xyxy2xywh
from ultralytics.utils.tal import make_anchors


@dataclass(frozen=True)
class SQTCConfig:
    """Configuration for scale-robust quality target calibration."""

    enabled: bool = False
    start: float = 0.10
    end: float = 0.70
    blend: float = 0.25
    small_thr: float = 32.0
    nwd_const: float = 12.8
    eps: float = 1e-9


_ACTIVE_CONFIG = SQTCConfig()


class SQTCv8DetectionLoss(_BaseDetectionLoss):
    """YOLO detection loss with scale-robust positive classification targets."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk, tal_topk2)
        self.sqtc_cfg = _ACTIVE_CONFIG
        self.progress = 0.0
        self.updates = 0

    def set_progress(self, progress: float) -> None:
        """Set normalized training progress in [0, 1]."""
        self.progress = float(max(0.0, min(1.0, progress)))

    def update(self) -> None:
        """Support non-end2end criteria where the trainer calls criterion.update()."""
        self.updates += 1
        epochs = max(float(getattr(self.hyp, "epochs", 1) - 1), 1.0)
        self.set_progress(self.updates / epochs)

    def _phase(self) -> float:
        cfg = self.sqtc_cfg
        if self.progress <= cfg.start:
            return 0.0
        span = max(cfg.end - cfg.start, cfg.eps)
        return min((self.progress - cfg.start) / span, 1.0)

    def _nwd_quality(self, pred_bboxes: torch.Tensor, target_bboxes: torch.Tensor) -> torch.Tensor:
        """Compute NWD-style box similarity for target calibration."""
        pred_xywh = xyxy2xywh(pred_bboxes)
        target_xywh = xyxy2xywh(target_bboxes)
        center_dist = (pred_xywh[..., 0:2] - target_xywh[..., 0:2]).pow(2).sum(-1)
        size_dist = (pred_xywh[..., 2:4] - target_xywh[..., 2:4]).pow(2).sum(-1) * 0.25
        wasserstein = (center_dist + size_dist).clamp_min(0).sqrt()
        return torch.exp(-wasserstein / max(float(self.sqtc_cfg.nwd_const), self.sqtc_cfg.eps)).clamp_(0, 1)

    def _calibrate_target_scores(
        self,
        target_scores: torch.Tensor,
        target_labels: torch.Tensor,
        target_bboxes: torch.Tensor,
        pred_bboxes: torch.Tensor,
        fg_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Lift small-object positive class targets when IoU quality is scale-biased."""
        phase = self._phase()
        if phase <= 0 or not bool(fg_mask.any()):
            return target_scores

        cfg = self.sqtc_cfg
        target_xywh = xyxy2xywh(target_bboxes)
        target_side = target_xywh[..., 2:4].prod(-1).clamp_min(0).sqrt()
        scale_gate = ((float(cfg.small_thr) - target_side) / max(float(cfg.small_thr), cfg.eps)).clamp_(0, 1)
        scale_gate = scale_gate * float(cfg.blend) * phase
        scale_gate = torch.where(fg_mask, scale_gate, torch.zeros_like(scale_gate))
        if not bool((scale_gate > 0).any()):
            return target_scores

        quality_old = target_scores.sum(-1).clamp_(0, 1)
        quality_nwd = self._nwd_quality(pred_bboxes, target_bboxes)
        quality_new = quality_old + scale_gate * (torch.maximum(quality_old, quality_nwd) - quality_old)
        quality_new = torch.where(fg_mask, quality_new.clamp_(0, 1), quality_old)

        calibrated = target_scores.clone()
        target_labels = target_labels.clamp(0, self.nc - 1).long()
        calibrated.scatter_(2, target_labels.unsqueeze(-1), quality_new.unsqueeze(-1).to(calibrated.dtype))
        return calibrated

    def get_assigned_targets_and_loss(self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple:
        """Calculate detection losses with calibrated positive classification targets."""
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        pred_distri, pred_scores = (
            preds["boxes"].permute(0, 2, 1).contiguous(),
            preds["scores"].permute(0, 2, 1).contiguous(),
        )
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)
        pred_bboxes_px = (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype)

        target_labels, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            pred_bboxes_px,
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )
        target_scores_box = target_scores
        target_scores_cls = self._calibrate_target_scores(
            target_scores, target_labels, target_bboxes, pred_bboxes_px, fg_mask
        )

        target_scores_sum = max(target_scores_box.sum(), 1)

        loss[1] = self.bce(pred_scores, target_scores_cls.to(dtype)).sum() / target_scores_sum

        if fg_mask.sum():
            loss[0], loss[2] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes / stride_tensor,
                target_scores_box,
                target_scores_sum,
                fg_mask,
                imgsz,
                stride_tensor,
            )

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl
        return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            loss.detach(),
        )


class SQTCE2ELoss(_BaseE2ELoss):
    """End-to-end loss with SQTC applied to both matching branches."""

    def __init__(self, model, loss_fn=SQTCv8DetectionLoss):
        super().__init__(model, loss_fn=loss_fn)

    def update(self) -> None:
        """Update E2E branch balance and SQTC phase progress."""
        super().update()
        progress = self.updates / max(float(self.one2one.hyp.epochs - 1), 1.0)
        for branch in (self.one2many, self.one2one):
            if hasattr(branch, "set_progress"):
                branch.set_progress(progress)


def install_sqtc(cfg: SQTCConfig) -> None:
    """Install SQTC loss classes into the current training process."""
    global _ACTIVE_CONFIG
    _ACTIVE_CONFIG = cfg

    import ultralytics.nn.tasks as tasks

    tasks.E2ELoss = SQTCE2ELoss
    tasks.v8DetectionLoss = SQTCv8DetectionLoss
    LOGGER.info(
        "SQTC enabled: "
        f"start={cfg.start}, end={cfg.end}, blend={cfg.blend}, "
        f"small_thr={cfg.small_thr}, nwd_const={cfg.nwd_const}"
    )
