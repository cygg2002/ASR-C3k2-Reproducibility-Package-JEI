# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""LSQC training-time loss plugin.

LSQC (Late-stage Score-Quality Consistency) adds a weak late-epoch ranking
constraint between assigned positive boxes. It keeps assignment, architecture,
targets, and inference unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ultralytics.utils import LOGGER
from ultralytics.utils.loss import E2ELoss as _BaseE2ELoss
from ultralytics.utils.loss import v8DetectionLoss as _BaseDetectionLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import make_anchors


@dataclass(frozen=True)
class LSQCConfig:
    """Configuration for late-stage score-quality consistency."""

    enabled: bool = False
    start: float = 0.70
    end: float = 1.00
    gain: float = 0.03
    min_gap: float = 0.05
    margin: float = 0.05
    tau: float = 1.0
    branch: str = "o2m"
    eps: float = 1e-9


_ACTIVE_CONFIG = LSQCConfig()


class LSQCv8DetectionLoss(_BaseDetectionLoss):
    """YOLO detection loss with a late positive score-quality ranking term."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None, branch: str = "det"):
        super().__init__(model, tal_topk, tal_topk2)
        self.lsqc_cfg = _ACTIVE_CONFIG
        self.branch = branch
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
        cfg = self.lsqc_cfg
        if self.progress <= cfg.start:
            return 0.0
        span = max(cfg.end - cfg.start, cfg.eps)
        return min((self.progress - cfg.start) / span, 1.0)

    def _branch_enabled(self) -> bool:
        cfg_branch = self.lsqc_cfg.branch
        if self.branch == "det":
            return cfg_branch in {"det", "o2m", "both"}
        return cfg_branch == "both" or cfg_branch == self.branch or (cfg_branch == "det" and self.branch == "det")

    def _score_quality_rank_loss(
        self,
        pred_scores: torch.Tensor,
        pred_bboxes_px: torch.Tensor,
        target_labels: torch.Tensor,
        target_bboxes: torch.Tensor,
        fg_mask: torch.Tensor,
        target_gt_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Rank positive scores by detached localization quality within each assigned GT."""
        cfg = self.lsqc_cfg
        zero = pred_scores.sum() * 0.0
        phase = self._phase()
        if phase <= 0.0 or not self._branch_enabled() or not bool(fg_mask.any()):
            return zero

        labels = target_labels.clamp(0, self.nc - 1).long()
        cls_logits = pred_scores.gather(2, labels.unsqueeze(-1)).squeeze(-1)
        with torch.no_grad():
            quality = bbox_iou(pred_bboxes_px, target_bboxes, xywh=False).squeeze(-1).clamp_(0, 1)

        rank_loss = zero
        groups = 0
        for batch_idx in range(pred_scores.shape[0]):
            pos = fg_mask[batch_idx]
            if int(pos.sum().item()) < 2:
                continue

            gt_ids = target_gt_idx[batch_idx][pos]
            logits_b = cls_logits[batch_idx][pos]
            quality_b = quality[batch_idx][pos]
            for gt_id in gt_ids.unique():
                group = gt_ids == gt_id
                if int(group.sum().item()) < 2:
                    continue

                logits_g = logits_b[group]
                quality_g = quality_b[group]
                dq = quality_g[:, None] - quality_g[None, :]
                pair = dq > float(cfg.min_gap)
                if not bool(pair.any()):
                    continue

                dz = logits_g[None, :] - logits_g[:, None]
                target_margin = float(cfg.margin) * dq.detach()
                pair_loss = F.softplus((dz + target_margin) / max(float(cfg.tau), cfg.eps))
                rank_loss = rank_loss + (pair_loss[pair] * dq[pair].detach()).mean()
                groups += 1

        if groups == 0:
            return zero
        return rank_loss / groups * (float(cfg.gain) * phase)

    def get_assigned_targets_and_loss(self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple:
        """Calculate detection losses plus late score-quality consistency."""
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

        target_scores_sum = max(target_scores.sum(), 1)

        loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum
        if fg_mask.sum():
            loss[0], loss[2] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes / stride_tensor,
                target_scores,
                target_scores_sum,
                fg_mask,
                imgsz,
                stride_tensor,
            )
            loss[1] = loss[1] + self._score_quality_rank_loss(
                pred_scores,
                pred_bboxes_px,
                target_labels=target_labels,
                target_bboxes=target_bboxes,
                fg_mask=fg_mask,
                target_gt_idx=target_gt_idx,
            )

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl
        return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            loss.detach(),
        )


class LSQCE2ELoss(_BaseE2ELoss):
    """End-to-end loss with LSQC applied to selected matching branches."""

    def __init__(self, model, loss_fn=LSQCv8DetectionLoss):
        if loss_fn is not LSQCv8DetectionLoss:
            LOGGER.warning("LSQC ignores custom detection loss classes and uses the standard detect loss.")
        self.one2many = LSQCv8DetectionLoss(model, tal_topk=10, branch="o2m")
        self.one2one = LSQCv8DetectionLoss(model, tal_topk=7, tal_topk2=1, branch="o2o")
        self.updates = 0
        self.total = 1.0
        self.o2m = 0.8
        self.o2o = self.total - self.o2m
        self.o2m_copy = self.o2m
        self.final_o2m = 0.1

    def update(self) -> None:
        """Update E2E branch balance and LSQC phase progress."""
        super().update()
        progress = self.updates / max(float(self.one2one.hyp.epochs - 1), 1.0)
        for branch in (self.one2many, self.one2one):
            branch.set_progress(progress)


class LSQCDetectLoss(LSQCv8DetectionLoss):
    """Default non-end2end YOLO detection loss with LSQC."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk, tal_topk2, branch="det")


def install_lsqc(cfg: LSQCConfig) -> None:
    """Install LSQC loss classes into the current training process."""
    global _ACTIVE_CONFIG
    _ACTIVE_CONFIG = cfg

    import ultralytics.nn.tasks as tasks

    tasks.E2ELoss = LSQCE2ELoss
    tasks.v8DetectionLoss = LSQCDetectLoss
    LOGGER.info(
        "LSQC enabled: "
        f"start={cfg.start}, end={cfg.end}, gain={cfg.gain}, min_gap={cfg.min_gap}, "
        f"margin={cfg.margin}, tau={cfg.tau}, branch={cfg.branch}"
    )
