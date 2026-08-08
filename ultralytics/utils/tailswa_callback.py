# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""Tail-SWA callback for YOLO training.

Tail-SWA averages model weights over the late training trajectory and saves a
single deployable checkpoint. It does not change loss, assignment, labels,
architecture, or inference cost.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import torch

from ultralytics import __version__
from ultralytics.utils import GIT, LOGGER, RANK
from ultralytics.utils.torch_utils import unwrap_model


@dataclass(frozen=True)
class TailSWAConfig:
    """Configuration for late-trajectory weight averaging."""

    enabled: bool = False
    start: float = 0.70
    every: int = 1
    source: str = "ema"
    out: str = "tail_swa.pt"


class TailSWAState:
    """Maintain an online average of late-training weights."""

    def __init__(self, cfg: TailSWAConfig):
        self.cfg = cfg
        self.avg_state: dict[str, torch.Tensor] | None = None
        self.template_model = None
        self.count = 0
        self.epochs: list[int] = []

    def _source_model(self, trainer):
        if self.cfg.source == "model" or getattr(trainer, "ema", None) is None:
            return unwrap_model(trainer.model)
        return trainer.ema.ema

    def _should_collect(self, trainer) -> bool:
        epoch_num = int(trainer.epoch) + 1
        total_epochs = max(int(getattr(trainer, "epochs", 1)), 1)
        start_epoch = max(1, int(round(total_epochs * float(self.cfg.start))))
        if epoch_num < start_epoch:
            return False
        return (epoch_num - start_epoch) % max(int(self.cfg.every), 1) == 0

    def collect(self, trainer) -> None:
        """Collect one late-trajectory checkpoint into the online average."""
        if RANK not in {-1, 0} or not self._should_collect(trainer):
            return

        model = self._source_model(trainer)
        state = model.state_dict()

        if self.avg_state is None:
            self.template_model = deepcopy(model).float()
            self.avg_state = {}
            for key, value in state.items():
                self.avg_state[key] = value.detach().clone().float() if torch.is_floating_point(value) else value.detach().clone()
        else:
            for key, value in state.items():
                if torch.is_floating_point(value):
                    self.avg_state[key].add_(value.detach().float())
                else:
                    self.avg_state[key] = value.detach().clone()

        self.count += 1
        self.epochs.append(int(trainer.epoch) + 1)
        LOGGER.info(f"Tail-SWA collected epoch {int(trainer.epoch) + 1} ({self.count} snapshots)")

    def save(self, trainer) -> None:
        """Save the averaged model as a normal YOLO checkpoint."""
        if RANK not in {-1, 0} or not self.count or self.avg_state is None or self.template_model is None:
            return

        avg_state = {}
        for key, value in self.avg_state.items():
            avg_state[key] = value.div(float(self.count)) if torch.is_floating_point(value) else value

        model = deepcopy(self.template_model).float()
        model.load_state_dict(avg_state, strict=True)
        model.half()

        out_path = Path(trainer.wdir) / self.cfg.out
        ckpt = {
            "epoch": int(trainer.epoch),
            "best_fitness": getattr(trainer, "best_fitness", None),
            "model": model,
            "ema": None,
            "updates": None,
            "optimizer": None,
            "scaler": None,
            "train_args": vars(trainer.args),
            "train_metrics": {**getattr(trainer, "metrics", {}), **{"fitness": getattr(trainer, "fitness", None)}},
            "train_results": trainer.read_results_csv() if hasattr(trainer, "read_results_csv") else {},
            "tail_swa": {
                "count": self.count,
                "epochs": self.epochs,
                "source": self.cfg.source,
                "start": self.cfg.start,
                "every": self.cfg.every,
            },
            "date": datetime.now().isoformat(),
            "version": __version__,
            "git": {
                "root": str(GIT.root),
                "branch": GIT.branch,
                "commit": GIT.commit,
                "origin": GIT.origin,
            },
            "license": "AGPL-3.0 (https://ultralytics.com/license)",
            "docs": "https://docs.ultralytics.com",
        }
        torch.save(ckpt, out_path)
        LOGGER.info(f"Tail-SWA saved: {out_path}")


def add_tailswa_callbacks(model, cfg: TailSWAConfig) -> TailSWAState:
    """Register Tail-SWA callbacks on a YOLO model instance."""
    state = TailSWAState(cfg)

    def on_train_epoch_end(trainer):
        state.collect(trainer)

    def on_train_end(trainer):
        state.save(trainer)

    model.add_callback("on_train_epoch_end", on_train_epoch_end)
    model.add_callback("on_train_end", on_train_end)
    LOGGER.info(
        "Tail-SWA enabled: "
        f"start={cfg.start}, every={cfg.every}, source={cfg.source}, out={cfg.out}"
    )
    return state
