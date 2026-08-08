#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DEFAULT_PROJECT = ROOT / "runs" / ""


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train YOLO26 models with Ultralytics Python API."
    )

    parser.add_argument("--mode", default="scratch", choices=["scratch", "finetune", "resume"])
    parser.add_argument("--task", default="detect", choices=["detect", "segment"])

    # ´«¡°×îÖÕÒªÑµÁ·µÄÄ£ÐÍÎÄ¼þ¡±
    # ÀýÈç£º
    #   ×Ô¶¨Òå: /path/to/yolo26-c3k2-reppartial.yaml
    #   ¹Ù·½:   yolo26n.yaml
    parser.add_argument("--model-cfg", default=None, help="Final model yaml path.")
    parser.add_argument("--weights", default=None, help="Pretrained weights path for finetune mode.")
    parser.add_argument("--resume", default=None, help="Checkpoint path for resume mode.")
    parser.add_argument("--data", default="/home/111_wcy/work/datasets/coco/coco-official-local.yaml", help="Dataset yaml path for scratch/finetune modes.")

    # Èç¹û²»´« model-cfg/weights£¬¿ÉÍË»Ø¹Ù·½Ä¬ÈÏÈ¨ÖØÃû
    parser.add_argument("--model-size", default="s", choices=["n", "s", "m", "l", "x"])

    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", default="0,1,2,3", help="e.g. 0 / 0,1 / 0,1,2,3 / cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--project", default=str(DEFAULT_PROJECT))
    parser.add_argument("--name", default=None)

    return parser


def parse_device(device_arg: str):
    device_arg = str(device_arg).strip().lower()
    if device_arg == "cpu":
        return "cpu"
    if "," in device_arg:
        parts = [x.strip() for x in device_arg.split(",") if x.strip()]
        if not parts:
            raise ValueError(f"Invalid device: {device_arg}")
        return [int(x) for x in parts]
    return device_arg


def get_default_pt(task: str, model_size: str) -> str:
    return f"yolo26{model_size}-seg.pt" if task == "segment" else f"yolo26{model_size}.pt"


def get_default_name(args) -> str:
    if args.resume:
        return f"resume_{Path(args.resume).stem}"
    if args.model_cfg:
        return f"{Path(args.model_cfg).stem}_{args.mode}"
    if args.weights:
        return f"{Path(args.weights).stem}_{args.mode}"
    return f"yolo26{args.model_size}_{args.task}_{args.mode}"


def get_run_name(args) -> str:
    return args.name or get_default_name(args)


def get_run_dir(args) -> Path:
    run_dir = Path(args.project).expanduser().resolve() / get_run_name(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def resolve_data(args) -> str:
    if args.mode in {"scratch", "finetune"} and not args.data:
        raise ValueError("--data is required for scratch and finetune modes")
    if args.data is None:
        return ""
    path = Path(args.data).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Dataset yaml not found: {path}")
    return str(path)


def resolve_model_cfg(args) -> str:
    if not args.model_cfg:
        raise ValueError("--model-cfg is required in scratch mode, or when finetuning from yaml")
    path = Path(args.model_cfg).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Model yaml not found: {path}")
    return str(path)


def resolve_weights(args) -> str:
    if args.weights:
        path = Path(args.weights).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Pretrained weights not found: {path}")
        return str(path)
    return get_default_pt(args.task, args.model_size)


def get_train_kwargs(args) -> dict:
    kwargs = {
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": parse_device(args.device),
        "workers": args.workers,
        "project": str(Path(args.project).expanduser().resolve()),
        "name": get_run_name(args),
        "exist_ok": True,
        "save": True,
        "save_period": 1,
        "plots": True,
        "verbose": True,
    }
    if args.mode != "resume":
        kwargs["data"] = resolve_data(args)
    return kwargs


def train_from_scratch(args) -> None:
    model = YOLO(resolve_model_cfg(args))
    train_kwargs = get_train_kwargs(args)
    train_kwargs["pretrained"] = False
    model.train(**train_kwargs)


def train_from_pretrained(args) -> None:
    # 1) ÓÃ yaml ½¨Ä££¬ÔÙ¼ÓÔØÈ¨ÖØ
    if args.model_cfg:
        model = YOLO(resolve_model_cfg(args))
        if args.weights:
            model.load(resolve_weights(args))
    # 2) Ö±½Ó´Ó pt ¿ªÊ¼ÑµÁ·
    else:
        model = YOLO(resolve_weights(args))

    model.train(**get_train_kwargs(args))


def resume_training(args) -> None:
    if not args.resume:
        raise ValueError("--mode resume requires --resume PATH")

    resume_path = Path(args.resume).expanduser().resolve()
    if not resume_path.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")

    model = YOLO(str(resume_path))
    train_kwargs = get_train_kwargs(args)
    train_kwargs["resume"] = True
    model.train(**train_kwargs)


def main() -> None:
    args = build_parser().parse_args()
    run_dir = get_run_dir(args)
    log_path = run_dir / "train.log"

    with open(log_path, "a", encoding="utf-8", buffering=1) as log_file:
        stdout_tee = Tee(sys.stdout, log_file)
        stderr_tee = Tee(sys.stderr, log_file)

        with redirect_stdout(stdout_tee), redirect_stderr(stderr_tee):
            print(f"[INFO] Run dir : {run_dir}")
            print(f"[INFO] Log file: {log_path}")
            print(f"[INFO] Mode    : {args.mode}")
            print(f"[INFO] Task    : {args.task}")
            print(f"[INFO] Device  : {parse_device(args.device)}")

            if args.model_cfg:
                print(f"[INFO] Model   : {resolve_model_cfg(args)}")
            if args.weights:
                print(f"[INFO] Weights : {resolve_weights(args)}")
            if args.resume:
                print(f"[INFO] Resume  : {Path(args.resume).expanduser().resolve()}")
            if args.mode != "resume":
                print(f"[INFO] Data    : {resolve_data(args)}")

            try:
                if args.mode == "scratch":
                    train_from_scratch(args)
                elif args.mode == "finetune":
                    train_from_pretrained(args)
                elif args.mode == "resume":
                    resume_training(args)
                else:
                    raise ValueError(f"Unsupported mode: {args.mode}")
            except Exception:
                print("[ERROR] Training failed with exception:")
                traceback.print_exc()
                raise


if __name__ == "__main__":
    main()

