"""Huấn luyện và đánh giá DAP-SAM (đóng băng SAM, chỉ học nhánh gợi ý bất đồng Phi).

Đầu vào gồm:
- Đặc trưng ảnh E đã cache bởi scripts/cache_sam_embeddings.py
- Bản đồ xác suất 5-fold OOF của CNN và Transformer trên tập train Kvasir-SEG
- Bản đồ xác suất dự đoán đầy đủ trên tập val/test Kvasir-SEG và toàn bộ CVC-ClinicDB

Chạy từ gốc repo:
    python scripts/train_dap_sam.py --name dap_s42 --r 4 --freeze-decoder --no-tversky --seed 42
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medseg.data.dataset import processed_root  # noqa: E402
from medseg.data.splits import load_split  # noqa: E402
from medseg.evaluation import segmentation_metrics  # noqa: E402
from medseg.models.dap_sam import DapSam, boundary_band, compose_band, to_sam_frame  # noqa: E402
from medseg.paths import OUTPUTS  # noqa: E402
from medseg.sam.prompts import regions  # noqa: E402
from medseg.utils.logging import get_logger, setup_logging  # noqa: E402
from medseg.utils.thermal import LEVELS, wait_until_cool  # noqa: E402

log = get_logger()
DEFAULT_EVAL = ["kvasir_seg:val", "kvasir_seg:test", "cvc_clinicdb:all"]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class DapDataset(Dataset):
    def __init__(
        self,
        ds: str,
        split: str,
        r: int,
        cache_root: Path,
        runs_root: Path,
        cnn_name: str = "resunet34",
        tr_name: str = "segformer_b2",
        sam_type: str = "vit_b",
        train: bool = False,
        box_jitter: float = 0.1,
    ) -> None:
        self.ds, self.split, self.r = ds, split, r
        self.cache_dir = cache_root / sam_type / ds
        self.runs_root = runs_root
        self.specs = {"c": cnn_name, "t": tr_name}
        self.train, self.jitter = train, box_jitter
        self.names = load_split(ds, split)
        self.root = processed_root(ds, 256)

    def __len__(self) -> int:
        return len(self.names)

    def _read_prob(self, key: str, name: str) -> np.ndarray:
        if self.train:
            d = self.runs_root / "oof" / self.specs[key] / "prob"
        else:
            d = self.runs_root / self.specs[key] / "pred" / f"{self.ds}_{self.split}" / "prob"
        return cv2.imread(str(d / f"{name}.png"), cv2.IMREAD_GRAYSCALE) / 255.0

    def __getitem__(self, i: int) -> dict:
        name = self.names[i]
        c = torch.load(self.cache_dir / f"{name}.pt", map_location="cpu")
        H, W = c["original_size"]
        h, w = c["input_size"]
        pc, pt = self._read_prob("c", name), self._read_prob("t", name)
        pm = (pc + pt) / 2.0
        a, b = pc > 0.5, pt > 0.5
        gt = cv2.imread(str(self.root / "masks" / f"{name}.png"), cv2.IMREAD_GRAYSCALE) > 127

        regs = regions(pm > 0.5, 0.001)
        if regs:
            m = np.any([reg.mask for reg in regs], axis=0)
            ys, xs = np.nonzero(m)
            box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32)
        else:
            box = np.array([0, 0, 256, 256], np.float32)
        if self.train and self.jitter:
            bw, bh = box[2] - box[0], box[3] - box[1]
            box += np.random.uniform(0, self.jitter, 4) * np.array([-bw, -bh, bw, bh])
        box = np.clip(box, 0, 256) * np.array([W / 256, H / 256, W / 256, H / 256]) * (1024 / max(H, W))

        frame = to_sam_frame(np.stack([pm, pc, pt, np.abs(pc - pt)]), (h, w))
        pmf = np.clip(frame[0], 1e-4, 1 - 1e-4)
        return {
            "name": name,
            "emb": c["features"][0].float(),
            "size": torch.tensor([h, w]),
            "box": torch.from_numpy(box.astype(np.float32)),
            "mask_logit": torch.from_numpy(np.log(pmf / (1 - pmf)))[None],
            "experts": torch.from_numpy(frame[1:]),
            "a": torch.from_numpy(a),
            "band": torch.from_numpy(boundary_band(a, b, self.r)),
            "gt": torch.from_numpy(gt),
        }


def loss_fn(logit: torch.Tensor, batch: dict, device: torch.device, tversky: bool) -> torch.Tensor:
    a = batch["a"].to(device)
    w = batch["band"].to(device)
    gt = batch["gt"].to(device).float()
    p = compose_band(logit, a, w)
    bce = F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), gt)
    inter = (p * gt).sum((1, 2))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2)) + gt.sum((1, 2)) + 1)
    loss = bce + dice.mean()
    if tversky:
        pw, gw = p * w, gt * w
        tp = (pw * gw).sum((1, 2))
        fp = (pw * (1 - gw)).sum((1, 2))
        fn = ((1 - pw) * gw).sum((1, 2))
        loss = loss + (1 - (tp + 1) / (tp + 0.3 * fp + 0.7 * fn + 1)).mean()
    return loss


def _forward_batch(model: DapSam, batch: dict, device: torch.device, shuffle: bool = False) -> torch.Tensor:
    return model(
        emb=batch["emb"].to(device),
        box=batch["box"].to(device),
        mask_logit=batch["mask_logit"].to(device),
        experts=batch["experts"].to(device),
        input_sizes=batch["size"],
        shuffle=shuffle,
    )


@torch.no_grad()
def evaluate(
    model: DapSam,
    ds: str,
    split: str,
    args: argparse.Namespace,
    device: torch.device,
    shuffle: bool = False,
    save_dir: Path | None = None,
) -> pd.DataFrame:
    model.eval()
    loader = DataLoader(
        DapDataset(ds, split, args.r, args.cache_root, args.runs_root, args.cnn, args.transformer, args.sam, train=False),
        batch_size=args.batch_size,
        num_workers=0,
    )
    rows = []
    for batch in loader:
        logits = _forward_batch(model, batch, device, shuffle=shuffle)
        probs = compose_band(logits, batch["a"].to(device), batch["band"].to(device)).cpu().numpy()
        for name, pi, gi in zip(batch["name"], probs, batch["gt"].numpy()):
            pred = pi > 0.5
            if save_dir is not None:
                save_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(save_dir / f"{name}.png"), pred.astype(np.uint8) * 255)
            rows.append({"name": name, **segmentation_metrics(pred, gi)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--sam", default="vit_b")
    parser.add_argument("--cnn", default="resunet34")
    parser.add_argument("--transformer", default="segformer_b2")
    parser.add_argument("--runs-root", type=Path, default=OUTPUTS)
    parser.add_argument("--cache-root", type=Path, default=OUTPUTS / "sam_cache")
    parser.add_argument("--out-dir", type=Path, default=OUTPUTS / "dap_sam")
    parser.add_argument("--eval-targets", nargs="+", default=DEFAULT_EVAL)
    parser.add_argument("--r", type=int, default=4, help="Bề rộng dải W_r; < 0 là toàn ảnh")
    parser.add_argument("--experts", default="full", choices=["full", "none", "const"])
    parser.add_argument("--freeze-decoder", action="store_true")
    parser.add_argument("--no-tversky", action="store_true")
    parser.add_argument("--shuffle-train", action="store_true")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--thermal-max", type=int, default=1)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = pick_device(args.device)
    out = args.out_dir / args.name
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(f"train_dap_sam_{args.name}", args)

    model = DapSam(sam_type=args.sam, experts=args.experts, freeze_decoder=args.freeze_decoder).to(device)
    params = [{"params": list(model.phi.parameters()), "lr": args.lr * 10}]
    if not args.freeze_decoder:
        params.append({"params": list(model.decoder.parameters()), "lr": args.lr})
    n_train = sum(p.numel() for g in params for p in g["params"])
    log.info(f"DAP-SAM {args.name}: {n_train:,} tham số học, r={args.r}, freeze_decoder={args.freeze_decoder}, {device}")

    if args.epochs > 0:
        opt = torch.optim.AdamW(params, weight_decay=1e-4)
        train_loader = DataLoader(
            DapDataset("kvasir_seg", "train", args.r, args.cache_root, args.runs_root, args.cnn, args.transformer, args.sam, train=True),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=2,
            persistent_workers=True,
        )
        best = evaluate(model, "kvasir_seg", "val", args, device).dice.mean()
        log.info(f"epoch 0 (chưa học) val Dice = {best:.4f}")
        torch.save({"args": vars(args), "state_dict": model.state_dict(), "epoch": 0}, out / "best.pt")
        history = []
        for epoch in range(1, args.epochs + 1):
            model.train()
            t0, losses = time.time(), []
            for batch in train_loader:
                loss = loss_fn(_forward_batch(model, batch, device, shuffle=args.shuffle_train), batch, device, not args.no_tversky)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for g in params for p in g["params"]], 1.0)
                opt.step()
                losses.append(loss.item())
            val_dice = evaluate(model, "kvasir_seg", "val", args, device).dice.mean()
            history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_dice": float(val_dice), "sec": time.time() - t0})
            if val_dice > best:
                best = val_dice
                torch.save({"args": vars(args), "state_dict": model.state_dict(), "epoch": epoch}, out / "best.pt")
            state = wait_until_cool(args.thermal_max)
            log.info(f"epoch {epoch:2d} loss={history[-1]['loss']:.4f} val_dice={val_dice:.4f} (best={best:.4f}) {history[-1]['sec']:.0f}s | thermal={LEVELS[state]}")
            pd.DataFrame(history).to_csv(out / "history.csv", index=False)

        ckpt = torch.load(out / "best.pt", map_location=device)
        model.load_state_dict(ckpt["state_dict"])

    for target in args.eval_targets:
        ds, split = target.split(":")
        sub = out / f"{ds}_{split}"
        sub.mkdir(parents=True, exist_ok=True)
        df = evaluate(model, ds, split, args, device, save_dir=sub / "mask")
        df.to_csv(sub / "per_image.csv", index=False)
        log.info(f"  {target}: Dice={df.dice.mean():.4f} IoU={df.iou.mean():.4f} P={df.precision.mean():.4f} R={df.recall.mean():.4f}")


if __name__ == "__main__":
    main()
