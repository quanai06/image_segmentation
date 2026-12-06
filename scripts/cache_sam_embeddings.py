"""Cache bản đồ đặc trưng ảnh E của SAM Image Encoder một lần cho mỗi ảnh.

Dùng cho huấn luyện và đánh giá DAP-SAM mà không phải chạy lại ViT ở mỗi epoch.

Chạy từ gốc repo:
    python scripts/cache_sam_embeddings.py --targets kvasir_seg:train kvasir_seg:val kvasir_seg:test cvc_clinicdb:all
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medseg.data.io import read_image  # noqa: E402
from medseg.data.splits import load_split  # noqa: E402
from medseg.paths import DATA, OUTPUTS, from_root  # noqa: E402
from medseg.sam import load_sam  # noqa: E402
from medseg.utils.logging import get_logger, setup_logging  # noqa: E402
from medseg.utils.thermal import LEVELS, wait_until_cool  # noqa: E402
from segment_anything import SamPredictor  # noqa: E402

log = get_logger()
THERMAL_EVERY = 50


def cache_dir(root: Path, sam: str, dataset: str) -> Path:
    return root / sam / dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sam", default="vit_b")
    parser.add_argument("--targets", nargs="+", required=True, help="Danh sách <dataset>:<split>")
    parser.add_argument("--cache-root", type=Path, default=OUTPUTS / "sam_cache")
    parser.add_argument("--device", default=None)
    parser.add_argument("--thermal-max", type=int, default=1)
    args = parser.parse_args()
    setup_logging(f"cache_sam_embeddings_{args.sam}", args)

    predictor = SamPredictor(load_sam(args.sam, args.device))
    for target in args.targets:
        ds, split = target.split(":")
        manifest = pd.read_csv(DATA / "metadata" / f"{ds}_manifest.csv", dtype={"name": str}).set_index("name")
        out = cache_dir(args.cache_root, args.sam, ds)
        out.mkdir(parents=True, exist_ok=True)
        todo = [n for n in load_split(ds, split) if not (out / f"{n}.pt").exists()]
        log.info(f"{target}: {len(todo)} ảnh cần mã hóa -> {out}")
        for i, name in enumerate(tqdm(todo, desc=target)):
            if i and i % THERMAL_EVERY == 0:
                state = wait_until_cool(args.thermal_max)
                log.info(f"  {i}/{len(todo)} ảnh, nhiệt mức {state} ({LEVELS[state]})")
            with torch.no_grad():
                predictor.set_image(read_image(from_root(manifest.loc[name, "raw_image"])))
            torch.save(
                {
                    "features": predictor.features.half().cpu(),
                    "original_size": predictor.original_size,
                    "input_size": predictor.input_size,
                },
                out / f"{name}.pt",
            )


if __name__ == "__main__":
    main()
