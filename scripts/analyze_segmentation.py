"""Plot and audit the two completed Dice+BCE runs, without training models.

First import: python scripts/analyze_segmentation.py --unet-dir <run> --resnet34-dir <run>
Replot saved data: python scripts/analyze_segmentation.py
"""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.compare_experiments import load_run, summary_rows, verify_originals, compare_domains

MODELS = ("unet", "unet_resnet34")
DOMAINS = ("kvasir_seg", "cvc_clinicdb")
COLORS = ("#2878b5", "#ed7849")
GROUPS = ("small", "medium", "large")
GROUP_LABELS = ("Nhỏ: <5%", "Vừa: 5–<15%", "Lớn: ≥15%")
DEFAULT = ROOT / "report/results/analysis_new"


def bootstrap_ci(values, seed=42, draws=10000):
    """Percentile CI of the image mean; not uncertainty across training seeds/videos."""
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Bootstrap cần mảng hữu hạn, không rỗng")
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    for start in range(0, draws, 500):
        count = min(500, draws - start)
        means[start:start + count] = values[rng.integers(len(values), size=(count, len(values)))].mean(1)
    return tuple(float(v) for v in np.percentile(means, [2.5, 97.5]))


def describe(frame):
    dice_ci = bootstrap_ci(frame.dice)
    finite = frame.hd95_px[np.isfinite(frame.hd95_px)]
    return dict(n=len(frame), mean_dice=frame.dice.mean(), dice_ci_low=dice_ci[0], dice_ci_high=dice_ci[1],
        mean_iou=frame.iou.mean(), mean_precision=frame.precision.mean(), mean_recall=frame.recall.mean(),
        precision_defined=int(frame.precision.notna().sum()), recall_defined=int(frame.recall.notna().sum()),
        mean_hd95_px=frame.hd95_px.mean() if len(finite) == len(frame) else None,
        finite_mean_hd95_px=finite.mean() if len(finite) else None, hd95_finite=len(finite),
        hd95_failures=int(np.isinf(frame.hd95_px).sum()),
        prediction_empty=int(frame.pred_pixels.eq(0).sum()), no_overlap=int(frame.tp.eq(0).sum()),
        dice_below_05=int(frame.dice.lt(.5).sum()), dice_at_least_08=int(frame.dice.ge(.8).sum()),
        median_area_ratio=frame.area_ratio.median(),
        bright_background_fpr=frame.fp_bright_pixels.sum() / frame.bright_background_pixels.sum(),
        other_background_fpr=frame.fp_dark_pixels.sum() / frame.dark_background_pixels.sum())


def validate_frame(frame):
    if frame.duplicated(["model", "domain", "name"]).any():
        raise ValueError("Trùng mô hình/domain/ID")
    expected = {(m, d): 100 if d == "kvasir_seg" else 612 for m in MODELS for d in DOMAINS}
    if frame.groupby(["model", "domain"]).size().to_dict() != expected:
        raise ValueError("Cần đủ 100 Kvasir + 612 CVC cho mỗi mô hình")
    if (frame.gt_pixels <= 0).any():
        raise ValueError("Phân tích tỷ lệ diện tích này yêu cầu GT không rỗng")
    np.testing.assert_allclose(frame.gt_ratio, frame.gt_pixels / 256**2)
    np.testing.assert_allclose(frame.dice, 2 * frame.tp / (2 * frame.tp + frame.fp + frame.fn))
    np.testing.assert_allclose(frame.iou, frame.tp / (frame.tp + frame.fp + frame.fn))
    np.testing.assert_allclose(frame.precision, frame.tp / frame.pred_pixels.replace(0, np.nan), equal_nan=True)
    np.testing.assert_allclose(frame.recall, frame.tp / frame.gt_pixels)
    if frame.hd95_px.isna().any() or frame.hd95_px.lt(0).any():
        raise ValueError("HD95 không hợp lệ")
    if not np.array_equal(np.isinf(frame.hd95_px), frame.pred_pixels.eq(0)):
        raise ValueError("Quy ước HD95/ca dự đoán rỗng không khớp")
    for domain in DOMAINS:
        a, b = [frame[(frame.model == m) & (frame.domain == domain)].set_index("name").sort_index() for m in MODELS]
        pd.testing.assert_frame_equal(a[["gt_sha256", "gt_pixels"]], b[["gt_sha256", "gt_pixels"]])


def size_dashboard(frame, model, destination):
    figure, axes = plt.subplots(2, 3, figsize=(18, 10.5))
    rng = np.random.default_rng(2026)
    summary = {}
    for j, domain in enumerate(DOMAINS):
        current = frame[(frame.model == model) & (frame.domain == domain)]
        line_precision, line_recall = [], []
        for i, group in enumerate(GROUPS):
            part = current[current.size_group == group]
            stat = describe(part)
            summary[(domain, group)] = stat
            x = i + (-.19 if j == 0 else .19)
            color = COLORS[j]
            for axis, values in ((axes[0, 0], part.dice), (axes[1, 0], part.area_ratio),
                                 (axes[1, 1], part.hd95_px[np.isfinite(part.hd95_px)])):
                axis.boxplot([values], positions=[x], widths=.31, showfliers=False, manage_ticks=False,
                    patch_artist=True, boxprops=dict(facecolor=color, alpha=.17, edgecolor=color),
                    medianprops=dict(color=color), whiskerprops=dict(color=color), capprops=dict(color=color))
                axis.scatter(x + rng.uniform(-.11, .11, len(values)), values, s=9, color=color, alpha=.28)
            axes[0, 0].errorbar(x, stat["mean_dice"],
                yerr=[[stat["mean_dice"] - stat["dice_ci_low"]], [stat["dice_ci_high"] - stat["mean_dice"]]],
                fmt="D", color="black", markersize=5, capsize=3, zorder=5)
            axes[1, 1].text(x, 1.01, f"∞:{stat['hd95_failures']}", color=color, fontsize=9,
                            ha="center", transform=axes[1, 1].get_xaxis_transform())
            rate = 100 * stat["dice_below_05"] / stat["n"]
            axes[1, 2].bar(x, rate, width=.32, color=color, alpha=.9)
            axes[1, 2].bar(x, 100 * stat["no_overlap"] / stat["n"], width=.32,
                          facecolor="none", edgecolor="black", hatch="////", linewidth=.5)
            axes[1, 2].text(x, rate + 1.3, f"{rate:.1f}%\n{stat['dice_below_05']}/{stat['n']}",
                            ha="center", fontsize=9, color=color)
            line_precision.append(stat["mean_precision"])
            line_recall.append(stat["mean_recall"])
        for axis, values in ((axes[0, 1], line_recall), (axes[0, 2], line_precision)):
            axis.plot(range(3), values, "o-", color=COLORS[j], lw=2)
            for i, value in enumerate(values):
                axis.annotate(f"{value:.3f}", (i, value), xytext=(0, 11 if j == 0 else -18),
                              textcoords="offset points", ha="center", color=COLORS[j], fontsize=10)
    labels = [f"{label}\nn={summary[(DOMAINS[0], g)]['n']}/{summary[(DOMAINS[1], g)]['n']}"
              for label, g in zip(GROUP_LABELS, GROUPS)]
    titles = ("Dice từng ảnh: ◆ mean ± CI 95%", "Recall trung bình: đủ mọi ảnh",
              "Precision trung bình: ảnh có pred", "Diện tích dự đoán / GT",
              "HD95 hữu hạn (px); số ∞ ghi phía trên", "Ảnh Dice <0,5; gạch chéo: TP=0")
    for axis, title in zip(axes.flat, titles):
        axis.set_title(title, fontsize=12, pad=24 if axis is axes[1, 1] else 12)
        axis.set_xticks(range(3), labels, fontsize=10)
        axis.grid(axis="y", alpha=.2)
        axis.set_axisbelow(True)
    for axis in axes[0]:
        axis.set_ylim(-.04, 1.08)
    axes[1, 0].set_yscale("symlog", linthresh=.125, base=2)
    axes[1, 0].set_yticks([0, .125, .25, .5, 1, 2, 4, 8, 16, 32], ["0", "1/8", "1/4", "1/2", "1", "2", "4", "8", "16", "32"])
    axes[1, 0].set_ylim(bottom=0)
    axes[1, 0].axhline(1, color="black", ls="--", lw=1)
    axes[1, 0].set_ylabel("Symlog: >1 dự đoán thừa; <1 thiếu")
    axes[1, 1].set_ylim(bottom=0)
    axes[1, 2].set_ylim(0, max(10, max(s["dice_below_05"] / s["n"] * 100 for s in summary.values()) * 1.25))
    axes[1, 2].set_ylabel("% ảnh trong nhóm")
    figure.suptitle(f"{'U-Net từ đầu' if model == 'unet' else 'U-Net encoder ResNet34 pretrained'} — hiệu năng theo diện tích polyp", fontsize=17, weight="bold", y=.99)
    figure.legend(handles=[Patch(color=COLORS[0], label="Kvasir test — trong miền"),
        Patch(color=COLORS[1], label="CVC all — chuyển miền"),
        Patch(facecolor="white", edgecolor="black", hatch="////", label="TP=0: không giao GT, gồm pred rỗng")],
        loc="upper center", bbox_to_anchor=(.5, .95), ncol=3)
    figure.text(.5, .012, "n=Kvasir/CVC. CI bootstrap theo ảnh; không đo biến thiên giữa các lần train. "
                "Precision loại pred rỗng; HD95 ∞ vẫn tính là thất bại, không bị xóa khỏi thống kê.", ha="center", fontsize=10)
    figure.tight_layout(rect=(0, .045, 1, .88))
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def overview(overall, destination):
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for axis, metric, title in zip(axes, ("mean_dice", "mean_iou"), ("Mean Dice", "Mean IoU")):
        for j, model in enumerate(MODELS):
            values = [overall[(overall.model == model) & (overall.domain == d)].iloc[0][metric] for d in DOMAINS]
            bars = axis.bar(np.arange(2) + (-.18 if j == 0 else .18), values, width=.36,
                            color=COLORS[j], label="U-Net" if j == 0 else "ResUNet34 pretrained")
            axis.bar_label(bars, fmt="%.4f", padding=3)
        axis.set_xticks([0, 1], ["Kvasir test (100)", "CVC external (612)"])
        axis.set_title(title); axis.set_ylim(0, 1.08); axis.legend(); axis.grid(axis="y", alpha=.15)
    figure.tight_layout(); figure.savefig(destination, dpi=180); plt.close(figure)


def training_plot(history, configs, destination):
    figure, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    for column, model in enumerate(MODELS):
        h = history[history.model == model]
        best = configs[model]["metrics"]["kvasir_seg"]["best_epoch"]
        for row, metric in ((0, "loss"), (1, "mean_image_dice")):
            axis = axes[row, column]
            for split in ("train", "val"):
                axis.plot(h.epoch, h[f"{split}_{metric}"], label=split)
            axis.axvline(best, color="gray", ls="--", label=f"Best epoch {best}")
            axis.set_title(f"{model} — {metric}"); axis.set_xlabel("Epoch"); axis.grid(alpha=.2); axis.legend()
    figure.tight_layout(); figure.savefig(destination, dpi=180); plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unet-dir", type=Path)
    parser.add_argument("--resnet34-dir", type=Path)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if bool(args.unet_dir) != bool(args.resnet34_dir):
        parser.error("Cần cả hai thư mục run")
    if args.unet_dir:
        dirs = (args.unet_dir, args.resnet34_dir)
        data = dict(status="new_group_split", runs={k: load_run(p) for k, p in zip(("unet_kvasir", "unet_resnet34_kvasir"), dirs)})
        summary_rows(data); verify_originals(data, dirs); compare_domains(data, dirs)
        configs, frames, histories = {}, [], []
        for model, directory, key in zip(MODELS, dirs, ("unet_kvasir", "unet_resnet34_kvasir")):
            config = data["runs"][key]["run_config"]
            if config["loss_name"] != "bce_dice":
                raise ValueError("Tài liệu này chỉ phân tích hai run Dice+BCE đã hoàn tất")
            configs[model] = dict(config=config, metrics={}, environment=json.loads((directory / "environment.json").read_text()))
            for domain, folder in (("kvasir_seg", directory), ("cvc_clinicdb", directory / "cvc_clinicdb")):
                frames.append(pd.read_csv(folder / "test_per_image.csv", dtype={"name": str}).assign(model=model, domain=domain))
                configs[model]["metrics"][domain] = json.loads((folder / "test_metrics.json").read_text())
            histories.append(pd.read_csv(directory / "training_history.csv").assign(model=model))
        frame, history = pd.concat(frames, ignore_index=True), pd.concat(histories, ignore_index=True)
    else:
        frame = pd.read_csv(args.input_dir / "per_image.csv", dtype={"name": str})
        history = pd.read_csv(args.input_dir / "training_history.csv")
        configs = json.loads((args.input_dir / "runs.json").read_text(encoding="utf-8"))
    validate_frame(frame)
    frame["area_ratio"] = frame.pred_pixels / frame.gt_pixels
    frame["size_group"] = pd.cut(frame.gt_ratio, [0, .05, .15, np.inf], labels=GROUPS, right=False)
    overall, groups = [], []
    for (model, domain), part in frame.groupby(["model", "domain"]):
        overall.append(dict(model=model, domain=domain, **describe(part)))
        for group, subset in part.groupby("size_group", observed=True):
            groups.append(dict(model=model, domain=domain, size_group=str(group), **describe(subset)))
    out = args.output_dir; out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "per_image.csv", index=False); history.to_csv(out / "training_history.csv", index=False)
    (out / "runs.json").write_text(json.dumps(configs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    overall, groups = pd.DataFrame(overall), pd.DataFrame(groups)
    overall.to_csv(out / "overall.csv", index=False); groups.to_csv(out / "by_size.csv", index=False)
    overview(overall, out / "comparison.png"); training_plot(history, configs, out / "training_curves.png")
    for model in MODELS:
        size_dashboard(frame, model, out / f"{model}_by_size.png")
    print("Saved verified 4-domain summaries, 12 size groups, raw data and figures:", out)


if __name__ == "__main__":
    main()
