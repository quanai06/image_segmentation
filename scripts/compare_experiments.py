"""So sánh kết quả hiện tại; tùy chọn nhập CSV gốc của các run Kaggle mới.

python scripts/compare_experiments.py --plot
python scripts/compare_experiments.py --unet-dir <run_U-Net> --resnet34-dir <run_ResNet34>
"""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "report/results"


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_splits(path: Path) -> dict[str, str]:
    result = {}
    for row in read_csv(path):
        name = row["name"].strip()
        label = row["split"].strip()
        label = "validation" if label == "val" else label
        if not name or name in result or label not in ("train", "validation", "test"):
            raise ValueError(f"{path}: ID rỗng/trùng hoặc nhãn split không hợp lệ")
        result[name] = label
    if set(result.values()) != {"train", "validation", "test"}:
        raise ValueError(f"{path}: cần đủ ba tập không rỗng")
    return result


def compare_splits(reference: Path, candidate: Path) -> dict:
    left, right = read_splits(reference), read_splits(candidate)
    return {
        "match": left == right,
        "missing": sorted(left.keys() - right.keys()),
        "extra": sorted(right.keys() - left.keys()),
        "changed": sorted(k for k in left.keys() & right.keys() if left[k] != right[k]),
    }


def paired_results(left_path: Path, right_path: Path, expected_count: int) -> list[dict]:
    def index(path):
        rows = read_csv(path)
        if len(rows) != expected_count:
            raise ValueError(f"{path}: cần đủ {expected_count} ảnh, có {len(rows)}")
        result = {}
        for row in rows:
            name = row["name"]
            if not name or name in result:
                raise ValueError(f"{path}: ID rỗng hoặc trùng")
            for key in ("dice", "iou"):
                value = float(row[key])
                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"{path}: {key} không hợp lệ")
            result[name] = row
        return result

    left, right = index(left_path), index(right_path)
    if left.keys() != right.keys():
        raise ValueError("Hai CSV không cùng ID test; không được bỏ qua các ảnh lệch")
    rows = []
    for name in sorted(left):
        a, b = left[name], right[name]
        if "gt_pixels" in a and "gt_pixels" in b and int(a["gt_pixels"]) != int(b["gt_pixels"]):
            raise ValueError(f"Diện tích mask thật khác nhau ở {name}")
        if "gt_sha256" in a and "gt_sha256" in b and a["gt_sha256"] != b["gt_sha256"]:
            raise ValueError(f"Nội dung mask thật khác nhau ở {name}")
        rows.append(dict(
            name=name, dice_unet=float(a["dice"]), dice_resnet34=float(b["dice"]),
            delta_dice=float(b["dice"]) - float(a["dice"]),
            iou_unet=float(a["iou"]), iou_resnet34=float(b["iou"]),
            delta_iou=float(b["iou"]) - float(a["iou"]),
        ))
    return rows


def summary_rows(data: dict) -> list[dict]:
    configs = [data["runs"][k]["run_config"] for k in ("unet_kvasir", "unet_resnet34_kvasir")]
    if [c["model"] for c in configs] != ["unet", "unet_resnet34"]:
        raise ValueError("Hai cấu hình phải là unet và unet_resnet34")
    for key in ("dataset", "image_size", "threshold", "loss", "mask_resize"):
        if configs[0][key] != configs[1][key]:
            raise ValueError(f"Hai run khác giao thức ở {key}")
    for key in ("manifest_sha256", "normalization", "augmentation", "checkpoint_metric"):
        # Snapshot lịch sử có thể khác normalize; run mới phải dùng cùng giao thức.
        if data.get("status") == "new_group_split" and configs[0].get(key) != configs[1].get(key):
            raise ValueError(f"Hai run mới khác giao thức ở {key}")
    if data.get("status") == "new_group_split":
        for key in ("seed", "batch_size", "num_workers", "epochs", "learning_rate", "patience",
                    "optimizer", "image_resize", "source_sha256", "cvc_manifest_sha256"):
            if key not in configs[0] or key not in configs[1] or configs[0][key] != configs[1][key]:
                raise ValueError(f"Hai run mới thiếu hoặc khác thiết lập ở {key}")
        if configs[0]["pretrained"] or not configs[1]["pretrained"]:
            raise ValueError("Cần U-Net random và encoder ResNet34 pretrained")
    result = []
    for key in ("unet_kvasir", "unet_resnet34_kvasir"):
        run = data["runs"][key]
        config, test, scores = (run[k] for k in ("run_config", "test_metrics", "test_analysis_summary"))
        if scores["test_images"] != test["test_samples"]:
            raise ValueError(f"{key}: số ảnh test không khớp")
        for metric in ("dice", "iou"):
            if abs(scores[f"global_{metric}"] - test[f"test_{metric}"]) > 1e-6:
                raise ValueError(f"{key}: metric gộp không khớp")
        result.append(dict(
            model=config["model"], parameters=config["parameters"],
            normalization=config["normalization"], pretrained=config["pretrained"],
            best_epoch=test["best_epoch"], epochs_completed=config["epochs_completed"],
            best_validation_dice=test["best_validation_dice"], test_loss=test["test_loss"],
            global_dice=scores["global_dice"], global_iou=scores["global_iou"],
            mean_image_dice=scores["mean_image_dice"], mean_image_iou=scores["mean_image_iou"],
            median_image_dice=scores["median_image_dice"], test_images=scores["test_images"],
            train_seconds_logged=config["train_seconds_logged"],
        ))
    if result[0]["test_images"] != result[1]["test_images"]:
        raise ValueError("Hai run khác số ảnh test")
    return result


def load_run(directory: Path) -> dict:
    """Đọc trực tiếp output lần train mới, không áp số liệu lịch sử vào run mới."""
    config = json.loads((directory / "run_config.json").read_text(encoding="utf-8"))
    scores = json.loads((directory / "test_metrics.json").read_text(encoding="utf-8"))
    history = read_csv(directory / "training_history.csv")
    config = dict(config, epochs_completed=len(history),
                  train_seconds_logged=sum(float(row["seconds"]) for row in history))
    test = dict(best_epoch=scores["best_epoch"], best_validation_dice=scores["best_validation_dice"],
                test_loss=scores["loss"], test_dice=scores["global_dice"], test_iou=scores["global_iou"],
                test_samples=scores["test_images"])
    split_rows = sorted(read_splits(directory / "split_manifest.csv").items())
    # Dùng cùng biểu diễn chuẩn với notebook, không phụ thuộc thứ tự CSV.
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["name", "split"])
    writer.writerows(split_rows)
    fingerprint = hashlib.sha256(stream.getvalue().encode("utf-8")).hexdigest()
    if fingerprint != config["split_sha256"] or fingerprint != scores["split_sha256"]:
        raise ValueError(f"{directory}: split hiện tại khác split lúc train/test")
    run = dict(run_config=config, test_metrics=test, test_analysis_summary=scores, training_history=history)
    run["domains"] = {}
    for domain, folder in (("kvasir_seg", directory), ("cvc_clinicdb", directory / "cvc_clinicdb")):
        if not (folder / "test_metrics.json").exists():
            continue
        details = {"metrics": json.loads((folder / "test_metrics.json").read_text(encoding="utf-8"))}
        for name in ("test_by_size", "test_by_border", "test_error_frequency"):
            if (folder / f"{name}.csv").exists():
                details[name] = read_csv(folder / f"{name}.csv")
        run["domains"][domain] = details
    for name in ("environment", "data_provenance"):
        if (directory / f"{name}.json").exists():
            run[name] = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
    return run


def verify_originals(data: dict, directories: tuple[Path, Path]) -> list[dict]:
    """Chỉ dùng CSV đầy đủ do người dùng tải từ Kaggle, không dùng preview."""
    a, b = directories
    split_paths = [p / "split_manifest.csv" for p in directories]
    if not compare_splits(*split_paths)["match"]:
        raise ValueError("Hai run khác ID train/validation/test")
    mapping = read_splits(split_paths[0])
    counts = {label: sum(v == label for v in mapping.values()) for label in ("train", "validation", "test")}
    if counts != {"train": 800, "validation": 100, "test": 100}:
        raise ValueError("Split Kvasir-SEG cần 800/100/100 ảnh")
    rows = paired_results(a / "test_per_image.csv", b / "test_per_image.csv", counts["test"])
    if {r["name"] for r in rows} != {name for name, label in mapping.items() if label == "test"}:
        raise ValueError("ID kết quả từng ảnh không trùng ID test trong split manifest")
    for key, suffix in (("unet_kvasir", "unet"), ("unet_resnet34_kvasir", "resnet34")):
        scores = data["runs"][key]["test_analysis_summary"]
        for metric in ("dice", "iou"):
            mean = sum(r[f"{metric}_{suffix}"] for r in rows) / len(rows)
            if abs(mean - scores[f"mean_image_{metric}"]) > 1e-6:
                raise ValueError(f"CSV {suffix} không khớp snapshot {metric}; kiểm tra checkpoint/threshold")
    return rows


def plot_comparison(rows: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    keys = ["global_dice", "global_iou", "mean_image_dice", "mean_image_iou"]
    labels = ["Global Dice", "Global IoU", "Mean image Dice", "Mean image IoU"]
    figure, axis = plt.subplots(figsize=(10, 4.5))
    for offset, row, label in ((-0.18, rows[0], "U-Net scratch"), (0.18, rows[1], "U-Net ResNet34 pretrained")):
        bars = axis.bar([i + offset for i in range(4)], [row[k] for k in keys], width=0.36, label=label)
        axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    axis.set_xticks(range(4), labels)
    axis.set_ylim(0, 1.1)
    axis.set_ylabel("Score")
    axis.legend(loc="upper center", ncol=2)
    figure.tight_layout()
    figure.savefig(out / "comparison.png", dpi=160)
    plt.close(figure)


def validate_domain(folder: Path, config: dict, expected_ids: set, domain: str) -> dict:
    """Đối chiếu summary với toàn bộ CSV, không chỉ tin điểm đã in trong notebook."""
    scores = json.loads((folder / "test_metrics.json").read_text(encoding="utf-8"))
    images = read_csv(folder / "test_per_image.csv")
    names = [row["name"] for row in images]
    if set(names) != expected_ids or len(names) != len(expected_ids):
        raise ValueError(f"{folder}: không đủ đúng các ID test của domain")
    for key, expected in (("domain", domain), ("test_images", len(expected_ids)),
                          ("split_sha256", config["split_sha256"]),
                          ("loss_name", config["loss_name"]), ("threshold", config["threshold"]),
                          ("checkpoint_metric", config["checkpoint_metric"])):
        if scores.get(key) != expected:
            raise ValueError(f"{folder}: metric không khớp cấu hình ở {key}")
    ids_hash = hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()
    gt_hash = hashlib.sha256("\n".join(
        f"{row['name']}:{row['gt_sha256']}" for row in sorted(images, key=lambda row: row["name"])
    ).encode()).hexdigest()
    if ids_hash != scores["test_ids_sha256"] or gt_hash != scores["test_gt_sha256"]:
        raise ValueError(f"{folder}: hash ID/mask khác summary")
    totals = dict(tp=0, fp=0, fn=0)
    for row in images:
        tp, fp, fn = (int(row[key]) for key in totals)
        if min(tp, fp, fn) < 0 or int(row["gt_pixels"]) != tp + fn:
            raise ValueError(f"{folder}: pixel counts không hợp lệ")
        expected = {"dice": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.,
                    "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.}
        for metric, value in expected.items():
            if not math.isfinite(float(row[metric])) or abs(value - float(row[metric])) > 1e-6:
                raise ValueError(f"{folder}: {metric} không khớp TP/FP/FN")
        for key in totals:
            totals[key] += int(row[key])
    tp, fp, fn = (totals[key] for key in totals)
    for metric, global_value in (("dice", 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.),
                                 ("iou", tp / (tp + fp + fn) if tp + fp + fn else 1.)):
        mean = sum(float(row[metric]) for row in images) / len(images)
        if (not math.isfinite(scores[f"mean_image_{metric}"])
                or not math.isfinite(scores[f"global_{metric}"])
                or abs(mean - scores[f"mean_image_{metric}"]) > 1e-6
                or abs(global_value - scores[f"global_{metric}"]) > 1e-6):
            raise ValueError(f"{folder}: CSV và summary {metric} không khớp")
    return scores


def compare_domains(data: dict, directories: tuple[Path, Path]):
    """Hai mô hình, cùng checkpoint trong mỗi run, hai domain tách biệt."""
    rows, paired = [], {}
    for domain, subfolder, manifest in (
        ("kvasir_seg", "", "kvasir_seg_manifest.csv"),
        ("cvc_clinicdb", "cvc_clinicdb", "cvc_clinicdb_manifest.csv"),
    ):
        manifest_path = ROOT / "data/metadata" / manifest
        expected_ids = ({k for k, v in read_splits(directories[0] / "split_manifest.csv").items() if v == "test"}
                        if domain == "kvasir_seg" else {r["name"] for r in read_csv(manifest_path)})
        results = []
        for run_name, directory in zip(("unet_kvasir", "unet_resnet34_kvasir"), directories):
            run = data["runs"][run_name]
            config = run["run_config"]
            manifest_key = "manifest_sha256" if domain == "kvasir_seg" else "cvc_manifest_sha256"
            if config[manifest_key] != hashlib.sha256(manifest_path.read_bytes()).hexdigest():
                raise ValueError(f"{directory}: manifest khác bản của nhóm")
            metrics = validate_domain(directory / subfolder, config, expected_ids, domain)
            source = run["test_analysis_summary"]
            for key in ("best_epoch", "checkpoint_sha256", "best_validation_dice"):
                if key not in source or metrics.get(key) != source[key]:
                    raise ValueError(f"{directory}: hai domain không dùng cùng checkpoint ở {key}")
            if not source["checkpoint_sha256"]:
                raise ValueError(f"{directory}: thiếu hash checkpoint")
            results.append(metrics)
            rows.append(dict(model=config["model"], domain=domain, test_images=metrics["test_images"],
                best_epoch=metrics["best_epoch"],
                **{key: metrics[key] for key in ("mean_image_dice", "mean_image_iou", "global_dice", "global_iou")}))
        for key in ("test_ids_sha256", "test_gt_sha256", "hd95_policy"):
            if results[0][key] != results[1][key]:
                raise ValueError(f"Hai mô hình đánh giá khác dữ liệu/quy tắc ở {domain}: {key}")
        paired[domain] = paired_results(directories[0] / subfolder / "test_per_image.csv",
                                        directories[1] / subfolder / "test_per_image.csv", len(expected_ids))
    return rows, paired


def export_domain_comparison(rows: list[dict], paired: dict, out: Path, *, plot=False):
    write_csv(out / "domain_comparison.csv", rows)
    write_csv(out / "paired_cvc_image_comparison.csv", paired["cvc_clinicdb"])
    gaps = []
    lines = ["# So sánh U-Net và U-Net encoder ResNet34 pretrained", "",
        "Train trên 800 ảnh Kvasir; chọn checkpoint bằng mean Dice trên 100 ảnh validation Kvasir. "
        "Cùng checkpoint của mỗi run được test trên 100 ảnh Kvasir và toàn bộ 612 ảnh CVC.", "",
        "Dice và IoU chính là trung bình theo ảnh, thang 0–1, tại 256×256. Hai domain được báo cáo riêng.", "",
        "| Domain | Mô hình | N | Mean Dice | Mean IoU |", "|---|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['domain']} | {row['model']} | {row['test_images']} | "
                     f"{row['mean_image_dice']:.4f} | {row['mean_image_iou']:.4f} |")
    lines += ["", "Chênh lệch dưới đây = ResNet34 pretrained − U-Net, tính bằng điểm phần trăm.", ""]
    for domain in ("kvasir_seg", "cvc_clinicdb"):
        a, b = [r for r in rows if r["domain"] == domain]
        lines.append(f"- {domain}: Dice {100 * (b['mean_image_dice'] - a['mean_image_dice']):+.2f}; "
                     f"IoU {100 * (b['mean_image_iou'] - a['mean_image_iou']):+.2f}. "
                     f"Dice tăng trên {sum(r['delta_dice'] > 1e-12 for r in paired[domain])}/{len(paired[domain])} ảnh, "
                     f"giảm trên {sum(r['delta_dice'] < -1e-12 for r in paired[domain])} ảnh, "
                     f"hòa trên {sum(abs(r['delta_dice']) <= 1e-12 for r in paired[domain])} ảnh.")
    for model in ("unet", "unet_resnet34"):
        a, b = [r for r in rows if r["model"] == model]
        gaps.append(dict(model=model, dice_drop=a["mean_image_dice"] - b["mean_image_dice"],
                         iou_drop=a["mean_image_iou"] - b["mean_image_iou"]))
    write_csv(out / "domain_gaps.csv", gaps)
    lines += ["", "`domain_gaps.csv`: điểm Kvasir − điểm CVC; giá trị dương là giảm điểm khi chuyển miền. "
        "Hai dataset khác độ khó; chênh lệch này không xác định riêng nguyên nhân chuyển miền.", "",
        "Đây là so sánh hai cấu hình trên một seed. Khác biệt bao gồm cả kiến trúc encoder và pretraining; "
        "chưa tách riêng tác động pretraining và chưa đánh giá biến thiên giữa nhiều seed. "
        "Không kết luận điều kiện thường đúng/sai chỉ từ điểm trung bình: cần đọc bảng nhóm, FP/FN và ảnh cùng ID.", ""]
    (out / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    if plot:
        from matplotlib import pyplot as plt
        figure, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for axis, domain in zip(axes, ("kvasir_seg", "cvc_clinicdb")):
            domain_rows = [r for r in rows if r["domain"] == domain]
            for offset, row in zip((-.18, .18), domain_rows):
                bars = axis.bar([offset, 1 + offset], [row["mean_image_dice"], row["mean_image_iou"]],
                                width=.36, label=row["model"])
                axis.bar_label(bars, fmt="%.3f", padding=3)
            axis.set_xticks([0, 1], ["Mean Dice", "Mean IoU"])
            axis.set_title(f"{domain} (N={domain_rows[0]['test_images']})")
            axis.set_ylim(0, 1.12)
            axis.legend()
        figure.tight_layout()
        figure.savefig(out / "domain_comparison.png", dpi=160)
        plt.close(figure)


def compare_saved_domains(data: dict, directory: Path):
    """Dựng lại bảng từ kết quả đã lưu, không cần dataset hoặc train lại."""
    if data.get("status") != "new_group_split":
        raise ValueError("Cần kết quả split nhóm hiện tại; số liệu split cũ chỉ giữ trong bản lưu trữ")
    rows, pairs = [], {}
    for domain, filename, count in (("kvasir_seg", "paired_image_comparison.csv", 100),
                                     ("cvc_clinicdb", "paired_cvc_image_comparison.csv", 612)):
        paired = read_csv(directory / filename)
        names = [row["name"] for row in paired]
        reference = ({name for name in (ROOT / "data/splits/kvasir_seg/test.txt").read_text().splitlines() if name}
                     if domain == "kvasir_seg" else
                     {row["name"] for row in read_csv(ROOT / "data/metadata/cvc_clinicdb_manifest.csv")})
        if len(names) != count or set(names) != reference:
            raise ValueError(f"{domain}: CSV đã lưu không có đúng ID test")
        pairs[domain] = [{key: value if key == "name" else float(value) for key, value in row.items()}
                         for row in paired]
        for run_name, suffix in (("unet_kvasir", "unet"), ("unet_resnet34_kvasir", "resnet34")):
            run = data["runs"][run_name]
            metrics = run["domains"][domain]["metrics"]
            if metrics["domain"] != domain or metrics["test_images"] != count:
                raise ValueError(f"{domain}: summary đã lưu sai domain/số ảnh")
            for metric in ("dice", "iou"):
                values = [row[f"{metric}_{suffix}"] for row in pairs[domain]]
                if (not all(math.isfinite(value) and 0 <= value <= 1 for value in values)
                        or abs(sum(values) / count - metrics[f"mean_image_{metric}"]) > 1e-6):
                    raise ValueError(f"{domain}: summary và CSV {metric} đã lưu không khớp")
                for pair in pairs[domain]:
                    delta = pair[f"{metric}_resnet34"] - pair[f"{metric}_unet"]
                    if abs(pair[f"delta_{metric}"] - delta) > 1e-6:
                        raise ValueError(f"{domain}: delta {metric} đã lưu không đúng")
            rows.append(dict(model=run["run_config"]["model"], domain=domain, test_images=count,
                best_epoch=metrics["best_epoch"],
                **{key: metrics[key] for key in ("mean_image_dice", "mean_image_iou", "global_dice", "global_iou")}))
    return rows, pairs


def compare_losses(root: Path, *, allow_partial=False) -> list[dict]:
    """Ma trận hai kiến trúc x ba loss x hai domain; chỉ đọc output thật."""
    expected_loss = {"bce_dice", "focal", "tversky"}
    found = {}
    team_split = {}
    for label, filename in (("train", "train"), ("validation", "val"), ("test", "test")):
        names = (ROOT / f"data/splits/kvasir_seg/{filename}.txt").read_text(encoding="utf-8").splitlines()
        team_split.update({name: label for name in names if name})
    for path in root.rglob("run_config.json"):
        config = json.loads(path.read_text(encoding="utf-8"))
        key = (config["model"], config.get("loss_name", "bce_dice"))
        if key[0] not in ("unet", "unet_resnet34") or key[1] not in expected_loss:
            continue
        if key in found:
            raise ValueError(f"Hai run cho {key}; chọn root chỉ chứa một seed/budget")
        found[key] = (path.parent, config)
    expected = {(model, loss) for model in ("unet", "unet_resnet34") for loss in expected_loss}
    if not found or (set(found) != expected and not allow_partial):
        raise ValueError("Cần đủ 6 run: 2 kiến trúc x 3 loss trong --loss-root; --allow-partial chỉ để kiểm kê kết quả hiện có")
    reference = None
    initializations = {}
    rows, domain_hashes = [], {}
    for (model, loss), (directory, config) in sorted(found.items()):
        if read_splits(directory / "split_manifest.csv") != team_split:
            raise ValueError(f"{directory}: không dùng split chung của nhóm")
        controlled = {k: config[k] for k in (
            "seed", "image_size", "batch_size", "num_workers", "epochs", "learning_rate", "patience",
            "manifest_sha256", "split_sha256", "normalization", "augmentation", "threshold", "checkpoint_metric",
            "optimizer", "mask_resize", "image_resize", "source_sha256", "cvc_manifest_sha256")}
        if reference is not None and controlled != reference:
            raise ValueError("Thiết lập train/split không đồng nhất giữa các run")
        reference = controlled
        if model in initializations and initializations[model] != config["initialization_sha256"]:
            raise ValueError(f"{model}: ba loss không bắt đầu từ cùng trọng số")
        initializations[model] = config["initialization_sha256"]
        local_run = load_run(directory)  # Kiểm tra hash split gắn với checkpoint/test.
        if config["pretrained"] != (model == "unet_resnet34"):
            raise ValueError(f"{model}: sai cấu hình random/pretrained")
        required_spec = {"bce_dice": {"name": loss, "bce_weight": .5, "dice_weight": .5, "eps": 1e-7},
                         "focal": {"name": loss, "alpha": .25, "gamma": 2., "reduction": "mean"},
                         "tversky": {"name": loss, "alpha_fp": .3, "beta_fn": .7, "eps": 1e-7}}[loss]
        if config["loss"] != required_spec:
            raise ValueError(f"{directory}: công thức/tham số loss khác thiết kế đã chốt")
        for domain, folder, count in (("kvasir_seg", directory, 100), ("cvc_clinicdb", directory / "cvc_clinicdb", 612)):
            manifest = ROOT / ("data/metadata/kvasir_seg_manifest.csv" if domain == "kvasir_seg"
                               else "data/metadata/cvc_clinicdb_manifest.csv")
            manifest_key = "manifest_sha256" if domain == "kvasir_seg" else "cvc_manifest_sha256"
            if hashlib.sha256(manifest.read_bytes()).hexdigest() != config[manifest_key]:
                raise ValueError(f"{directory}: manifest khác bản nhóm")
            expected_ids = ({name for name, split in team_split.items() if split == "test"}
                            if domain == "kvasir_seg" else {r["name"] for r in read_csv(manifest)})
            metrics = validate_domain(folder, config, expected_ids, domain)
            source = local_run["test_analysis_summary"]
            for key in ("best_epoch", "checkpoint_sha256", "best_validation_dice"):
                if key not in source or metrics.get(key) != source[key]:
                    raise ValueError("External test không dùng cùng checkpoint với in-domain test")
            identity = (metrics["test_ids_sha256"], metrics["test_gt_sha256"], metrics["hd95_policy"])
            if domain in domain_hashes and identity != domain_hashes[domain]:
                raise ValueError("Các run dùng khác ID/mask/domain hoặc chính sách HD95")
            domain_hashes[domain] = identity
            rows.append(dict(model=model, loss=loss, domain=domain, test_images=count, best_epoch=metrics["best_epoch"],
                **{k: metrics[k] for k in ("mean_image_dice", "mean_image_iou", "mean_precision", "mean_recall",
                    "global_precision", "global_recall", "precision_defined", "recall_defined",
                    "mean_hd95_px", "hd95_failures", "finite_mean_hd95_px")}))
    return rows


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=RESULTS / "experiments.json")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--unet-dir", type=Path, help="thư mục kết quả gốc tải từ Kaggle")
    parser.add_argument("--resnet34-dir", type=Path, help="thư mục kết quả gốc tải từ Kaggle")
    parser.add_argument("--loss-root", type=Path, help="thư mục chứa đủ 6 run loss và external CVC")
    parser.add_argument("--allow-partial", action="store_true", help="kiểm kê run loss hiện có, không coi thiếu kết quả là đã hoàn tất")
    args = parser.parse_args()
    if args.loss_root:
        if args.unet_dir or args.resnet34_dir:
            parser.error("Dùng --loss-root riêng cho ma trận loss")
        rows = compare_losses(args.loss_root, allow_partial=args.allow_partial)
        out = args.output_dir or RESULTS / "loss_ablation"
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / "loss_domains.csv", rows)
        gaps = []
        available = {(row["model"], row["loss"]) for row in rows}
        for model, loss in sorted(available):
            source = next(r for r in rows if r["model"] == model and r["loss"] == loss and r["domain"] == "kvasir_seg")
            target = next(r for r in rows if r["model"] == model and r["loss"] == loss and r["domain"] == "cvc_clinicdb")
            gaps.append(dict(model=model, loss=loss,
                dice_drop=source["mean_image_dice"] - target["mean_image_dice"],
                iou_drop=source["mean_image_iou"] - target["mean_image_iou"],
                hd95_increase=None if source["mean_hd95_px"] is None or target["mean_hd95_px"] is None
                    else target["mean_hd95_px"] - source["mean_hd95_px"]))
        write_csv(out / "domain_gaps.csv", gaps)
        missing = sorted({(model, loss) for model in ("unet", "unet_resnet34")
                          for loss in ("bce_dice", "focal", "tversky")} - available)
        status = dict(complete=not missing, completed_training_runs=len(available), required_training_runs=6,
                      evaluated_model_loss_domains=len(rows), missing_runs=[dict(model=m, loss=l) for m, l in missing])
        (out / "study_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Đã kiểm tra {len(available)}/6 run, xuất {len(rows)} hàng domain/loss:", out)
        if missing:
            print("CHƯA HOÀN TẤT; còn thiếu:", missing)
        return
    if args.allow_partial:
        parser.error("--allow-partial chỉ dùng cùng --loss-root")
    if bool(args.unet_dir) != bool(args.resnet34_dir):
        parser.error("Cần truyền cả --unet-dir và --resnet34-dir")
    if args.unet_dir:
        data = {"status": "new_group_split", "runs": {
            "unet_kvasir": load_run(args.unet_dir), "unet_resnet34_kvasir": load_run(args.resnet34_dir),
        }}
        # Kiểm tra với split nhóm đã chốt, không chỉ kiểm tra hai run giống nhau.
        reference = {}
        for label, filename in (("train", "train"), ("validation", "val"), ("test", "test")):
            names = (ROOT / f"data/splits/kvasir_seg/{filename}.txt").read_text(encoding="utf-8").splitlines()
            reference.update({name: label for name in names if name})
        if read_splits(args.unet_dir / "split_manifest.csv") != reference:
            raise ValueError("Run U-Net không dùng split gốc của nhóm")
        paired = verify_originals(data, (args.unet_dir, args.resnet34_dir))
        domain_rows, domain_pairs = compare_domains(data, (args.unet_dir, args.resnet34_dir))
    else:
        data = json.loads(args.data.read_text(encoding="utf-8"))
        domain_rows, domain_pairs = compare_saved_domains(data, args.data.parent)
        paired = domain_pairs["kvasir_seg"]
    rows = summary_rows(data)
    output_dir = args.output_dir or RESULTS
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "comparison.csv", rows)
    if args.plot:
        plot_comparison(rows, output_dir)
    export_domain_comparison(domain_rows, domain_pairs, output_dir, plot=args.plot)
    write_csv(output_dir / "paired_image_comparison.csv", paired)
    (output_dir / "experiments.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("PASS: kết quả split nhóm hiện tại, đủ 100 ảnh Kvasir và 612 ảnh CVC")
    print("Số ảnh Kvasir Dice tăng:", sum(r["delta_dice"] > 1e-12 for r in paired))
    print("Số ảnh Kvasir Dice giảm:", sum(r["delta_dice"] < -1e-12 for r in paired))
    print("Kết quả:", output_dir)


if __name__ == "__main__":
    main()
