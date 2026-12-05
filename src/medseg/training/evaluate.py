"""Đánh giá theo metric gốc của SegFormer (mIoU của mmseg), kèm Dice/IoU lớp tổn thương.

mmseg cộng dồn diện tích giao/hợp của từng lớp trên toàn bộ tập rồi mới chia (không lấy
trung bình theo ảnh). `evaluate` dùng cách này để chọn checkpoint giống bản gốc, kèm
precision/recall cộng dồn của lớp tổn thương.

`evaluate_full` (đánh giá cuối) thêm metric theo TỪNG ẢNH rồi lấy trung bình: Dice, IoU,
precision, recall, HD95 — không bị polyp lớn chi phối như số cộng dồn.
"""

import math

import cv2
import numpy as np
import torch

from medseg.training.losses import mask_to_label


def intersect_and_union(pred: torch.Tensor, label: torch.Tensor, num_classes: int,
                        ignore_index: int = 255) -> dict[str, torch.Tensor]:
    """Diện tích giao, hợp, dự đoán, nhãn của từng lớp cho một batch (như mmseg.intersect_and_union)."""
    valid = label != ignore_index
    pred, label = pred[valid], label[valid]
    intersect = pred[pred == label]
    area_intersect = torch.bincount(intersect, minlength=num_classes)[:num_classes]
    area_pred = torch.bincount(pred, minlength=num_classes)[:num_classes]
    area_label = torch.bincount(label, minlength=num_classes)[:num_classes]
    area_union = area_pred + area_label - area_intersect
    return {"intersect": area_intersect, "union": area_union, "pred": area_pred, "label": area_label}


def summarize(totals: dict[str, torch.Tensor]) -> dict[str, float]:
    """mIoU, aAcc, IoU từng lớp và Dice/IoU lớp tổn thương (lớp 1) từ diện tích cộng dồn."""
    inter, union = totals["intersect"].double(), totals["union"].double()
    pred, label = totals["pred"].double(), totals["label"].double()
    iou = inter / union  # lớp không xuất hiện -> nan, bị bỏ qua khi lấy trung bình như np.nanmean
    out = {
        "aAcc": float(inter.sum() / label.sum()),
        "mIoU": float(torch.nanmean(iou)),
    }
    for c, v in enumerate(iou.tolist()):
        out[f"IoU.{c}"] = v
    if len(iou) == 2:
        out["fg_IoU"] = float(iou[1])
        out["fg_Dice"] = float(2 * inter[1] / (pred[1] + label[1]))
        out["fg_Precision"] = float(inter[1] / pred[1]) if pred[1] > 0 else float("nan")
        out["fg_Recall"] = float(inter[1] / label[1])
    return out


def _surface(m: np.ndarray) -> np.ndarray:
    return m & ~cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT,
                          borderValue=0).astype(bool)


def hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    """HD95 đối xứng (pixel): max của phân vị 95 khoảng cách biên theo hai chiều. Một mặt nạ rỗng -> nan."""
    if not pred.any() or not gt.any():
        return float("nan")
    sp, sg = _surface(pred), _surface(gt)
    to_g = cv2.distanceTransform((~sg).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    to_p = cv2.distanceTransform((~sp).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return float(max(np.percentile(to_g[sp], 95), np.percentile(to_p[sg], 95)))


def per_image_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """Metric một ảnh từ mặt nạ bool (H, W)."""
    tp, fp, fn = int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())
    return {
        "gt_frac": float(gt.mean()), "tp": tp, "fp": fp, "fn": fn,
        "dice": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0,
        "iou": tp / (tp + fp + fn) if (tp + fp + fn) else 1.0,
        "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
        "recall": tp / (tp + fn) if (tp + fn) else float("nan"),
        "hd95": hd95(pred, gt),
        "empty_pred": float(not pred.any() and gt.any()),
    }


def summarize_per_image(rows: list[dict[str, float]], image_size: int) -> dict[str, float]:
    """Trung bình theo ảnh. HD95 của ảnh bỏ sót hẳn (dự đoán rỗng) tính bằng đường chéo ảnh (phạt tối đa)."""
    diag = math.hypot(image_size, image_size)
    def col(k):
        return np.array([r[k] for r in rows], float)
    hd = col("hd95")
    hd_pen = np.where(np.isnan(hd) & (col("empty_pred") > 0), diag, hd)
    return {
        "img_Dice": float(np.mean(col("dice"))),
        "img_IoU": float(np.mean(col("iou"))),
        "img_Precision": float(np.nanmean(col("precision"))),  # ảnh dự đoán rỗng: không có precision
        "img_Recall": float(np.nanmean(col("recall"))),
        "HD95_mean": float(np.nanmean(hd_pen)),
        "HD95_median": float(np.nanmedian(hd_pen)),
        "n_images": len(rows),
        "n_empty_pred": int(col("empty_pred").sum()),
    }


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader, device: torch.device, num_classes: int,
             ignore_index: int = 255) -> dict[str, float]:
    """Chạy suy luận 'whole' trên cả loader và trả về metric kiểu mmseg."""
    model.eval()
    totals = None
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        label = mask_to_label(batch["mask"]).to(device)
        pred = model.predict(image)
        areas = intersect_and_union(pred, label, num_classes, ignore_index)
        totals = areas if totals is None else {k: totals[k] + areas[k] for k in totals}
    if totals is None:
        raise ValueError("Loader đánh giá rỗng")
    return summarize({k: v.cpu() for k, v in totals.items()})


@torch.no_grad()
def evaluate_full(model: torch.nn.Module, loader, device: torch.device, num_classes: int,
                  ignore_index: int = 255) -> tuple[dict[str, float], list[dict]]:
    """Metric cộng dồn kiểu mmseg + metric theo từng ảnh (Dice, IoU, P, R, HD95).

    Trả về (tóm tắt, danh sách từng ảnh có khóa 'name')."""
    model.eval()
    totals, rows, size = None, [], None
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        label = mask_to_label(batch["mask"]).to(device)
        pred = model.predict(image)
        areas = intersect_and_union(pred, label, num_classes, ignore_index)
        totals = areas if totals is None else {k: totals[k] + areas[k] for k in totals}
        p_np, g_np = (pred == 1).cpu().numpy(), (label == 1).cpu().numpy()
        size = p_np.shape[-1]
        for name, p, g in zip(batch["name"], p_np, g_np):
            rows.append({"name": name, **per_image_metrics(p, g)})
    if totals is None:
        raise ValueError("Loader đánh giá rỗng")
    out = summarize({k: v.cpu() for k, v in totals.items()})
    out.update(summarize_per_image(rows, size))
    return out, rows
