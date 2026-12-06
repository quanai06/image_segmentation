"""Hàm loss cho SegFormer: CrossEntropy gốc + các loss nhị phân dùng cho thí nghiệm đổi loss.

`segformer_ce_loss` tái tạo BaseDecodeHead.losses + mmseg cross_entropy:
logits (B, C, h, w) được resize bilinear về kích thước nhãn, F.cross_entropy(reduction='none',
ignore_index=255) rồi lấy trung bình trên MỌI pixel (pixel bị bỏ qua vẫn tính vào mẫu số).

Các loss nhị phân (Dice+BCE, Focal, Tversky) dùng logit một kênh z = l1 - l0 (đầu ra 2 lớp
của mô hình giữ nguyên): sigmoid(z) == softmax[:, 1], nên `predict` (argmax) không đổi và chỉ
có hàm mục tiêu thay đổi. Mọi loss đều tính trên logits đã upsample về kích thước mặt nạ.
Các loss vùng (Dice, Tversky) tính theo TỪNG ẢNH rồi lấy trung bình batch, để polyp nhỏ có
trọng số ngang polyp lớn.
"""

from collections.abc import Callable

import torch
import torch.nn.functional as F

LOSS_TYPES = ("ce", "dice_bce", "focal", "tversky")


def mask_to_label(mask: torch.Tensor) -> torch.Tensor:
    """Mặt nạ của DataLoader chung (B, 1, H, W) giá trị {0, 1} -> nhãn lớp (B, H, W) kiểu long."""
    if mask.ndim == 4:
        mask = mask[:, 0]
    return mask.round().long()


def _upsample(logits: torch.Tensor, size, align_corners: bool) -> torch.Tensor:
    if logits.shape[2:] != tuple(size):
        logits = F.interpolate(logits, size=size, mode="bilinear", align_corners=align_corners)
    return logits


def segformer_ce_loss(logits: torch.Tensor, mask: torch.Tensor, align_corners: bool = False,
                      ignore_index: int = 255, loss_weight: float = 1.0) -> torch.Tensor:
    label = mask_to_label(mask)
    logits = _upsample(logits, label.shape[1:], align_corners)
    loss = F.cross_entropy(logits, label, reduction="none", ignore_index=ignore_index)
    return loss_weight * loss.mean()


def _binary_inputs(logits: torch.Tensor, mask: torch.Tensor, align_corners: bool, ignore_index: int):
    """(z, y, valid): logit nhị phân, nhãn {0, 1} float, pixel hợp lệ — cùng dạng (B, H*W)."""
    label = mask_to_label(mask)
    logits = _upsample(logits, label.shape[1:], align_corners)
    z = (logits[:, 1] - logits[:, 0]).flatten(1) if logits.shape[1] == 2 else logits[:, 0].flatten(1)
    label = label.flatten(1)
    valid = (label != ignore_index).float()
    y = (label == 1).float()
    return z, y, valid


def _tversky_index(p: torch.Tensor, y: torch.Tensor, valid: torch.Tensor,
                   alpha: float, beta: float, smooth: float) -> torch.Tensor:
    """TI = TP / (TP + alpha FP + beta FN) theo từng ảnh. alpha = beta = 0.5 là soft Dice."""
    p, y = p * valid, y * valid
    tp = (p * y).sum(1)
    fp = (p * (1 - y)).sum(1)
    fn = ((1 - p) * y).sum(1)
    return (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)


def dice_bce_loss(logits, mask, align_corners=False, ignore_index=255,
                  bce_weight: float = 1.0, dice_weight: float = 1.0, smooth: float = 1.0) -> torch.Tensor:
    """BCE (trung bình pixel) + soft Dice loss (1 - Dice, trung bình theo ảnh)."""
    z, y, valid = _binary_inputs(logits, mask, align_corners, ignore_index)
    bce = (F.binary_cross_entropy_with_logits(z, y, reduction="none") * valid).sum() / valid.sum().clamp_min(1)
    dice = 1 - _tversky_index(torch.sigmoid(z), y, valid, 0.5, 0.5, smooth)
    return bce_weight * bce + dice_weight * dice.mean()


def focal_loss(logits, mask, align_corners=False, ignore_index=255,
               gamma: float = 2.0, alpha: float = 0.5) -> torch.Tensor:
    """Focal loss nhị phân (Lin et al. 2017), mặc định như mmseg FocalLoss: gamma 2, alpha 0.5.

    alpha = 0.5 cân bằng hai lớp, nên khác biệt so với BCE chỉ đến từ thừa số (1 - p_t)^gamma
    (giảm trọng số pixel dễ). Hằng số 2 * alpha giữ độ lớn loss như alpha = None khi alpha = 0.5.
    """
    z, y, valid = _binary_inputs(logits, mask, align_corners, ignore_index)
    bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    p = torch.sigmoid(z)
    p_t = p * y + (1 - p) * (1 - y)
    a_t = 2 * (alpha * y + (1 - alpha) * (1 - y))
    loss = a_t * (1 - p_t).pow(gamma) * bce
    return (loss * valid).sum() / valid.sum().clamp_min(1)


def tversky_loss(logits, mask, align_corners=False, ignore_index=255,
                 alpha: float = 0.3, beta: float = 0.7, smooth: float = 1.0) -> torch.Tensor:
    """1 - Tversky index (Salehi et al. 2017). alpha phạt FP, beta phạt FN; beta > alpha ưu tiên recall."""
    z, y, valid = _binary_inputs(logits, mask, align_corners, ignore_index)
    return (1 - _tversky_index(torch.sigmoid(z), y, valid, alpha, beta, smooth)).mean()


def build_loss(cfg: dict) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Hàm loss(logits, mask) từ cấu hình đã gộp (load_model_config): đọc cfg['loss']['type'].

    type: "CrossEntropyLoss" / "ce" (gốc), "dice_bce", "focal", "tversky". Tham số còn lại của
    cfg['loss'] (trừ type, use_sigmoid, khóa '_') truyền thẳng vào hàm loss tương ứng.
    """
    loss_cfg = dict(cfg["loss"])
    kind = loss_cfg.pop("type")
    kind = "ce" if kind == "CrossEntropyLoss" else kind
    loss_cfg.pop("use_sigmoid", None)
    params = {k: v for k, v in loss_cfg.items() if not k.startswith("_")}
    common = dict(align_corners=cfg["decode_head"]["align_corners"], ignore_index=cfg["common"]["ignore_index"])
    fns = {"ce": segformer_ce_loss, "dice_bce": dice_bce_loss, "focal": focal_loss, "tversky": tversky_loss}
    if kind not in fns:
        raise ValueError(f"loss.type '{kind}' không hỗ trợ; chọn một trong {LOSS_TYPES}")
    fn = fns[kind]
    return lambda logits, mask: fn(logits, mask, **common, **params)
