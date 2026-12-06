"""DAP-SAM (Disagreement-Aware Prompting for SAM).

Giữ đóng băng hoàn toàn mô hình nền SAM (Image Encoder, Prompt Encoder, Mask Decoder)
và chỉ huấn luyện nhánh mã hóa gợi ý bất đồng Phi (21,168 tham số, khởi tạo bằng 0)
từ bộ ba kênh [p_c, p_t, |p_c - p_t|], sau đó giới hạn miền cập nhật mặt nạ trong dải
biên hình thái W_r (mặc định r = 4 px) quanh vùng bất đồng và biên của A hợp B.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from segment_anything.modeling.common import LayerNorm2d

from medseg.sam import load_sam


def to_sam_frame(x: np.ndarray, input_size: tuple[int, int]) -> np.ndarray:
    """Đưa bản đồ (C, H, W) về lưới 256 x 256 tương ứng khung đệm 1024 x 1024 của SAM."""
    h, w = input_size
    out = []
    for c in x:
        canvas = np.zeros((1024, 1024), np.float32)
        canvas[:h, :w] = cv2.resize(c.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        out.append(cv2.resize(canvas, (256, 256), interpolation=cv2.INTER_AREA))
    return np.stack(out)


def boundary_band(a: np.ndarray, b: np.ndarray, r: int = 4) -> np.ndarray:
    """Dải biên W_r = delta_r(A xor B) hợp (delta_r(A hợp B) \\ epsilon_r(A hợp B)).

    - r < 0: cho phép cập nhật toàn ảnh.
    - r = 0: chỉ cho phép cập nhật trong vùng bất đồng D = A xor B.
    - r > 0: mở rộng thêm vành bán kính r pixel để vượt trần A hợp B.
    """
    a_bool = a.astype(bool)
    b_bool = b.astype(bool)
    if r < 0:
        return np.ones_like(a_bool, dtype=bool)
    d = a_bool ^ b_bool
    if r == 0:
        return d
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    u = (a_bool | b_bool).astype(np.uint8)
    ring = (cv2.dilate(u, k) > 0) & ~(cv2.erode(u, k) > 0)
    return (cv2.dilate(d.astype(np.uint8), k) > 0) | ring


def compose_band(logit: torch.Tensor, consensus: torch.Tensor, band: torch.Tensor) -> torch.Tensor:
    """Cổng ghép dải biên: trong W_r lấy sigmoid(logit), ngoài W_r giữ nhãn đồng thuận A."""
    return torch.where(band.bool(), torch.sigmoid(logit), consensus.float())


class DisagreementPromptEncoder(nn.Module):
    """Nhánh mã hóa gợi ý bất đồng Phi (21,168 tham số, tầng chiếu cuối khởi tạo bằng 0).

    Nhận tensor (B, 3, 256, 256) gồm [p_c, p_t, |p_c - p_t|] đã chiếu về khung SAM,
    hạ mẫu 4x về không gian dense embedding (B, 256, 64, 64) để cộng vào e của SAM.
    """

    def __init__(self, in_channels: int = 3, embed_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=2, stride=2),
            LayerNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 64, kernel_size=2, stride=2),
            LayerNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, embed_dim, kernel_size=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DapSam(nn.Module):
    """Mô hình DAP-SAM kết hợp SAM đóng băng và nhánh mã hóa gợi ý bất đồng Phi."""

    def __init__(
        self,
        sam_model: nn.Module | None = None,
        sam_type: str = "vit_b",
        experts: str = "full",
        freeze_decoder: bool = True,
    ) -> None:
        super().__init__()
        sam = sam_model if sam_model is not None else load_sam(sam_type, "cpu")
        self.prompt = sam.prompt_encoder
        self.decoder = sam.mask_decoder
        self.experts = experts

        for p in self.prompt.parameters():
            p.requires_grad = False
        if freeze_decoder:
            for p in self.decoder.parameters():
                p.requires_grad = False

        self.phi = DisagreementPromptEncoder(in_channels=3, embed_dim=256)

    def _prepare_experts(self, x: torch.Tensor, shuffle: bool = False) -> torch.Tensor:
        if self.experts == "const":
            return torch.full_like(x, 0.5)
        if shuffle and len(x) > 1:
            return x[torch.roll(torch.arange(len(x), device=x.device), 1)]
        return x

    def forward(
        self,
        emb: torch.Tensor,
        box: torch.Tensor,
        mask_logit: torch.Tensor,
        experts: torch.Tensor,
        input_sizes: torch.Tensor,
        out_size: int = 256,
        shuffle: bool = False,
    ) -> torch.Tensor:
        """Trả về bản đồ logit (B, out_size, out_size) ở chế độ đơn mặt nạ (k=0)."""
        exp = self._prepare_experts(experts, shuffle=shuffle)
        outputs = []
        for i in range(len(emb)):
            sparse, dense = self.prompt(
                points=None,
                boxes=box[i : i + 1],
                masks=mask_logit[i : i + 1],
            )
            if self.experts != "none":
                dense = dense + self.phi(exp[i : i + 1])
            low, _ = self.decoder(
                image_embeddings=emb[i : i + 1],
                image_pe=self.prompt.get_dense_pe(),
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
                multimask_output=False,
            )
            h, w = int(input_sizes[i, 0].item()), int(input_sizes[i, 1].item())
            full = F.interpolate(low, (1024, 1024), mode="bilinear", align_corners=False)[..., :h, :w]
            outputs.append(F.interpolate(full, (out_size, out_size), mode="bilinear", align_corners=False)[0, 0])
        return torch.stack(outputs)
