"""Kiểm thử nhanh các thành phần cốt lõi của DAP-SAM (không cần tải trọng số SAM)."""

import numpy as np
import torch

from medseg.models.dap_sam import DisagreementPromptEncoder, boundary_band, compose_band


def test_disagreement_prompt_encoder_params_and_zero_init():
    phi = DisagreementPromptEncoder(in_channels=3, embed_dim=256)
    n_params = sum(p.numel() for p in phi.parameters())
    assert n_params == 21_168, f"Kỳ vọng 21,168 tham số, nhận được {n_params}"

    x = torch.randn(2, 3, 256, 256)
    out = phi(x)
    assert out.shape == (2, 256, 64, 64)
    assert torch.allclose(out, torch.zeros_like(out)), "Tầng chiếu cuối phải khởi tạo bằng 0"


def test_boundary_band_contains_disagreement_and_locks_consensus():
    a = np.zeros((64, 64), dtype=bool)
    b = np.zeros((64, 64), dtype=bool)
    a[20:40, 20:40] = True
    b[22:42, 20:40] = True
    d = a ^ b

    w0 = boundary_band(a, b, r=0)
    assert np.array_equal(w0, d)

    w4 = boundary_band(a, b, r=4)
    assert np.all(w4[d]), "Dải W_4 phải chứa toàn bộ vùng bất đồng D"
    assert np.array_equal(a[~w4], b[~w4]), "Ngoài dải W_4 luôn phải thỏa A == B"
    assert w4.sum() > d.sum(), "Dải W_4 phải mở rộng vượt khỏi D"


def test_compose_band_routes_gradient_only_inside_band():
    logit = torch.zeros(1, 16, 16, requires_grad=True)
    consensus = torch.zeros(1, 16, 16)
    consensus[:, 4:12, 4:12] = 1.0
    band = torch.zeros(1, 16, 16, dtype=torch.bool)
    band[:, 3:5, 4:12] = True

    p = compose_band(logit, consensus, band)
    # Ngoài dải W_r phải bằng đúng consensus
    assert torch.equal(p[~band], consensus[~band])
    # Gradient chỉ chảy vào bên trong dải W_r
    p.sum().backward()
    assert (logit.grad[~band] == 0).all()
    assert (logit.grad[band] > 0).all()
