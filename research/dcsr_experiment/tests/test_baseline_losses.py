"""Tests for baseline regularization modules: DeCov, CovReg, VCReg, spectral norm, and data augmentation.

These tests verify numerical stability, gradient flow, correctness, and edge-case
handling of the baseline modules before running full training experiments.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
from src.decov_loss import DeCovLoss
from src.covreg_loss import CovRegLoss
from src.vcreg_loss import VCRegLoss
from src.spectral_norm import apply_spectral_norm
from src.data_aug import mixup_data, cutmix_data


# ── DeCovLoss tests ─────────────────────────────────────────────────────

def test_decov_basic_forward():
    """DeCovLoss produces a scalar loss without errors."""
    loss_fn = DeCovLoss(gamma=0.1)
    H = torch.randn(32, 128)
    result = loss_fn(H)
    assert "loss" in result
    assert "l_decov" in result
    assert result["loss"].ndim == 0


def test_decov_no_nan():
    """All DeCov outputs are free of NaN."""
    loss_fn = DeCovLoss(gamma=0.1)
    H = torch.randn(32, 128)
    result = loss_fn(H)
    for key, val in result.items():
        assert not torch.isnan(val).any(), f"NaN in {key}"


def test_decov_backward():
    """Gradients flow through the DeCov loss to the input H."""
    loss_fn = DeCovLoss(gamma=0.1)
    H = torch.randn(32, 128, requires_grad=True)
    result = loss_fn(H)
    result["loss"].backward()
    assert H.grad is not None, "No gradient on H"
    assert H.grad.abs().sum() > 0, "Gradient is all zeros"


def test_decov_small_batch():
    """B < 2 returns zero loss for DeCov."""
    loss_fn = DeCovLoss(gamma=0.1)
    H = torch.randn(1, 128)
    result = loss_fn(H)
    assert result["loss"].item() == 0.0
    assert result["l_decov"].item() == 0.0


def test_decov_gamma_scaling():
    """DeCov loss scales linearly with gamma."""
    torch.manual_seed(99)
    H = torch.randn(64, 128)

    fn1 = DeCovLoss(gamma=0.1)
    fn2 = DeCovLoss(gamma=0.2)

    r1 = fn1(H)
    r2 = fn2(H)

    ratio = r2["loss"].item() / (r1["loss"].item() + 1e-10)
    assert abs(ratio - 2.0) < 0.01, f"Gamma scaling ratio={ratio:.4f}, expected 2.0"


def test_decov_uncorrelated():
    """Nearly uncorrelated features produce near-zero DeCov loss."""
    loss_fn = DeCovLoss(gamma=0.1)
    H = torch.eye(128)[:64]  # rows of identity = uncorrelated columns
    result = loss_fn(H)
    assert result["l_decov"].item() < 1e-5, f"l_decov={result['l_decov'].item()}"


# ── CovRegLoss tests ────────────────────────────────────────────────────

def test_covreg_basic_forward():
    """CovRegLoss produces a scalar loss without errors."""
    loss_fn = CovRegLoss(gamma=0.1)
    H = torch.randn(32, 128)
    result = loss_fn(H)
    assert "loss" in result
    assert "l_covreg" in result
    assert result["loss"].ndim == 0


def test_covreg_no_nan():
    """All CovReg outputs are free of NaN."""
    loss_fn = CovRegLoss(gamma=0.1)
    H = torch.randn(32, 128)
    result = loss_fn(H)
    for key, val in result.items():
        assert not torch.isnan(val).any(), f"NaN in {key}"


def test_covreg_backward():
    """Gradients flow through the CovReg loss to the input H."""
    loss_fn = CovRegLoss(gamma=0.1)
    H = torch.randn(32, 128, requires_grad=True)
    result = loss_fn(H)
    result["loss"].backward()
    assert H.grad is not None, "No gradient on H"
    assert H.grad.abs().sum() > 0, "Gradient is all zeros"


def test_covreg_small_batch():
    """B < 2 returns zero loss for CovReg."""
    loss_fn = CovRegLoss(gamma=0.1)
    H = torch.randn(1, 128)
    result = loss_fn(H)
    assert result["loss"].item() == 0.0
    assert result["l_covreg"].item() == 0.0


def test_covreg_gamma_scaling():
    """CovReg loss scales linearly with gamma."""
    torch.manual_seed(99)
    H = torch.randn(64, 128)

    fn1 = CovRegLoss(gamma=0.1)
    fn2 = CovRegLoss(gamma=0.2)

    r1 = fn1(H)
    r2 = fn2(H)

    ratio = r2["loss"].item() / (r1["loss"].item() + 1e-10)
    assert abs(ratio - 2.0) < 0.01, f"Gamma scaling ratio={ratio:.4f}, expected 2.0"


def test_covreg_uncorrelated():
    """Nearly uncorrelated features produce near-zero CovReg loss."""
    loss_fn = CovRegLoss(gamma=0.1)
    H = torch.eye(128)[:64]
    result = loss_fn(H)
    assert result["l_covreg"].item() < 1e-5, f"l_covreg={result['l_covreg'].item()}"


# ── VCRegLoss tests ────────────────────────────────────────────────────

def test_vcreg_basic_forward():
    """VCRegLoss produces a scalar loss with expected keys."""
    loss_fn = VCRegLoss(gamma_var=0.05, gamma_cov=0.05)
    H = torch.randn(32, 128)
    result = loss_fn(H)
    assert "loss" in result
    assert "l_var" in result
    assert "l_cov" in result
    assert result["loss"].ndim == 0


def test_vcreg_no_nan():
    """All VCReg outputs are free of NaN."""
    loss_fn = VCRegLoss(gamma_var=0.05, gamma_cov=0.05)
    H = torch.randn(32, 128)
    result = loss_fn(H)
    for key, val in result.items():
        assert not torch.isnan(val).any(), f"NaN in {key}"


def test_vcreg_backward():
    """Gradients flow through the VCReg loss to the input H."""
    loss_fn = VCRegLoss(gamma_var=0.05, gamma_cov=0.05)
    H = torch.randn(32, 128, requires_grad=True)
    result = loss_fn(H)
    result["loss"].backward()
    assert H.grad is not None, "No gradient on H"
    assert H.grad.abs().sum() > 0, "Gradient is all zeros"


def test_vcreg_small_batch():
    """B < 2 returns zero loss for VCReg."""
    loss_fn = VCRegLoss(gamma_var=0.05, gamma_cov=0.05)
    H = torch.randn(1, 128)
    result = loss_fn(H)
    assert result["loss"].item() == 0.0
    assert result["l_var"].item() == 0.0
    assert result["l_cov"].item() == 0.0


def test_vcreg_variance_hinge():
    """Variance term is zero when all dimensions have std >= threshold."""
    loss_fn = VCRegLoss(gamma_var=1.0, gamma_cov=0.0, std_threshold=0.5)
    # Each dimension has std ~1.0, well above threshold 0.5.
    torch.manual_seed(42)
    H = torch.randn(64, 128)
    result = loss_fn(H)
    assert result["l_var"].item() < 0.05, f"l_var should be near zero, got {result['l_var'].item()}"


def test_vcreg_variance_active():
    """Variance term is positive when features have near-zero variance."""
    loss_fn = VCRegLoss(gamma_var=1.0, gamma_cov=0.0, std_threshold=1.0)
    # Constant features across batch -- std = 0, hinge = threshold.
    H = torch.ones(32, 128)
    result = loss_fn(H)
    assert result["l_var"].item() > 0.5, f"l_var should be large for collapsed features, got {result['l_var'].item()}"


def test_vcreg_covariance_uncorrelated():
    """Covariance term is near zero for uncorrelated features."""
    loss_fn = VCRegLoss(gamma_var=0.0, gamma_cov=1.0)
    H = torch.eye(128)[:64]
    result = loss_fn(H)
    assert result["l_cov"].item() < 1e-5, f"l_cov should be near zero, got {result['l_cov'].item()}"


def test_vcreg_gamma_independence():
    """Setting one gamma to zero isolates the other term."""
    torch.manual_seed(99)
    H = torch.randn(64, 128)

    # Only variance.
    fn_var = VCRegLoss(gamma_var=0.1, gamma_cov=0.0)
    r_var = fn_var(H)

    # Only covariance.
    fn_cov = VCRegLoss(gamma_var=0.0, gamma_cov=0.1)
    r_cov = fn_cov(H)

    # Both.
    fn_both = VCRegLoss(gamma_var=0.1, gamma_cov=0.1)
    r_both = fn_both(H)

    expected = r_var["loss"].item() + r_cov["loss"].item()
    actual = r_both["loss"].item()
    assert abs(expected - actual) < 1e-5, f"Expected {expected}, got {actual}"


# ── apply_spectral_norm tests ───────────────────────────────────────────

def test_spectral_norm_applied():
    """Spectral norm hooks are applied to Linear layers."""
    import timm
    model = timm.create_model("vit_tiny_patch16_224", num_classes=100)
    apply_spectral_norm(model)
    has_sn = any(
        hasattr(m, "weight_orig")
        for m in model.modules()
        if isinstance(m, nn.Linear)
        and m is not model.head
    )
    assert has_sn, "No Linear layer received spectral norm"


def test_spectral_norm_skip_head():
    """Head layer is not modified when skip_head=True (default)."""
    import timm
    model = timm.create_model("vit_tiny_patch16_224", num_classes=100)
    apply_spectral_norm(model, skip_head=True)
    assert not hasattr(model.head, "weight_orig"), "Head should not have spectral norm"


def test_spectral_norm_forward():
    """Model still produces correct output shapes after spectral norm."""
    import timm
    model = timm.create_model("vit_tiny_patch16_224", num_classes=100)
    apply_spectral_norm(model)
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    assert out.shape == (2, 100), f"Expected (2, 100), got {out.shape}"


# ── mixup_data tests ────────────────────────────────────────────────────

def test_mixup_output_shape():
    """Mixup preserves tensor shapes."""
    images = torch.randn(8, 3, 32, 32)
    labels = torch.randint(0, 10, (8,))
    mixed, la, lb, lam = mixup_data(images, labels, alpha=0.2)
    assert mixed.shape == images.shape
    assert la.shape == labels.shape
    assert lb.shape == labels.shape


def test_mixup_lambda_range():
    """Mixup lambda is in [0, 1]."""
    images = torch.randn(8, 3, 32, 32)
    labels = torch.randint(0, 10, (8,))
    for _ in range(20):
        _, _, _, lam = mixup_data(images, labels, alpha=0.2)
        assert 0.0 <= lam <= 1.0, f"Lambda {lam} out of range"


# ── cutmix_data tests ───────────────────────────────────────────────────

def test_cutmix_output_shape():
    """CutMix preserves tensor shapes."""
    images = torch.randn(8, 3, 32, 32)
    labels = torch.randint(0, 10, (8,))
    mixed, la, lb, lam = cutmix_data(images, labels, alpha=1.0)
    assert mixed.shape == images.shape
    assert la.shape == labels.shape
    assert lb.shape == labels.shape


def test_cutmix_lambda_adjusted():
    """CutMix lambda is adjusted to actual area ratio and is in [0, 1]."""
    images = torch.randn(8, 3, 32, 32)
    labels = torch.randint(0, 10, (8,))
    for _ in range(20):
        _, _, _, lam = cutmix_data(images, labels, alpha=1.0)
        assert 0.0 <= lam <= 1.0, f"Lambda {lam} out of range"


# ── Manual runner ────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        test_decov_basic_forward,
        test_decov_no_nan,
        test_decov_backward,
        test_decov_small_batch,
        test_decov_gamma_scaling,
        test_decov_uncorrelated,
        test_covreg_basic_forward,
        test_covreg_no_nan,
        test_covreg_backward,
        test_covreg_small_batch,
        test_covreg_gamma_scaling,
        test_covreg_uncorrelated,
        test_vcreg_basic_forward,
        test_vcreg_no_nan,
        test_vcreg_backward,
        test_vcreg_small_batch,
        test_vcreg_variance_hinge,
        test_vcreg_variance_active,
        test_vcreg_covariance_uncorrelated,
        test_vcreg_gamma_independence,
        test_spectral_norm_applied,
        test_spectral_norm_skip_head,
        test_spectral_norm_forward,
        test_mixup_output_shape,
        test_mixup_lambda_range,
        test_cutmix_output_shape,
        test_cutmix_lambda_adjusted,
    ]

    print("=" * 60)
    print("Baseline Losses & Augmentation Tests")
    print("=" * 60)

    passed = 0
    failed = 0
    for test in tests:
        name = test.__name__
        try:
            print(f"\n[RUN] {name}")
            test()
            print(f"[PASS] {name}")
            passed += 1
        except Exception as e:
            print(f"[FAIL] {name}: {e}")
            failed += 1

    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed, {passed + failed} total")
    print("=" * 60)

    if failed > 0:
        sys.exit(1)
