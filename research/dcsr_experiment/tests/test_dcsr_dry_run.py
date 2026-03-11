"""Dry-run tests for DCSRLoss module.

These tests verify numerical stability, gradient flow, and correctness
of the DCSR loss computation before running full training experiments.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from src.dcsr_loss import DCSRLoss


def test_basic_forward():
    """Loss is computed without error on random input."""
    H = torch.randn(128, 256)
    loss_fn = DCSRLoss(feature_dim=256)
    result = loss_fn(H)
    assert "loss" in result
    assert result["loss"].ndim == 0  # scalar
    print(f"  loss={result['loss'].item():.6f}")


def test_no_nan():
    """Output contains no NaN values."""
    H = torch.randn(128, 256)
    loss_fn = DCSRLoss(feature_dim=256)
    result = loss_fn(H)
    for key, val in result.items():
        assert not torch.isnan(val).any(), f"NaN in {key}"
    print("  All outputs are NaN-free")


def test_backward():
    """Gradients flow back through the loss to H."""
    H = torch.randn(64, 128, requires_grad=True)
    loss_fn = DCSRLoss(feature_dim=128)
    result = loss_fn(H)
    result["loss"].backward()
    assert H.grad is not None, "No gradient on H"
    assert H.grad.abs().sum() > 0, "Gradient is all zeros"
    print(f"  grad norm={H.grad.norm().item():.6f}")


def test_ema_update():
    """EMA buffer updates across multiple forward passes."""
    loss_fn = DCSRLoss(feature_dim=128, ema_beta=0.9)
    initial_ema = loss_fn.d_ema.item()

    for i in range(5):
        H = torch.randn(64, 128)
        loss_fn(H)

    assert loss_fn.d_ema.item() != initial_ema, "EMA did not update"
    assert loss_fn.step_count.item() == 5, f"Step count={loss_fn.step_count.item()}"
    print(f"  EMA: {initial_ema:.3f} -> {loss_fn.d_ema.item():.3f}")


def test_small_batch_edge_case():
    """B < 3 returns zero loss without error."""
    H = torch.randn(2, 64)
    loss_fn = DCSRLoss(feature_dim=64)
    result = loss_fn(H)
    assert result["loss"].item() == 0.0
    print("  B<3 edge case handled")


def test_zero_input_edge_case():
    """All-zero input returns zero loss without error."""
    H = torch.zeros(32, 64)
    loss_fn = DCSRLoss(feature_dim=64)
    result = loss_fn(H)
    assert result["loss"].item() == 0.0
    print("  Zero-input edge case handled")


def test_alpha_c_range():
    """alpha_c should be in a reasonable range [1, 3]."""
    H = torch.randn(128, 256)
    loss_fn = DCSRLoss(feature_dim=256)
    result = loss_fn(H)
    ac = result["alpha_c"].item()
    assert 1.0 <= ac <= 3.0, f"alpha_c={ac} out of expected range"
    print(f"  alpha_c={ac:.4f}")


def test_eigenvalues_descending():
    """Eigenvalues should be in descending order."""
    H = torch.randn(128, 64)
    loss_fn = DCSRLoss(feature_dim=64, top_k=64)
    result = loss_fn(H)
    eigs = result["eigenvalues"]
    diffs = eigs[1:] - eigs[:-1]
    assert (diffs <= 1e-6).all(), "Eigenvalues not in descending order"
    print(f"  Eigenvalue range: [{eigs[-1].item():.4f}, {eigs[0].item():.4f}]")


def test_device_consistency():
    """All outputs on the same device as input."""
    H = torch.randn(32, 64)
    loss_fn = DCSRLoss(feature_dim=64)
    result = loss_fn(H)
    for key, val in result.items():
        assert val.device == H.device, f"{key} on {val.device}, expected {H.device}"
    print("  Device consistency OK")


def test_gamma_scaling():
    """Loss scales linearly with gamma."""
    # Use a fixed seed so both instances see identical input and produce
    # identical d_batch estimates, making the ratio deterministic.
    torch.manual_seed(42)
    H = torch.randn(64, 128)

    fn1 = DCSRLoss(feature_dim=128, gamma=0.1)
    fn2 = DCSRLoss(feature_dim=128, gamma=0.2)

    r1 = fn1(H)
    r2 = fn2(H)

    # Both instances start with the same d_ema (feature_dim / 2 = 64) and
    # receive the same H, so l_spectral is identical.  The total loss should
    # scale exactly with gamma: 0.2 / 0.1 = 2.0.
    ratio = r2["loss"].item() / (r1["loss"].item() + 1e-10)
    assert abs(ratio - 2.0) < 0.01, f"Gamma scaling ratio={ratio:.4f}, expected 2.0"
    print(f"  Gamma scaling ratio={ratio:.4f}")


if __name__ == "__main__":
    tests = [
        test_basic_forward,
        test_no_nan,
        test_backward,
        test_ema_update,
        test_small_batch_edge_case,
        test_zero_input_edge_case,
        test_alpha_c_range,
        test_eigenvalues_descending,
        test_device_consistency,
        test_gamma_scaling,
    ]

    print("=" * 60)
    print("DCSR Dry-Run Tests")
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
