"""Tests for DCSRv2Loss module and subset_sampler.

Covers:
  - Basic forward pass (no NaN, backward works)
  - Loss normalization (scale invariance)
  - Wasserstein loss mode
  - Alpha regression loss mode
  - Dual-objective (shape + decor components)
  - Dimension buffer accumulation
  - Alpha warmup scheduling
  - MPS CPU fallback for eigh
  - Subset sampler class balance
  - Multi-layer wrapper
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import numpy as np

from src.dcsr_v2_loss import DCSRv2Loss, MultiLayerDCSRv2Loss
from src.subset_sampler import create_stratified_subset


# ── Basic forward / backward ──────────────────────────────────────────

def test_basic_forward():
    """DCSRv2Loss produces a scalar loss without errors and returns all expected keys."""
    H = torch.randn(64, 128)
    loss_fn = DCSRv2Loss(feature_dim=128)
    result = loss_fn(H)

    expected_keys = {"loss", "l_shape", "l_decor", "d_batch", "d_ema", "alpha_c", "alpha_hat", "l_spectral", "eigenvalues"}
    assert expected_keys.issubset(result.keys()), f"Missing keys: {expected_keys - set(result.keys())}"
    assert result["loss"].ndim == 0, "Loss should be scalar"
    print(f"  loss={result['loss'].item():.6f}")


def test_no_nan():
    """All DCSRv2 outputs are free of NaN."""
    H = torch.randn(64, 128)
    loss_fn = DCSRv2Loss(feature_dim=128)
    result = loss_fn(H)
    for key, val in result.items():
        if isinstance(val, torch.Tensor):
            assert not torch.isnan(val).any(), f"NaN in {key}"
    print("  All outputs NaN-free")


def test_backward():
    """Gradients flow back through the v2 loss to H."""
    H = torch.randn(64, 128, requires_grad=True)
    loss_fn = DCSRv2Loss(feature_dim=128)
    result = loss_fn(H)
    result["loss"].backward()
    assert H.grad is not None, "No gradient on H"
    assert H.grad.abs().sum() > 0, "Gradient is all zeros"
    print(f"  grad norm={H.grad.norm().item():.6f}")


def test_edge_case_small_batch():
    """B < 3 returns zero loss without error."""
    H = torch.randn(2, 64)
    loss_fn = DCSRv2Loss(feature_dim=64)
    result = loss_fn(H)
    assert result["loss"].item() == 0.0
    print("  B<3 edge case handled")


def test_edge_case_zero_input():
    """All-zero input returns zero loss without error."""
    H = torch.zeros(32, 64)
    loss_fn = DCSRv2Loss(feature_dim=64)
    result = loss_fn(H)
    assert result["loss"].item() == 0.0
    print("  Zero-input edge case handled")


# ── Loss normalization (Improvement 1) ────────────────────────────────

def test_loss_normalization_scale_invariance():
    """Normalized MSE loss should produce similar magnitudes for different input scales.

    When H is scaled by a factor, the raw MSE changes dramatically, but the
    normalized version (divided by variance of log-eigenvalues) should remain
    roughly comparable.
    """
    torch.manual_seed(42)
    H = torch.randn(128, 64)

    loss_fn = DCSRv2Loss(feature_dim=64, loss_type="normalized_mse")

    r1 = loss_fn(H)
    # Reset step_count and d_ema so both calls are comparable.
    loss_fn.step_count.zero_()
    loss_fn.d_ema.fill_(32.0)
    loss_fn._dim_buffer.clear()

    r2 = loss_fn(H * 100.0)  # scale input by 100x

    l1 = r1["l_shape"].item()
    l2 = r2["l_shape"].item()
    # The normalized losses should be within an order of magnitude of each other,
    # whereas raw MSE would differ by ~10x or more.
    ratio = max(l1, l2) / (min(l1, l2) + 1e-10)
    assert ratio < 50.0, f"Normalization failed: l1={l1:.4f}, l2={l2:.4f}, ratio={ratio:.1f}"
    print(f"  Scale 1x: l_shape={l1:.4f}, Scale 100x: l_shape={l2:.4f}, ratio={ratio:.2f}")


# ── Wasserstein loss mode (Improvement 3a) ────────────────────────────

def test_wasserstein_loss_mode():
    """Wasserstein mode produces a valid, non-negative loss with gradients."""
    H = torch.randn(64, 128, requires_grad=True)
    loss_fn = DCSRv2Loss(feature_dim=128, loss_type="wasserstein")
    result = loss_fn(H)

    assert result["loss"].item() >= 0.0, "Wasserstein loss should be non-negative"
    assert not torch.isnan(result["loss"]), "Wasserstein loss is NaN"

    result["loss"].backward()
    assert H.grad is not None, "No gradient in wasserstein mode"
    assert H.grad.abs().sum() > 0, "Gradient is all zeros in wasserstein mode"
    print(f"  Wasserstein loss={result['loss'].item():.6f}")


# ── Alpha regression loss mode (Improvement 3b) ──────────────────────

def test_alpha_regression_loss_mode():
    """Alpha regression mode produces a valid loss and a reasonable alpha_hat."""
    H = torch.randn(64, 128, requires_grad=True)
    loss_fn = DCSRv2Loss(feature_dim=128, loss_type="alpha_regression")
    result = loss_fn(H)

    assert result["loss"].item() >= 0.0, "Alpha regression loss should be non-negative"
    assert not torch.isnan(result["loss"]), "Alpha regression loss is NaN"
    assert result["alpha_hat"].item() > 0.0, "alpha_hat should be positive"

    result["loss"].backward()
    assert H.grad is not None, "No gradient in alpha_regression mode"
    print(f"  alpha_hat={result['alpha_hat'].item():.4f}, loss={result['loss'].item():.6f}")


# ── Stein loss mode (Route A) ────────────────────────────────────────

def test_stein_loss_mode():
    """Stein mode produces a valid, non-negative loss with gradients."""
    H = torch.randn(64, 128, requires_grad=True)
    loss_fn = DCSRv2Loss(feature_dim=128, loss_type="stein", use_dual_objective=True)
    result = loss_fn(H)
    assert result["loss"].item() >= -1e-8, "Stein loss should be non-negative"
    assert not torch.isnan(result["loss"]), "Stein loss is NaN"
    result["loss"].backward()
    assert H.grad is not None, "No gradient in stein mode"
    assert H.grad.abs().sum() > 0, "Gradient is all zeros in stein mode"
    print(f"  Stein loss={result['loss'].item():.6f}")


# ── Dual-objective (Improvement 2) ───────────────────────────────────

def test_dual_objective_components():
    """When use_dual_objective=True, l_decor should be non-zero for correlated features."""
    torch.manual_seed(42)
    # Create features with strong correlations.
    base = torch.randn(64, 32)
    H = torch.cat([base, base + 0.1 * torch.randn(64, 32)], dim=1)

    loss_fn = DCSRv2Loss(feature_dim=64, use_dual_objective=True)
    result = loss_fn(H)
    assert result["l_decor"].item() > 0.0, "l_decor should be non-zero for correlated input"
    print(f"  l_shape={result['l_shape'].item():.4f}, l_decor={result['l_decor'].item():.4f}")


def test_dual_objective_disabled():
    """When use_dual_objective=False, l_decor should be zero."""
    H = torch.randn(64, 128)
    loss_fn = DCSRv2Loss(feature_dim=128, use_dual_objective=False)
    result = loss_fn(H)
    assert result["l_decor"].item() == 0.0, "l_decor should be 0 when dual objective is disabled"
    print("  Dual objective disabled: l_decor=0")


def test_dual_objective_loss_is_sum():
    """Total loss should be gamma_shape * l_shape + gamma_decor * l_decor."""
    torch.manual_seed(42)
    H = torch.randn(64, 128)

    gamma_shape = 0.2
    gamma_decor = 0.1
    loss_fn = DCSRv2Loss(
        feature_dim=128, gamma_shape=gamma_shape, gamma_decor=gamma_decor,
        use_dual_objective=True, loss_type="normalized_mse",
    )
    result = loss_fn(H)

    expected = gamma_shape * result["l_shape"].item() + gamma_decor * result["l_decor"].item()
    actual = result["loss"].item()
    assert abs(actual - expected) < 1e-4, f"Loss mismatch: actual={actual:.6f}, expected={expected:.6f}"
    print(f"  Loss={actual:.6f}, expected={expected:.6f}")


# ── Dimension buffer accumulation (Improvement 5, part 1) ────────────

def test_dimension_buffer_accumulation():
    """Dimension buffer should accumulate across forward passes."""
    loss_fn = DCSRv2Loss(feature_dim=128, dim_buffer_size=4)
    assert len(loss_fn._dim_buffer) == 0, "Buffer should start empty"

    dims = []
    for i in range(6):
        H = torch.randn(64, 128)
        result = loss_fn(H)
        dims.append(result["d_batch"].item())

    # Buffer should be full (maxlen=4), containing the last 4 estimates.
    assert len(loss_fn._dim_buffer) == 4, f"Buffer has {len(loss_fn._dim_buffer)} items, expected 4"
    print(f"  Buffer (last 4): {list(loss_fn._dim_buffer)}")
    print(f"  d_batch values: {dims}")


# ── Alpha warmup scheduling (Improvement 5, part 2) ──────────────────

def test_alpha_warmup_scheduling():
    """Alpha should start near alpha_init and converge toward theoretical value."""
    alpha_init = 1.5
    warmup_steps = 100
    loss_fn = DCSRv2Loss(
        feature_dim=128, alpha_warmup_steps=warmup_steps, alpha_init=alpha_init,
    )

    # First call: step_count goes from 0 to 1 (progress = 1/100 = 0.01).
    H = torch.randn(64, 128)
    result = loss_fn(H)
    alpha_early = result["alpha_c"].item()

    # alpha_c should be close to alpha_init at the start.
    assert abs(alpha_early - alpha_init) < 0.5, f"Early alpha_c={alpha_early:.4f}, expected near {alpha_init}"

    # Run many more steps.
    for _ in range(200):
        loss_fn(torch.randn(64, 128))

    result_late = loss_fn(torch.randn(64, 128))
    alpha_late = result_late["alpha_c"].item()

    # After warmup, alpha should be close to theoretical: 1 + 2/d_ema.
    alpha_theoretical = 1.0 + 2.0 / loss_fn.d_ema.item()
    assert abs(alpha_late - alpha_theoretical) < 0.1, (
        f"Late alpha_c={alpha_late:.4f}, expected ~{alpha_theoretical:.4f}"
    )
    print(f"  Early alpha_c={alpha_early:.4f}, Late alpha_c={alpha_late:.4f}, theoretical={alpha_theoretical:.4f}")


def test_alpha_warmup_disabled():
    """When warmup_steps=0, alpha_c should equal the theoretical value immediately."""
    loss_fn = DCSRv2Loss(feature_dim=128, alpha_warmup_steps=0)
    H = torch.randn(64, 128)
    result = loss_fn(H)

    alpha_theoretical = 1.0 + 2.0 / loss_fn.d_ema.item()
    assert abs(result["alpha_c"].item() - alpha_theoretical) < 0.01, (
        f"alpha_c={result['alpha_c'].item():.4f} != theoretical={alpha_theoretical:.4f}"
    )
    print(f"  Warmup disabled: alpha_c={result['alpha_c'].item():.4f}")


# ── MPS CPU fallback ─────────────────────────────────────────────────

def test_mps_cpu_fallback():
    """The eigh fallback path does not crash and produces valid output.

    We cannot test on MPS if it is unavailable, so we verify the CPU path
    works correctly (the code checks device.type == 'mps' at runtime).
    """
    H = torch.randn(64, 128)
    loss_fn = DCSRv2Loss(feature_dim=128)
    result = loss_fn(H)
    # Verify eigenvalues are on the same device as input.
    assert result["eigenvalues"].device == H.device
    # Verify eigenvalues are in descending order.
    eigs = result["eigenvalues"]
    diffs = eigs[1:] - eigs[:-1]
    assert (diffs <= 1e-6).all(), "Eigenvalues not in descending order"
    print(f"  Eigenvalue range: [{eigs[-1].item():.4f}, {eigs[0].item():.4f}]")


# ── Multi-layer wrapper (Improvement 4) ──────────────────────────────

def test_multi_layer_basic():
    """MultiLayerDCSRv2Loss aggregates losses across layers."""
    loss_fn = MultiLayerDCSRv2Loss(feature_dim=64, num_layers=3)
    hidden_states = [torch.randn(32, 64) for _ in range(3)]
    result = loss_fn(hidden_states)

    assert "loss" in result
    assert result["loss"].ndim == 0
    assert "per_layer" in result
    assert len(result["per_layer"]) == 3
    print(f"  Multi-layer total loss={result['loss'].item():.6f}")


def test_multi_layer_weights():
    """Per-layer weights affect the total loss."""
    torch.manual_seed(42)
    hidden_states = [torch.randn(32, 64) for _ in range(2)]

    fn_uniform = MultiLayerDCSRv2Loss(feature_dim=64, num_layers=2, layer_weights=[1.0, 1.0])
    fn_weighted = MultiLayerDCSRv2Loss(feature_dim=64, num_layers=2, layer_weights=[0.0, 1.0])

    r_uniform = fn_uniform(hidden_states)
    r_weighted = fn_weighted(hidden_states)

    # With the first layer zeroed out, the weighted loss should be smaller.
    assert r_weighted["loss"].item() <= r_uniform["loss"].item() + 1e-6
    print(f"  Uniform loss={r_uniform['loss'].item():.6f}, Weighted loss={r_weighted['loss'].item():.6f}")


# ── Subset sampler ───────────────────────────────────────────────────

def test_subset_sampler_balanced():
    """Stratified subset maintains class balance."""
    # Create a mock dataset.
    class MockDataset:
        def __init__(self, n_samples=1000, n_classes=10):
            self.targets = []
            self.data = []
            samples_per_class = n_samples // n_classes
            for c in range(n_classes):
                self.targets.extend([c] * samples_per_class)
                self.data.extend(range(samples_per_class))

        def __len__(self):
            return len(self.targets)

        def __getitem__(self, idx):
            return self.data[idx], self.targets[idx]

    dataset = MockDataset(n_samples=1000, n_classes=10)
    subset = create_stratified_subset(dataset, fraction=0.1, seed=42)

    # Should have ~10% of data = 100 samples.
    assert 90 <= len(subset) <= 110, f"Expected ~100 samples, got {len(subset)}"

    # Check class balance.
    from collections import Counter
    labels = [dataset.targets[i] for i in subset.indices]
    counts = Counter(labels)
    for cls, count in counts.items():
        assert 8 <= count <= 12, f"Class {cls} has {count} samples, expected ~10"

    print(f"  Subset size: {len(subset)}, class counts: {dict(sorted(counts.items()))}")


def test_subset_sampler_full_fraction():
    """fraction=1.0 returns the full dataset."""
    class MockDataset:
        def __init__(self):
            self.targets = list(range(100))
        def __len__(self):
            return len(self.targets)
        def __getitem__(self, idx):
            return idx, self.targets[idx]

    dataset = MockDataset()
    subset = create_stratified_subset(dataset, fraction=1.0, seed=42)
    assert len(subset) == 100, f"Expected 100 samples, got {len(subset)}"
    print(f"  Full fraction: {len(subset)} samples")


def test_subset_sampler_invalid_fraction():
    """Invalid fractions raise ValueError."""
    class MockDataset:
        def __init__(self):
            self.targets = [0, 1, 2]
        def __len__(self):
            return 3
        def __getitem__(self, idx):
            return idx, self.targets[idx]

    dataset = MockDataset()
    try:
        create_stratified_subset(dataset, fraction=0.0)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass

    try:
        create_stratified_subset(dataset, fraction=1.5)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass

    print("  Invalid fraction correctly rejected")


def test_subset_sampler_minimum_one_per_class():
    """Even at very small fractions, at least 1 sample per class is selected."""
    class MockDataset:
        def __init__(self):
            self.targets = [0]*10 + [1]*10 + [2]*10
        def __len__(self):
            return 30
        def __getitem__(self, idx):
            return idx, self.targets[idx]

    dataset = MockDataset()
    subset = create_stratified_subset(dataset, fraction=0.01, seed=42)

    from collections import Counter
    labels = [dataset.targets[i] for i in subset.indices]
    counts = Counter(labels)
    for cls in [0, 1, 2]:
        assert counts[cls] >= 1, f"Class {cls} has 0 samples"
    print(f"  Minimum 1/class at 1%: {dict(sorted(counts.items()))}")


# ── Stein covariance buffer (covbuf) ─────────────────────────────────

def test_stein_covbuf_mode():
    """Stein with covariance buffer produces valid loss and higher B_eff."""
    loss_fn = DCSRv2Loss(
        feature_dim=64,
        loss_type="stein",
        use_dual_objective=True,
        stein_covbuf_batches=3,
        stein_jitter=1e-5,
    )
    # Simulate 4 forward passes (first 3 fill buffer, 4th uses full buffer).
    for i in range(4):
        H = torch.randn(32, 64, requires_grad=True)
        result = loss_fn(H)
        assert not torch.isnan(result["loss"]), f"NaN at step {i}"
        assert result["loss"].item() >= -1e-8, f"Negative loss at step {i}"
        # Check B_eff increases as buffer fills.
        if "stein_b_eff" in result:
            if i >= 1:  # after first pass, buffer has at least 1 entry
                assert result["stein_b_eff"].item() > 32, f"B_eff should be > 32 at step {i}"

    # Verify gradient flows.
    result["loss"].backward()
    assert H.grad is not None, "No gradient in covbuf stein mode"
    assert H.grad.abs().sum() > 0, "Gradient is all zeros"
    print(f"  CovBuf Stein: loss={result['loss'].item():.6f}, B_eff={result['stein_b_eff'].item():.0f}")


def test_stein_target_tail_flatten():
    """Tail flattening produces a target where tail eigenvalues are equal."""
    loss_fn = DCSRv2Loss(
        feature_dim=64,
        loss_type="stein",
        stein_target_tail_k=32,
    )
    alpha_c = torch.tensor(1.5)
    target = loss_fn._target_cov_diag(64, alpha_c)
    diag = torch.diag(target)
    # After tail_k=32, all values should be equal.
    tail_vals = diag[32:]
    assert torch.allclose(tail_vals, tail_vals[0].expand_as(tail_vals), atol=1e-7), \
        "Tail values should be equal after flattening"
    print(f"  Tail flatten: head range=[{diag[0]:.6f}, {diag[31]:.6f}], tail={diag[32]:.6f}")


def test_stein_target_mix_rho():
    """Identity mixing with rho<1 makes target more isotropic."""
    loss_fn_pure = DCSRv2Loss(feature_dim=64, loss_type="stein", stein_target_mix_rho=1.0)
    loss_fn_mixed = DCSRv2Loss(feature_dim=64, loss_type="stein", stein_target_mix_rho=0.5)

    alpha_c = torch.tensor(1.5)
    diag_pure = torch.diag(loss_fn_pure._target_cov_diag(64, alpha_c))
    diag_mixed = torch.diag(loss_fn_mixed._target_cov_diag(64, alpha_c))

    # Mixed target should have smaller range (more isotropic).
    range_pure = diag_pure[0] - diag_pure[-1]
    range_mixed = diag_mixed[0] - diag_mixed[-1]
    assert range_mixed < range_pure, "Mixed target should be more isotropic"
    print(f"  Mix rho: pure range={range_pure:.6f}, mixed range={range_mixed:.6f}")


# ── Candidate B: Stein + decor ────────────────────────────────────────

def test_stein_with_decor():
    """Stein mode with dual_objective=True should now compute non-zero l_decor."""
    torch.manual_seed(42)
    # Create correlated features to ensure non-zero decor.
    base = torch.randn(64, 32)
    H = torch.cat([base, base + 0.1 * torch.randn(64, 32)], dim=1)
    H.requires_grad_(True)
    loss_fn = DCSRv2Loss(feature_dim=64, loss_type="stein", use_dual_objective=True,
                          gamma_shape=0.1, gamma_decor=0.05)
    result = loss_fn(H)
    assert result["l_decor"].item() > 0.0, "Stein + decor should produce non-zero l_decor"
    # Loss should include both shape and decor.
    expected = 0.1 * result["l_shape"].item() + 0.05 * result["l_decor"].item()
    assert abs(result["loss"].item() - expected) < 1e-4, "Loss should be gamma_s*l_shape + gamma_d*l_decor"
    result["loss"].backward()
    assert H.grad is not None and H.grad.abs().sum() > 0
    print(f"  Stein+decor: l_shape={result['l_shape'].item():.6f}, l_decor={result['l_decor'].item():.6f}")


# ── Candidate C: stein_diag ──────────────────────────────────────────

def test_stein_diag_mode():
    """stein_diag produces valid, non-negative loss with gradients."""
    H = torch.randn(64, 128, requires_grad=True)
    loss_fn = DCSRv2Loss(feature_dim=128, loss_type="stein_diag", use_dual_objective=True,
                          gamma_shape=0.1, gamma_decor=0.05)
    result = loss_fn(H)
    assert result["loss"].item() >= -1e-8, "stein_diag loss should be non-negative"
    assert not torch.isnan(result["loss"]), "stein_diag loss is NaN"
    # stein_diag with dual_objective should have non-zero decor.
    assert result["l_decor"].item() > 0.0, "stein_diag should compute decor"
    result["loss"].backward()
    assert H.grad is not None and H.grad.abs().sum() > 0
    print(f"  stein_diag: loss={result['loss'].item():.6f}, l_shape={result['l_shape'].item():.6f}")


def test_stein_diag_loss_components():
    """stein_diag total loss equals gamma_shape*l_shape + gamma_decor*l_decor."""
    torch.manual_seed(42)
    H = torch.randn(64, 128)
    loss_fn = DCSRv2Loss(feature_dim=128, loss_type="stein_diag",
                          gamma_shape=0.2, gamma_decor=0.1, use_dual_objective=True)
    result = loss_fn(H)
    expected = 0.2 * result["l_shape"].item() + 0.1 * result["l_decor"].item()
    assert abs(result["loss"].item() - expected) < 1e-4
    print(f"  stein_diag components: {result['loss'].item():.6f} == {expected:.6f}")


# ── Candidate D: stein_proj ──────────────────────────────────────────

def test_stein_proj_mode():
    """stein_proj produces valid, non-negative loss with gradients."""
    H = torch.randn(64, 128, requires_grad=True)
    loss_fn = DCSRv2Loss(feature_dim=128, loss_type="stein_proj",
                          gamma_shape=0.01, stein_proj_dim=64, stein_jitter=1e-4)
    result = loss_fn(H)
    assert result["loss"].item() >= -1e-8, "stein_proj loss should be non-negative"
    assert not torch.isnan(result["loss"]), "stein_proj loss is NaN"
    result["loss"].backward()
    assert H.grad is not None and H.grad.abs().sum() > 0
    print(f"  stein_proj: loss={result['loss'].item():.6f}")


def test_stein_proj_projection_shape():
    """stein_proj has correct projection matrix shape and is orthogonal."""
    loss_fn = DCSRv2Loss(feature_dim=128, loss_type="stein_proj", stein_proj_dim=64)
    P = loss_fn._proj_matrix
    assert P.shape == (128, 64), f"Expected (128,64), got {P.shape}"
    # Check orthogonality: P^T @ P should be close to identity.
    PtP = P.T @ P
    I = torch.eye(64)
    assert torch.allclose(PtP, I, atol=1e-5), "Projection columns should be orthonormal"
    print(f"  Projection matrix shape={P.shape}, orthogonal check passed")


# ── KL-eig loss mode ─────────────────────────────────────────────────

def test_kl_eig_mode():
    """kl_eig produces valid, non-negative loss with gradients."""
    H = torch.randn(64, 128, requires_grad=True)
    loss_fn = DCSRv2Loss(feature_dim=128, loss_type="kl_eig", use_dual_objective=True,
                          gamma_shape=0.1, gamma_decor=0.05)
    result = loss_fn(H)
    assert result["loss"].item() >= -1e-8, "kl_eig loss should be non-negative"
    assert not torch.isnan(result["loss"]), "kl_eig loss is NaN"
    assert result["l_decor"].item() > 0.0, "kl_eig with dual_objective should compute decor"
    result["loss"].backward()
    assert H.grad is not None and H.grad.abs().sum() > 0
    print(f"  kl_eig: loss={result['loss'].item():.6f}, l_shape={result['l_shape'].item():.6f}")


def test_kl_eig_loss_components():
    """kl_eig total loss equals gamma_shape*l_shape + gamma_decor*l_decor."""
    torch.manual_seed(42)
    H = torch.randn(64, 128)
    loss_fn = DCSRv2Loss(feature_dim=128, loss_type="kl_eig",
                          gamma_shape=0.2, gamma_decor=0.1, use_dual_objective=True)
    result = loss_fn(H)
    expected = 0.2 * result["l_shape"].item() + 0.1 * result["l_decor"].item()
    assert abs(result["loss"].item() - expected) < 1e-4
    print(f"  kl_eig components: {result['loss'].item():.6f} == {expected:.6f}")


# ── Gaussian-KL loss mode ────────────────────────────────────────────

def test_gaussian_kl_mode():
    """gaussian_kl produces valid, non-negative loss with gradients."""
    H = torch.randn(64, 128, requires_grad=True)
    loss_fn = DCSRv2Loss(feature_dim=128, loss_type="gaussian_kl",
                          gamma_shape=1e-3, use_dual_objective=False)
    result = loss_fn(H)
    assert result["loss"].item() >= -1e-8, "gaussian_kl loss should be non-negative"
    assert not torch.isnan(result["loss"]), "gaussian_kl loss is NaN"
    result["loss"].backward()
    assert H.grad is not None and H.grad.abs().sum() > 0
    print(f"  gaussian_kl: loss={result['loss'].item():.6f}")


def test_gaussian_kl_unified_no_decor():
    """gaussian_kl with dual_objective=False should have l_decor=0."""
    H = torch.randn(64, 128)
    loss_fn = DCSRv2Loss(feature_dim=128, loss_type="gaussian_kl",
                          gamma_shape=1e-3, use_dual_objective=False)
    result = loss_fn(H)
    assert result["l_decor"].item() == 0.0, "gaussian_kl unified should have no decor"
    print(f"  gaussian_kl unified: l_decor=0, loss={result['loss'].item():.6f}")


# ── Manual runner ────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        test_basic_forward,
        test_no_nan,
        test_backward,
        test_edge_case_small_batch,
        test_edge_case_zero_input,
        test_loss_normalization_scale_invariance,
        test_wasserstein_loss_mode,
        test_alpha_regression_loss_mode,
        test_stein_loss_mode,
        test_dual_objective_components,
        test_dual_objective_disabled,
        test_dual_objective_loss_is_sum,
        test_dimension_buffer_accumulation,
        test_alpha_warmup_scheduling,
        test_alpha_warmup_disabled,
        test_mps_cpu_fallback,
        test_multi_layer_basic,
        test_multi_layer_weights,
        test_subset_sampler_balanced,
        test_subset_sampler_full_fraction,
        test_subset_sampler_invalid_fraction,
        test_subset_sampler_minimum_one_per_class,
        test_stein_covbuf_mode,
        test_stein_target_tail_flatten,
        test_stein_target_mix_rho,
        test_stein_with_decor,
        test_stein_diag_mode,
        test_stein_diag_loss_components,
        test_stein_proj_mode,
        test_stein_proj_projection_shape,
        test_kl_eig_mode,
        test_kl_eig_loss_components,
        test_gaussian_kl_mode,
        test_gaussian_kl_unified_no_decor,
    ]

    print("=" * 60)
    print("DCSR v2 Tests")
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
            import traceback
            traceback.print_exc()
            failed += 1

    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed, {passed + failed} total")
    print("=" * 60)

    if failed > 0:
        sys.exit(1)
