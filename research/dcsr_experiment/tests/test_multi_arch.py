"""Tests for multi-architecture and multi-dataset support."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

# Ensure dcsr_experiment package is importable.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import timm

from train import DATASET_CONFIGS, register_feature_capture


# ---------------------------------------------------------------------------
# Dataset registry tests
# ---------------------------------------------------------------------------

class TestDatasetRegistry:
    """Validate the DATASET_CONFIGS registry."""

    def test_all_datasets_present(self):
        assert set(DATASET_CONFIGS.keys()) == {"cifar100", "cifar10", "stl10"}

    @pytest.mark.parametrize("name,expected_nc", [
        ("cifar100", 100),
        ("cifar10", 10),
        ("stl10", 10),
    ])
    def test_num_classes(self, name, expected_nc):
        assert DATASET_CONFIGS[name]["num_classes"] == expected_nc

    @pytest.mark.parametrize("name", ["cifar100", "cifar10", "stl10"])
    def test_normalization_stats(self, name):
        cfg = DATASET_CONFIGS[name]
        assert len(cfg["mean"]) == 3
        assert len(cfg["std"]) == 3
        # All values should be reasonable (0-1 range).
        for v in cfg["mean"] + cfg["std"]:
            assert 0.0 < v < 1.0

    @pytest.mark.parametrize("name", ["cifar100", "cifar10", "stl10"])
    def test_factory_functions_present(self, name):
        cfg = DATASET_CONFIGS[name]
        assert callable(cfg["make_train"])
        assert callable(cfg["make_val"])


# ---------------------------------------------------------------------------
# Feature capture tests
# ---------------------------------------------------------------------------

class TestFeatureCapture:
    """Validate architecture-agnostic feature capture."""

    @pytest.mark.parametrize("model_name,expected_dim", [
        ("vit_tiny_patch16_224", 192),
        ("resnet18", 512),
    ])
    def test_feature_capture_shape(self, model_name, expected_dim):
        model = timm.create_model(model_name, pretrained=False, num_classes=10)
        features = register_feature_capture(model)

        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            logits = model(x)

        assert "hidden" in features
        assert features["hidden"].shape == (2, expected_dim)
        assert logits.shape == (2, 10)

    @pytest.mark.parametrize("model_name", ["vit_tiny_patch16_224", "resnet18"])
    def test_gradient_flow(self, model_name):
        """Ensure gradients flow through the captured features."""
        model = timm.create_model(model_name, pretrained=False, num_classes=10)
        features = register_feature_capture(model)

        x = torch.randn(2, 3, 224, 224)
        logits = model(x)

        # Loss on hidden features should produce gradients.
        loss = features["hidden"].sum() + logits.sum()
        loss.backward()

        # Check that at least some parameters have gradients.
        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                       for p in model.parameters())
        assert has_grad


# ---------------------------------------------------------------------------
# num_features universality test
# ---------------------------------------------------------------------------

class TestNumFeatures:
    """Validate that model.num_features works across architectures."""

    @pytest.mark.parametrize("model_name,expected_dim", [
        ("vit_tiny_patch16_224", 192),
        ("resnet18", 512),
    ])
    def test_num_features_attribute(self, model_name, expected_dim):
        model = timm.create_model(model_name, pretrained=False, num_classes=10)
        assert hasattr(model, "num_features")
        assert model.num_features == expected_dim


# ---------------------------------------------------------------------------
# Spectral norm classifier skip test
# ---------------------------------------------------------------------------

class TestSpectralNormClassifierSkip:
    """Verify spectral norm skips the classifier for all architectures."""

    @pytest.mark.parametrize("model_name", ["vit_tiny_patch16_224", "resnet18"])
    def test_classifier_not_normed(self, model_name):
        from src.spectral_norm import apply_spectral_norm

        model = timm.create_model(model_name, pretrained=False, num_classes=10)
        classifier = model.get_classifier()

        apply_spectral_norm(model, skip_head=True)

        # The classifier should NOT have spectral norm applied.
        from torch.nn.utils.parametrize import is_parametrized
        assert not is_parametrized(classifier, "weight"), (
            f"Classifier of {model_name} should not have spectral norm"
        )


# ---------------------------------------------------------------------------
# Subset sampler labels support
# ---------------------------------------------------------------------------

class TestSubsetSamplerLabels:
    """Verify _get_targets works with .labels attribute (STL-10 pattern)."""

    def test_labels_attribute(self):
        from src.subset_sampler import _get_targets
        import numpy as np

        class FakeSTL10:
            labels = np.array([0, 1, 2, 3, 4])

        targets = _get_targets(FakeSTL10())
        assert list(targets) == [0, 1, 2, 3, 4]

    def test_targets_attribute_preferred(self):
        """If both .targets and .labels exist, .targets should win."""
        from src.subset_sampler import _get_targets

        class FakeBoth:
            targets = [10, 20, 30]
            labels = [1, 2, 3]

        targets = _get_targets(FakeBoth())
        assert list(targets) == [10, 20, 30]
