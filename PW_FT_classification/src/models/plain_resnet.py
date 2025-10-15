# Modified PlainResNet implementation + PR / Doc notes
# File: PW_FT_classification/src/models/plain_resnet.py
"""
Significant refactor of PlainResNetClassifier to:
- Support optional pretrained weights (clean loading of torchvision state dicts)
- Allow freezing the backbone
- Properly handle ResNet-18 and ResNet-50 feature dimensions
- Provide forward(), save()/load() helpers and a more robust feat_init()
- Add detailed docstrings and type hints
"""
import os
from collections import OrderedDict
from typing import Optional

import torch
import torch.nn as nn
from torchvision.models.resnet import ResNet, BasicBlock, Bottleneck

try:
    from torch.hub import load_state_dict_from_url
except Exception:
    from torch.utils.model_zoo import load_url as load_state_dict_from_url  # type: ignore

__all__ = [
    'PlainResNetClassifier'
]

model_urls = {
    'resnet18': 'https://download.pytorch.org/models/resnet18-f37072fd.pth',
    'resnet50': 'https://download.pytorch.org/models/resnet50-0676ba61.pth'
}


class ResNetBackbone(ResNet):
    """Small wrapper around torchvision.models.resnet.ResNet to be used as a backbone.

    It exposes the same interface but keeps _forward_impl simple for feature extraction.
    """

    def __init__(
        self,
        block,
        layers,
        **kwargs,
    ):
        super().__init__(block=block, layers=layers, **kwargs)

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        # Same forward as torchvision ResNet but we stop after the global avgpool and flatten.
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x


class PlainResNetClassifier(nn.Module):
    """ResNet-based classifier with flexible options.

    Features:
      - choose resnet18 or resnet50
      - optionally load pretrained imagenet weights (clean handling of fc/extra keys)
      - option to freeze backbone weights
      - convenience save/load helpers
    """

    name = 'PlainResNetClassifier'

    def __init__(
        self,
        num_cls: int = 10,
        num_layers: int = 18,
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        self.num_cls = num_cls
        self.num_layers = num_layers
        self.pretrained = pretrained
        self.freeze_backbone = freeze_backbone

        self.feature: Optional[ResNetBackbone] = None
        self.classifier: Optional[nn.Linear] = None
        self.criterion_cls: Optional[nn.Module] = None

        self._setup_net()
        self.setup_criteria()

        if self.pretrained:
            # attempt to load imagenet weights for the backbone
            try:
                self.feat_init()
            except Exception as e:
                # do not fail hard on weight load — print a helpful message
                print(f"Warning: failed to load pretrained weights: {e}")

        if self.freeze_backbone and self.feature is not None:
            for p in self.feature.parameters():
                p.requires_grad = False

    def _setup_net(self) -> None:
        kwargs = {}
        if self.num_layers == 18:
            block = BasicBlock
            layers = [2, 2, 2, 2]
            url = model_urls['resnet18']
        elif self.num_layers == 50:
            block = Bottleneck
            layers = [3, 4, 6, 3]
            url = model_urls['resnet50']
        else:
            raise ValueError('ResNet Type not supported: choose 18 or 50')

        self.feature = ResNetBackbone(block, layers, **kwargs)

        # Determine feature dim (ResNet final embedding size)
        feat_dim = 512 * block.expansion
        self.classifier = nn.Linear(feat_dim, self.num_cls)

        # Save URL for pretrained init
        self._pretrained_url = url

    def setup_criteria(self) -> None:
        """Set up training criterion(s)."""
        self.criterion_cls = nn.CrossEntropyLoss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert self.feature is not None and self.classifier is not None
        feats = self.feature(x)
        logits = self.classifier(feats)
        return logits

    def feat_init(self) -> None:
        """Load pretrained weights from torchvision model urls and map them into the backbone.

        This logic strips out irrelevant keys (like the final fully-connected layer 'fc') and
        handles common 'module.' prefixes from DataParallel checkpoints.
        """
        assert self.feature is not None

        # Download state dict
        state_dict = load_state_dict_from_url(self._pretrained_url, progress=True)
        if state_dict is None:
            raise RuntimeError('Failed to download pretrained weights')

        # Normalize keys: remove module. prefix if present
        new_state = OrderedDict()
        for k, v in state_dict.items():
            new_k = k
            if new_k.startswith('module.'):
                new_k = new_k.replace('module.', '')
            # torchvision checkpoints have a final 'fc.weight'/'fc.bias' which we don't want to load
            if new_k.startswith('fc.'):
                continue
            new_state[new_k] = v

        # Try to load into backbone with strict=False so missing keys are allowed
        load_res = self.feature.load_state_dict(new_state, strict=False)
        print('feat_init: missing_keys =', load_res.missing_keys)
        print('feat_init: unexpected_keys =', load_res.unexpected_keys)

    def save(self, path: str) -> None:
        """Save model state dict (including classifier)."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.state_dict(), path)

    def load(self, path: str, map_location: Optional[str] = None) -> None:
        """Load a saved state dict into the model."""
        state = torch.load(path, map_location=map_location)
        self.load_state_dict(state)


# ------------------------ PR / CHANGELOG / README suggestions ------------------------
# The bottom of this file contains recommended text for the repository CHANGELOG and
# README that should accompany this refactor. When creating the pull request, include
# these notes in the PR description or the repository documentation.

# PR Title suggestion:
# "Refactor: Flexible PlainResNetClassifier with pretrained loading, freezing and helpers"

# PR Description (short):
# - Add support for optional pretrained ImageNet weights (cleanly handled and fc-stripped)
# - Add freeze_backbone option to easily fine-tune classifier only
# - Add forward(), save() and load() helper methods
# - Improve robustness of weight loading and print missing/unexpected keys
# - Add docstrings and type hints for maintainability

# Suggested CHANGELOG entry:
# ### Added
# - `PlainResNetClassifier(pretrained=True|False, freeze_backbone=True|False)`
# - `save()` / `load()` utilities for model checkpointing
# ### Changed
# - Robustify pretrained weight loading: ignore `fc.*` keys and `module.` prefixes
# - Proper feature-dimension handling for ResNet-18 and ResNet-50

# Suggested README update (short snippet):
# ### Model: PlainResNetClassifier
# The `PlainResNetClassifier` is a small ResNet-based classifier that supports:
# - `num_layers=18|50` to select ResNet variants
# - `pretrained=True` to initialize backbone from ImageNet weights (fc is ignored)
# - `freeze_backbone=True` to freeze backbone parameters and train only the classifier head
# Usage example:
# ```py
# model = PlainResNetClassifier(num_cls=20, num_layers=50, pretrained=True, freeze_backbone=True)
# logits = model(torch.randn(8, 3, 224, 224))
# ```

# Testing notes:
# - Run a quick forward pass on random input to ensure shapes match.
# - Try `pretrained=True` and inspect printed missing/unexpected keys.
# - Try `freeze_backbone=True` and assert backbone parameters have `requires_grad=False`.
