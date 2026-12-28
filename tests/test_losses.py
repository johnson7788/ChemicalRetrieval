import pytest
import torch

from chemretrieval.training.losses import (
    anchored_infonce,
    cross_modal_matching_loss,
    multilabel_constraint_loss,
    symmetric_infonce,
)


def test_symmetric_infonce_small_when_aligned():
    aligned = torch.eye(4) * 3.0 - 0.5
    misaligned = torch.zeros(4, 4)
    torch.manual_seed(0)
    random = torch.randn(4, 4)
    assert symmetric_infonce(aligned) < symmetric_infonce(random)
    assert symmetric_infonce(misaligned) > symmetric_infonce(aligned)


def test_cross_modal_matching_loss():
    good = torch.eye(4) * 4.0 - 2.0
    bad = torch.full((4, 4), -2.0)
    assert cross_modal_matching_loss(good) < cross_modal_matching_loss(bad)
    with pytest.raises(ValueError):
        cross_modal_matching_loss(torch.zeros(2, 3))
    with pytest.raises(ValueError):
        symmetric_infonce(torch.zeros(2, 3))


def test_losses_backpropagate():
    x = torch.randn(4, 8, requires_grad=True)
    y = torch.randn(4, 8, requires_grad=True)
    loss = symmetric_infonce(x @ y.T) + cross_modal_matching_loss(x @ y.T)
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_anchored_infonce_and_attribute_loss():
    anchors = torch.randn(6, 8)
    candidates = torch.randn(3, 8)
    targets = torch.tensor([0, 0, 1, 1, 2, 2])
    loss = anchored_infonce(anchors, candidates, targets)
    assert loss.ndim == 0 and torch.isfinite(loss)
    empty = anchored_infonce(torch.zeros(0, 8), candidates, torch.zeros(0, dtype=torch.long))
    assert float(empty) == 0.0
    logits = torch.randn(3, 5)
    targets2 = torch.randint(0, 2, (3, 5)).float()
    assert torch.isfinite(multilabel_constraint_loss(logits, targets2))
    with pytest.raises(ValueError):
        multilabel_constraint_loss(logits, torch.zeros(3, 4))
