import json
from pathlib import Path

import torch

from chemretrieval.encoders.graph import GraphEncoderConfig, MolecularGraphEncoder
from chemretrieval.encoders.multimodal import MultimodalChemModel, MultimodalConfig
from chemretrieval.training.ablation import hard_negative_margin_loss


def test_hard_negative_margin_rewards_positive_above_negative():
    good = torch.tensor([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]])
    bad = torch.tensor([[0.0, 4.0, 0.0], [0.0, 0.0, 4.0], [4.0, 0.0, 0.0]])
    anchors = torch.tensor([0, 1, 2])
    negs = torch.tensor([1, 2, 0])
    loss_good = hard_negative_margin_loss({"sim": good}, anchors, negs, margin=0.1)
    loss_bad = hard_negative_margin_loss({"sim": bad}, anchors, negs, margin=0.1)
    assert loss_good == 0.0
    assert loss_bad > 0.0


def test_shared_trunk_ablation_and_independent_trunks():
    torch.manual_seed(0)
    enc = MolecularGraphEncoder(GraphEncoderConfig(hidden_dim=16, num_layers=1))
    shared = MultimodalChemModel(enc, MultimodalConfig(encoder_dim=16, shared_trunk=True))
    assert shared.shared_trunk is not None
    separate = MultimodalChemModel(enc, MultimodalConfig(encoder_dim=16, shared_trunk=False))
    assert separate.shared_trunk is None
    assert len(separate.independent_trunks) == 3
    z = separate.encode_text(torch.randn(2, 512))
    assert z.shape == (2, 96)
    assert torch.allclose(z.norm(dim=1), torch.ones(2), atol=1e-5)
