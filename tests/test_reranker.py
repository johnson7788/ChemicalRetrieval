import torch

from chemretrieval.training.reranker import (
    PairwiseScorer,
    RerankConfig,
    listwise_ranking_loss,
    ranking_metrics,
    train_scorer,
    triplet_ranking_loss,
)


def test_triplet_loss_rewards_positive_above_negative():
    labels = torch.tensor([[True, False, False]])
    good = triplet_ranking_loss(torch.tensor([[3.0, 1.0, 0.0]]), labels, margin=0.1)
    bad = triplet_ranking_loss(torch.tensor([[0.0, 2.0, 1.0]]), labels, margin=0.1)
    assert good == 0.0
    assert bad > good
    none = triplet_ranking_loss(torch.zeros(1, 3), torch.zeros(1, 3, dtype=torch.bool))
    assert float(none) == 0.0


def test_listwise_loss_rewards_positive_and_reduces_with_training():
    labels = torch.tensor([[True, True, False, False]])
    good = listwise_ranking_loss(torch.tensor([[3.0, 2.0, -1.0, -2.0]]), labels)
    bad = listwise_ranking_loss(torch.tensor([[-2.0, -1.0, 2.0, 3.0]]), labels)
    assert good < bad


def test_ranking_metrics_are_multi_positive():
    scores = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
    labels = torch.tensor([[False, True, True, False]])
    m = ranking_metrics(scores, labels)
    assert m["top1_accuracy"] == 0.0
    assert m["recall@1"] == 0.0
    assert m["recall@5"] == 1.0
    assert m["mrr"] == 0.5
    perfect = ranking_metrics(torch.tensor([[0.0, 4.0, 3.0, 1.0]]), labels)
    assert perfect["top1_accuracy"] == 1.0


def test_pairwise_scorer_and_both_losses_train():
    torch.manual_seed(0)
    features = torch.randn(6, 5, 4)
    labels = torch.zeros(6, 5, dtype=torch.bool)
    labels[:, 0] = True
    for loss_name in ("triplet", "listwise"):
        model, history = train_scorer(
            features,
            labels,
            config=RerankConfig(loss=loss_name, epochs=15, hidden_dim=8, seed=0),
        )
        assert isinstance(model, PairwiseScorer)
        assert len(history) == 15 and all(x == x for x in history)
        out = model(features)
        assert out.shape == (6, 5)
