import torch

from roque.model import PairwiseRouter


def test_pairwise_antisymmetry():
    torch.manual_seed(1)
    model = PairwiseRouter(4, 16).eval()
    x = torch.randn(3, 16)
    a = torch.tensor([0, 1, 2])
    b = torch.tensor([1, 2, 3])
    ab = model(x, a, b)
    ba = model(x, b, a)
    assert torch.allclose(ab, -ba, atol=1e-6)


def test_multi_candidate_scoring_shape():
    model = PairwiseRouter(4, 16).eval()
    scores = model.score(torch.randn(2, 16), torch.tensor([[0, 1], [2, 3]]))
    assert scores.shape == (2, 2)
