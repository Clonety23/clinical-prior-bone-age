import torch

from cpa_baa import ClinicalPriorBank


def test_selects_nearest_prototype() -> None:
    prototypes = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    attention_maps = torch.stack((torch.zeros(4, 4), torch.ones(4, 4)))
    bank = ClinicalPriorBank(prototypes, attention_maps)

    prior, group_index, similarities = bank.select(
        torch.tensor([[0.1, 0.9]]),
        image_size=(8, 8),
    )

    assert group_index.tolist() == [1]
    assert prior.shape == (1, 1, 8, 8)
    assert torch.allclose(prior, torch.ones_like(prior))
    assert similarities.shape == (1, 2)


def test_rejects_mismatched_group_counts() -> None:
    try:
        ClinicalPriorBank(torch.ones(2, 4), torch.ones(3, 8, 8))
    except ValueError as error:
        assert "group counts" in str(error)
    else:
        raise AssertionError("mismatched group counts were accepted")

