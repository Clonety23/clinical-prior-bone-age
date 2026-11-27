import torch

from cpa_baa import ClinicalPriorBank, ClinicalPriorRegressor


def test_model_forward_shape() -> None:
    torch.manual_seed(7)
    model = ClinicalPriorRegressor().eval()
    bank = ClinicalPriorBank(
        prototypes=torch.randn(3, model.feature_dim),
        attention_maps=torch.rand(3, 1, 16, 16),
    )

    with torch.inference_mode():
        output = model(torch.rand(2, 1, 64, 64), bank)

    assert output["prediction"].shape == (2,)
    assert output["group_index"].shape == (2,)
    assert output["similarities"].shape == (2, 3)
    assert output["prior"].shape == (2, 1, 64, 64)

