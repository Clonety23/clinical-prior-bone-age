import argparse
import json
from pathlib import Path

import torch

from cpa_baa import ClinicalPriorBank, ClinicalPriorRegressor, load_grayscale_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run single-image bone age inference")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--prior-bank", required=True, type=Path)
    parser.add_argument("--input-size", default=224, type=int)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def checkpoint_state(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    value = torch.load(path, map_location=device, weights_only=True)
    if isinstance(value, dict) and "model_state_dict" in value:
        value = value["model_state_dict"]
    if not isinstance(value, dict):
        raise ValueError("checkpoint must contain a state dictionary")
    return value


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    model = ClinicalPriorRegressor().to(device)
    model.load_state_dict(checkpoint_state(args.checkpoint, device))
    model.eval()

    prior_bank = ClinicalPriorBank.from_npz(args.prior_bank).to(device)
    image = load_grayscale_image(args.image, size=args.input_size).to(device)

    with torch.inference_mode():
        output = model(image, prior_bank)

    group = int(output["group_index"].item())
    result = {
        "bone_age_months": round(float(output["prediction"].item()), 2),
        "selected_group": group,
        "similarity": round(float(output["similarities"][0, group].item()), 4),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

