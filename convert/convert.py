"""
Converts ycalk/AIImageDetector (model.pt) to model.onnx for use with onnxruntime-web so the model can be used client side.
Output: ../extension/weights/model.onnx
"""

import torch
import torch.nn as nn
from torchvision import models
from huggingface_hub import hf_hub_download
from pathlib import Path

REPO_ID = "ycalk/AIImageDetector"
FILENAME = "model.pt"
OUTPUT = Path(__file__).parent.parent / "extension" / "weights" / "model.onnx"

# Standard ImageNet preprocessing — ResNet-18 expects:
#   input:  float32 [1, 3, 224, 224]  (NCHW, normalized)
#   output: float32 [1, num_classes]
INPUT_SHAPE = (1, 3, 224, 224)


def load_model(path: str) -> nn.Module:
    print(f"Loading model from {path} ...")

    # Try loading as a full saved model first
    try:
        model = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(model, nn.Module):
            print("  Loaded as full nn.Module")
            model.eval()
            return model
    except Exception as e:
        print(f"  Full model load failed: {e}")

    # Fall back: assume it's a state_dict for ResNet-18
    print("  Treating as state_dict, building ResNet-18 ...")
    state_dict = torch.load(path, map_location="cpu", weights_only=True)

    # Detect number of output classes from the final fc layer
    fc_weight_key = next(k for k in state_dict if "fc.weight" in k)
    num_classes = state_dict[fc_weight_key].shape[0]
    print(f"  Detected {num_classes} output class(es)")

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def inspect_output(model: nn.Module) -> None:
    dummy = torch.zeros(INPUT_SHAPE)
    with torch.no_grad():
        out = model(dummy)
    print(f"  Output shape: {out.shape}  (raw logits: {out.tolist()})")
    num_classes = out.shape[1]
    if num_classes == 2:
        print("  Binary classifier — class 0 vs class 1")
        print("  NOTE: verify which index = 'ai' and which = 'real' after export")
    else:
        print(f"  {num_classes}-class output")


def export_onnx(model: nn.Module, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(INPUT_SHAPE)

    print(f"Exporting to {output_path} ...")
    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        opset_version=17,
        input_names=["input"],
        output_names=["output"],
        dynamo=False,
    )
    size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"  Saved — {size_mb:.1f} MB")


def main() -> None:
    print(f"Downloading {FILENAME} from {REPO_ID} ...")
    path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME)
    print(f"  Cached at {path}")

    model = load_model(path)
    print("Inspecting output ...")
    inspect_output(model)
    export_onnx(model, OUTPUT)
    print("\nDone. Next step: load ../extension/weights/model.onnx with onnxruntime-web")


if __name__ == "__main__":
    main()
