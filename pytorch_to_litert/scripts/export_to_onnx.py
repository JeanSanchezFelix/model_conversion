import argparse
from pathlib import Path

import torch


def parse_shape(shape_text: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in shape_text.split(","))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a PyTorch model to ONNX.")
    parser.add_argument("--weights", required=True, help="Path to .pt/.pth file")
    parser.add_argument("--output", required=True, help="Path to output .onnx file")
    parser.add_argument(
        "--input-shape",
        default="1,3,224,224",
        help="Input tensor shape as comma-separated ints (default: 1,3,224,224)",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    args = parser.parse_args()

    weights_path = Path(args.weights)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Assumes serialized full model object; adapt for state_dict-only checkpoints if needed.
    model = torch.load(weights_path, map_location="cpu")
    model.eval()

    input_shape = parse_shape(args.input_shape)
    dummy_input = torch.randn(*input_shape)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )

    print(f"ONNX export complete: {output_path}")


if __name__ == "__main__":
    main()
