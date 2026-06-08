import argparse
from pathlib import Path

import onnx
from onnx_tf.backend import prepare


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert an ONNX model to TensorFlow SavedModel."
    )
    parser.add_argument("--onnx", required=True, help="Path to input .onnx file")
    parser.add_argument(
        "--output-dir", required=True, help="Directory for TensorFlow SavedModel output"
    )
    args = parser.parse_args()

    onnx_path = Path(args.onnx)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    onnx_model = onnx.load(str(onnx_path))
    tf_rep = prepare(onnx_model)
    tf_rep.export_graph(str(output_dir))

    print(f"SavedModel export complete: {output_dir}")


if __name__ == "__main__":
    main()
