import argparse
from pathlib import Path

import tensorflow as tf


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a TensorFlow SavedModel to LiteRT/TFLite format."
    )
    parser.add_argument("--savedmodel-dir", required=True, help="SavedModel directory")
    parser.add_argument("--output", required=True, help="Output .tflite file path")
    parser.add_argument(
        "--quantization",
        choices=["none", "dynamic", "float16"],
        default="none",
        help="Optional post-training quantization",
    )
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    converter = tf.lite.TFLiteConverter.from_saved_model(args.savedmodel_dir)

    if args.quantization == "dynamic":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    elif args.quantization == "float16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]

    tflite_model = converter.convert()
    output_path.write_bytes(tflite_model)

    print(f"TFLite conversion complete: {output_path}")


if __name__ == "__main__":
    main()
