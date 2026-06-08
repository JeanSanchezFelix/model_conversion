# PyTorch to LiteRT Pipeline

This notebook/script pair runs the complete conversion flow in one place:

1. PyTorch model -> ONNX
2. ONNX -> TensorFlow SavedModel
3. SavedModel -> TFLite (`.tflite`)

## Setup

Run this once per environment.

```python
%pip install -r requirements.txt jupyter ipykernel
```

```python
from pathlib import Path

import onnx
import tensorflow as tf
import torch

REPO_ROOT = Path(".").resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "model_conversion" / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

ONNX_PATH = ARTIFACTS_DIR / "model.onnx"
SAVEDMODEL_DIR = ARTIFACTS_DIR / "saved_model"
TFLITE_PATH = ARTIFACTS_DIR / "model.tflite"

print("Repo root:", REPO_ROOT)
print("Artifacts dir:", ARTIFACTS_DIR)
```

## 1) Load PyTorch model

```python
WEIGHTS_PATH = ARTIFACTS_DIR / "mobilenet_v2_best_model.pth"

from torchvision.models import mobilenet_v2

checkpoint = torch.load(WEIGHTS_PATH, map_location="cpu")

state_dict = (
    checkpoint["state_dict"]
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint
    else checkpoint
)
num_classes = state_dict["classifier.1.weight"].shape[0]

model = mobilenet_v2(num_classes=num_classes)
model.load_state_dict(state_dict, strict=True)

model.eval()

print(model.eval())
print("Model ready for export.")
```

## 2) Export PyTorch -> ONNX

```python
dummy_input = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    model,
    dummy_input,
    str(ONNX_PATH),
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    dynamo=False,
)

print("ONNX exported to:", ONNX_PATH)
```

## 3) Convert ONNX -> TensorFlow SavedModel

```python
from onnx_tf.backend import prepare

onnx_model = onnx.load(str(ONNX_PATH))
tf_rep = prepare(onnx_model)
tf_rep.export_graph(str(SAVEDMODEL_DIR))

print("SavedModel exported to:", SAVEDMODEL_DIR)
```

## 4) Convert SavedModel -> TFLite (LiteRT)

Set `QUANTIZATION` to one of: `none`, `dynamic`, `float16`.

```python
QUANTIZATION = "none"  # 'none' | 'dynamic' | 'float16'

converter = tf.lite.TFLiteConverter.from_saved_model(str(SAVEDMODEL_DIR))

if QUANTIZATION == "dynamic":
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
elif QUANTIZATION == "float16":
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]

tflite_model = converter.convert()
TFLITE_PATH.write_bytes(tflite_model)

print("TFLite model exported to:", TFLITE_PATH)
print("Size (bytes):", TFLITE_PATH.stat().st_size)
```

## 5) Quick sanity check

```python
interpreter = tf.lite.Interpreter(model_path=str(TFLITE_PATH))
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("Input details:", input_details)
print("Output details:", output_details)
```
