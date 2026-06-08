# PyTorch to LiteRT Conversion

This folder contains utilities and notes to convert a trained PyTorch model into a LiteRT-compatible `.tflite` model for Android inference.

## Goal

Convert:

1. `PyTorch (.pt/.pth)`
2. `ONNX (.onnx)`
3. `TensorFlow SavedModel`
4. `LiteRT / TensorFlow Lite (.tflite)`

## Folder Layout

- `scripts/export_to_onnx.py`: Export a PyTorch model to ONNX.
- `scripts/convert_onnx_to_savedmodel.py`: Convert ONNX to TensorFlow SavedModel.
- `scripts/convert_savedmodel_to_tflite.py`: Convert SavedModel to `.tflite`.
- `pytorch_to_litert.ipynb`: End-to-end Jupyter notebook pipeline, paired with `pytorch_to_litert.md` via Jupytext.
- `pytorch_to_litert.md`: Markdown-format Jupytext source for the notebook.
- `requirements.txt`: Python dependencies for conversion.

## Quick Start

1. Install dependencies:

```bash
pip install -r model_conversion/pytorch_to_litert/requirements.txt
```

2. Export to ONNX:

```bash
python model_conversion/pytorch_to_litert/scripts/export_to_onnx.py --help
```

3. Convert ONNX to SavedModel:

```bash
python model_conversion/pytorch_to_litert/scripts/convert_onnx_to_savedmodel.py --help
```

4. Convert SavedModel to TFLite:

```bash
python model_conversion/pytorch_to_litert/scripts/convert_savedmodel_to_tflite.py --help
```

## Run As Notebook

1. Open terminal in the conversion folder:

```bash
cd model_conversion/pytorch_to_litert
```

2. Install notebook tooling:

```bash
pip install -r requirements.txt jupyter ipykernel
```

3. Start Jupyter:

```bash
jupyter notebook
```

4. Open `pytorch_to_litert.ipynb` and run cells top-to-bottom.

To keep the notebook and Markdown source in sync, open and edit `pytorch_to_litert.md` with Jupytext-aware tooling, then save the notebook when you want the `.ipynb` copy refreshed.

## Notes

- LiteRT on Android consumes `.tflite` models.
- Post-training quantization (dynamic, float16, int8) can be enabled in the TFLite conversion step.
- If your PyTorch model has unsupported ops, you may need small architecture changes before export.
