# ImageGuard — AI Image Classifier

Educational Python project with a Streamlit browser interface. Accepts JPG, JPEG and PNG and predicts AI-generated versus human-created imagery. Uses a pretrained Swin Transformer, not a model trained from scratch.

## Windows setup (Python 3.11 recommended)
1. Extract the ZIP and open the ImageGuard folder in VS Code.
2. Open Terminal > New Terminal and run:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

If Python 3.11 is not installed, install it from python.org first. Open http://localhost:8501 if the browser does not open automatically. The first analysis downloads model weights (roughly 350 MB); internet is required initially. Subsequent analyses use cached weights. No API key is needed. Images are processed locally. CPU is supported. Stop the server with Ctrl+C.

## Linux / Kali setup
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```
If venv is missing on Kali, install python3-venv through apt. Use a Python version supported by PyTorch.

## Demo and evaluation
Upload a known camera photo, then an image you generated with an AI tool. Click Analyze image after each upload. Try all three extensions and an invalid file. For an evaluation, collect at least 20 known camera photos and 20 known generated images, record predictions, and calculate accuracy = correct predictions / total. Do not claim measured accuracy before testing. A score above 70% is not proof; the low-confidence threshold is a display heuristic.

## Architecture
Upload -> validation -> RGB conversion -> model preprocessing -> Swin Transformer -> softmax -> class and scores.

## Attribution and limitations
Model: https://huggingface.co/Organika/sdxl-detector . Its card reports approximately 98.1% validation accuracy on its own validation data, not on this application's test images. The model is intended here for educational/noncommercial use. Human-created does not necessarily mean a camera photograph. New generators, edits, compression and screenshots can cause errors. No model weights are bundled; they are downloaded on first analysis.
