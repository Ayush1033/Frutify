# Fruit quality detector (prototype)

Simple prototype that inspects an image of a fruit and returns `good` or `bad` using a lightweight heuristic.

Setup (Windows):

1. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Run the server:

```powershell
python app.py
```

4. Test with `run_predict.py` (in a separate terminal):

```powershell
python run_predict.py path\to\fruit.jpg
```

Notes and next steps:

- This is a rule-based prototype located in `model.py`. For production accuracy, train a CNN (transfer learning) on labeled images of good/bad fruits.
- I can add a training pipeline (PyTorch/TensorFlow) and notebook if you'd like.
