# 🧠 MNIST Digit Classifier

A convolutional neural network that classifies handwritten digits (0–9), packaged as a **live Gradio app** rather than a notebook.

## What it does

- Trains a CNN on the MNIST dataset with PyTorch (downloaded automatically on first run — not committed)
- Saves the trained weights to `digit_classifier.pth`
- Serves predictions through a Gradio interface: upload or draw a digit, get the predicted class

## Project structure

```
├── app.py                 # Gradio interface
├── train.py               # training loop
├── model.py               # CNN architecture
├── mnist_model.py         # model wrapper / loading helpers
├── utils.py               # data loading and preprocessing
├── digit_classifier.pth   # trained weights
├── requirements.txt
└── .gitignore
```

## Run it

```bash
git clone https://github.com/Fares7-coder/MNIST-Digit-Classifier.git
cd MNIST-Digit-Classifier
pip install -r requirements.txt
python app.py
```

Then open the local URL Gradio prints (usually `http://127.0.0.1:7860`).

To retrain from scratch:

```bash
python train.py
```

## Tech

Python · PyTorch · torchvision · Gradio · NumPy · Matplotlib

## What I'd improve next

- [ ] Report test accuracy in this README (and add a confusion matrix image)
- [x] Add a `.gitignore` and stop committing `__pycache__/` and the dataset
- [x] Delete the duplicate `torch.txt` (identical to `requirements.txt`)
- [ ] Add a `Dockerfile` so the demo runs anywhere

---

**Fares Naga** — [LinkedIn](https://www.linkedin.com/in/fares-naga) · [GitHub](https://github.com/Fares7-coder)
