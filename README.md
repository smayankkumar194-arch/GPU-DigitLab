# GPU DigitLab — CUDA-Accelerated Handwritten Digit Recognition

A Python/PyTorch capstone training a compact CNN on MNIST (60,000 training and 10,000 test images). PyTorch dispatches convolutions, matrix operations and backpropagation to CUDA on NVIDIA GPUs. No custom CUDA C++ kernel is required. The default run refuses to silently fall back to CPU.

## Setup
Use an NVIDIA GPU environment (e.g. Coursera GPU lab if compatible, or Google Colab with GPU runtime). Install a CUDA-enabled PyTorch build appropriate to your driver using https://pytorch.org/get-started/locally/ . Then install matching torchvision and other dependencies (`python -m pip install -r requirements.txt`). Confirm `python -c "import torch; print(torch.cuda.is_available())"` prints True. Internet is required for first MNIST download. If unavailable, use `--dataset digits` for the bundled scikit-learn dataset (smaller, 1,797 samples). Prefer MNIST for the capstone evidence.

## Run
```bash
bash run.sh
# custom parameters
python main.py --device cuda --dataset mnist --epochs 5 --batch-size 128 --output results/gpu
# optional matched CPU/GPU comparison
bash benchmark.sh
# local CPU smoke test (NOT GPU evidence)
python main.py --device cpu --dataset digits --epochs 1 --output smoke_test
```
CLI also supports `--lr`, `--seed`, `--data`. Training time includes loading, transfers, optimization and synchronization, excludes model initialization, evaluation and plotting. Compare matched benchmark epochs and report actual results; speedup is not guaranteed. CPU and GPU floating-point calculations may differ.

## Design
Two convolution/ReLU/max-pool stages extract features; adaptive pooling and a linear classifier produce ten logits. Cross-entropy computes the loss; Adam updates weights. Training batches and model parameters reside on the selected device during computation. Evaluation uses a held-out test set without gradient tracking. Accuracy is the fraction of correct predictions.

## Evidence and submission
Each run writes metrics.csv, predictions.csv, run_info.json, model.pt, learning_curves.png and sample_predictions.png. Shell scripts also record stdout/stderr. Run `zip -r execution-proof.zip results` after a successful GPU run. Commit the measured logs, CSVs and plots to your own public repository; do not commit large downloaded data unnecessarily. Record a 5–10 minute walkthrough showing actual hardware, CLI, architecture, metrics and challenges. Read PRESENTATION.md. No GPU results are bundled or claimed.
