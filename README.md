# VAE on MNIST

A PyTorch implementation of a Variational Autoencoder (VAE) trained on MNIST, studying the effect of KL annealing and latent dimensionality on generation quality and posterior collapse.

Two encoder/decoder architectures are compared:
- **Legacy** — LeNet5-inspired (Conv → Sigmoid → AvgPool)
- **Modern** — BatchNorm + ReLU with strided convolutions

Experiments are run on two dataset splits: digits 0–1 (MNIST-2) and all 10 digits (MNIST-10).

![Sample progression across training](assets/sample_progression.png)

---

## Results

**Sample quality.** On MNIST-2, even a 1-dimensional latent space produces recognisable digits by the final epoch — the task is simple enough that $d=1$ captures the main axis of variation. On MNIST-10, a small latent space ($d=5$) visibly limits expressivity: samples are blurrier and class diversity is lower. With $d=20$ and annealing, the model converges to sharper, more class-diverse samples.

**KL annealing effect.** With fixed $\beta=1$, the KL term competes with reconstruction from epoch 0. Annealing lets the model learn a good reconstruction first, then gradually use the latent space — resulting in a higher final KL divergence and lower reconstruction error. The benefit is especially clear on MNIST-10 where the richer data distribution requires a more expressive latent code.

**Active dimensions.** KL annealing consistently preserves more active latent dimensions. Without annealing, the strong early KL penalty causes the encoder to abandon dimensions it hasn't yet found useful, and they never recover. On MNIST-10 with $d=20$, annealing nearly doubles the number of active dimensions compared to fixed $\beta=1$ training.

Full plots and analysis are in [notebooks/VAE_MNIST_Analysis.ipynb](notebooks/VAE_MNIST_Analysis.ipynb).

---

## Quickstart

Generate images from a pretrained model (no training required):

```bash
python generate.py
```

This loads `pretrained/mnist10_d20_legacy_anneal.pth` by default and saves a grid of 5 generated samples to `generated.png`.

Options:

```
--weights_path   Path to .pth weights file  (default: pretrained/mnist10_d20_legacy_anneal.pth)
--latent_dim     Latent space dimension      (default: 20)
--num_of_samples Number of images to sample  (default: 5)
--modern         Use ModernEncoder/Decoder   (flag, off by default)
--output         Output image path           (default: generated.png)
```

Example — generate 10 samples from the MNIST-2 pretrained model:

```bash
python generate.py --weights_path pretrained/mnist2_d20_legacy_anneal.pth --num_of_samples 10
```

---

## Setup

### With uv (recommended)

```bash
uv sync
```

Then either prefix commands with `uv run`:

```bash
uv run python generate.py
```

Or activate the venv and run directly:

```bash
source .venv/bin/activate   # Windows: .venv\Scripts\activate
python generate.py
```

### With conda

```bash
conda create -n vae python=3.11
conda activate vae
pip install -r requirements.txt
```

---

## Running Experiments

To reproduce all training runs:

```bash
uv run python run_experiments.py
# or: python run_experiments.py
```

This trains 6 configurations (varying dataset, latent dim, and annealing) and saves:
- Model weights to `results/models/`
- Loss curves and sample histories to `results/data/` (pickle)

Experiment configs are defined at the top of [run_experiments.py](run_experiments.py). Commented-out entries show Modern architecture variants that can be enabled.

---

## Analysis Notebooks

| Notebook | Description |
|---|---|
| [notebooks/VAE_MNIST_Analysis.ipynb](notebooks/VAE_MNIST_Analysis.ipynb) | Sample evolution, KL annealing study, active dimensions analysis |
| [notebooks/VAE_Experiments.ipynb](notebooks/VAE_Experiments.ipynb) | Raw experiment runs and exploration |

The analysis notebook loads results from `results/data/` and produces plots via functions in [plot.py](plot.py).

---

## Repo Structure

```
.
├── model.py            # VAE, Encoder, Decoder, ModernEncoder, ModernDecoder
├── data.py             # MNIST dataloaders (2-digit and 10-digit splits)
├── train.py            # train_one_epoch, val_one_epoch, train_vae_experiment
├── evaluate.py         # count_active_units (posterior collapse metric)
├── run_experiments.py  # Runs all training configurations
├── generate.py         # Generate images from a pretrained model
├── plot.py             # Shared plotting utilities
├── pretrained/         # Committed pretrained weights
└── notebooks/          # Jupyter analysis notebooks
```

---

## Key Design Choices

**Injectable encoder/decoder.** `VAE` accepts encoder and decoder classes as arguments, making it easy to swap architectures without changing any training code.

**KL annealing.** When `use_annealing=True`, the KL weight β increases linearly from 0 to 1 over the first 10 epochs (`β = min(1, epoch / 10)`). This prevents the model from learning to ignore the latent space early in training (posterior collapse).

**Active units metric.** A latent dimension is considered "active" if the variance of its encoder means across the dataset exceeds a threshold: `Var_x[μ_i(x)] > 0.01`. Dimensions where the encoder output is constant are collapsed — the model is not using them.
