# Object Count Prediction using Neural Networks

A **feedforward neural network built from scratch in Python/NumPy** that predicts how many objects (1–5) a CLEVR-style 3D scene contains. No deep-learning framework is used: the dense layers, activations, softmax cross-entropy, **backpropagation**, **mini-batch SGD** (with momentum), dropout and **adaptive learning-rate schedules** are all written by hand and checked against numerical gradients.

![Sample scenes](results/sample_scenes.png)

---

## Highlights

| | |
|---|---|
| **Task** | 5-class classification: object count ∈ {1, 2, 3, 4, 5} |
| **Data** | 14,000 CLEVR-style rendered scenes, balanced: **10,000 train** / 2,000 validation / 2,000 test |
| **Model** | MLP `1728 → 512 → 256 → 128 → 5`, ReLU, dropout 0.3 |
| **Training** | Mini-batch SGD (batch 64, Nesterov momentum 0.9, L2 weight decay), reduce-on-plateau learning rate, early stopping |
| **Test accuracy** | **89.05%** (validation 89.85%) (see [Results](#results)) |
| **Dependencies** | NumPy, Pillow (matplotlib for plots, pytest for tests) |

---

## Project structure

```
object-count-prediction/
├── main.py                      # CLI: generate | preprocess | train | evaluate | predict | experiments | all
├── configs/
│   └── default.json             # every hyper-parameter in one place
├── objcount/
│   ├── data/
│   │   ├── generator.py         # CLEVR-style 3D scene renderer (dataset creation)
│   │   ├── preprocessing.py     # background subtraction, resize, split, standardise
│   │   ├── augmentation.py      # random horizontal flips
│   │   └── loader.py            # mini-batch iterator
│   ├── nn/                      # the from-scratch neural-network library
│   │   ├── layers.py            # Dense layer (forward + backward)
│   │   ├── activations.py       # ReLU, Sigmoid, Tanh
│   │   ├── regularization.py    # inverted Dropout
│   │   ├── losses.py            # softmax + cross-entropy
│   │   ├── network.py           # NeuralNetwork: build, forward, backprop, save/load
│   │   ├── optimizers.py        # SGD with momentum / Nesterov / weight decay
│   │   └── schedulers.py        # constant, step, exponential, reduce-on-plateau LR
│   ├── training/
│   │   ├── trainer.py           # training loop with validation + early stopping
│   │   └── metrics.py           # accuracy, confusion matrix, precision/recall/F1
│   ├── predict.py               # CountPredictor for new images
│   ├── visualize.py             # training curves, confusion matrix, sample grid
│   ├── config.py, utils.py
├── tests/                       # gradient check + unit tests (pytest)
├── results/                     # metrics, plots and experiment tables from the runs below
├── requirements.txt
└── .gitignore                   # data/, models/, logs/ are generated, not committed
```

---

## Setup

Requires **Python 3.9+**.

```bash
git clone https://github.com/bhavya191003/object-count-prediction.git
cd object-count-prediction
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to run

Run the whole pipeline (generate → preprocess → train → evaluate) with one command:

```bash
python main.py all
```

Or run each stage on its own:

```bash
python main.py generate       # render 14,000 scenes to data/raw/ (about 2 min on a multi-core laptop)
python main.py preprocess     # build data/processed/dataset.npz
python main.py train          # train; best model saved to models/best_model.npz
python main.py evaluate       # test metrics -> results/test_metrics.json + confusion matrix
python main.py experiments    # activation / depth / learning-rate comparison table
python main.py predict data/raw/images/scene_00000.png    # files or whole folders
pytest -q                     # unit tests, including the backprop gradient check
```

`predict` prints the predicted count with the softmax probability of every class:

```
scene_00000.png: predicted count = 3  (confidence 0.97 | 1:0.00  2:0.02  3:0.97  4:0.01  5:0.00)
```

All hyper-parameters live in [`configs/default.json`](configs/default.json). To try your own, copy the file and run `python main.py --config configs/my_config.json train`.

---

## Dataset

The original [CLEVR dataset](https://cs.stanford.edu/people/jcjohns/clevr/) (Johnson et al., 2017) has 3–10 objects per image, so it cannot give the 1–5 count classes this project targets. `objcount/data/generator.py` therefore renders **CLEVR-style scenes** with the same vocabulary of objects:

* **shapes:** sphere, cube, cylinder
* **colours:** the 8 CLEVR colours (gray, red, blue, green, brown, purple, cyan, yellow)
* **sizes:** small, large; **materials:** matte rubber, shiny metal (specular highlight)
* grey ground plane with a lighting gradient, soft shadows, and perspective (farther objects are smaller and higher in the frame)

A small software rasteriser draws cubes and cylinders as flat-shaded convex meshes (Lambert diffuse + Blinn-Phong specular), shades spheres per pixel, and supersamples 3× for anti-aliasing. Objects are placed so they never overlap heavily, which keeps every count well defined. Each image has its own seed, so the dataset is fully reproducible. Alongside the PNGs the generator writes `labels.csv` and a CLEVR-like `scenes.json` with every object's attributes and pixel position.

| Split | Images | Per class |
|---|---|---|
| Train | 10,000 | 2,000 |
| Validation | 2,000 | 400 |
| Test | 2,000 | 400 |

---

## Methodology

### 1. Preprocessing

1. **Background subtraction.** The ground plane is a vertical gradient, so the per-row median colour is a good background estimate. The foreground map is the largest absolute per-channel difference from it, so objects light up and the floor goes to ≈0.
2. **Downsampling.** The 160×120 map is area-averaged to 48×36 and flattened to **1,728 features**.
3. **Standardisation.** Per-feature z-score using the mean and standard deviation of the **training split only**. These statistics are saved inside the model file, so prediction uses exactly the same preprocessing.
4. **Stratified split** into train / validation / test with equal class counts.

A plain RGB-pixel input (`"features": "rgb"`) is kept as a baseline.

### 2. Architecture

```
input (1728)
  → Dense 512 → ReLU → Dropout(0.3)
  → Dense 256 → ReLU → Dropout(0.3)
  → Dense 128 → ReLU → Dropout(0.3)
  → Dense 5   → Softmax
```

He initialisation for ReLU layers (Xavier for sigmoid/tanh), 1,050,117 trainable parameters.

### 3. Backpropagation

For a dense layer `y = xW + b` with upstream gradient `G = ∂L/∂y`:

```
∂L/∂W = xᵀG        ∂L/∂b = Σ_batch G        ∂L/∂x = GWᵀ
```

ReLU passes gradients where its input was positive; sigmoid multiplies by `σ(x)(1−σ(x))`. Softmax and cross-entropy are fused, giving the stable output gradient `(softmax(z) − onehot(y)) / N`. `tests/test_nn.py` checks every weight and bias gradient against central finite differences (relative error < 1e-5) for ReLU, sigmoid and tanh networks.

### 4. Optimisation

* **Mini-batch SGD**, batch size 64, data reshuffled every epoch
* **Nesterov momentum** 0.9 and **L2 weight decay** 5e-4 on weights
* **Adaptive learning rate:** start at 0.01 and halve it when validation loss has not improved for 3 epochs (`ReduceOnPlateau`); step and exponential decay are also implemented
* **Regularisation:** dropout 0.3 and random horizontal flips (a flip never changes the count)
* **Early stopping** on validation accuracy; the best-validation weights are restored before testing

---

## Results

All numbers below come from the runs committed in [`results/`](results/) (seed 42, CPU only, about 30 s per training run on an Apple-silicon laptop).

### Final model (`python main.py train && python main.py evaluate`)

| Split | Accuracy |
|---|---|
| Train (10,000) | 99.23% |
| Validation (2,000) | 89.85% |
| **Test (2,000)** | **89.05%** |

All test errors are **off by exactly one** (within-±1 accuracy is 100%). Small counts are easy; 4 vs 5 is the hardest pair.

| Count | Precision | Recall | F1 |
|---|---|---|---|
| 1 | 0.976 | 1.000 | 0.988 |
| 2 | 0.928 | 0.960 | 0.943 |
| 3 | 0.880 | 0.877 | 0.879 |
| 4 | 0.803 | 0.752 | 0.777 |
| 5 | 0.858 | 0.863 | 0.860 |
| **macro avg** | **0.889** | **0.890** | **0.889** |

<p align="center">
  <img src="results/confusion_matrix.png" width="420" alt="Confusion matrix">
</p>

![Training curves](results/training_curves.png)

The learning rate stays at 0.01 while validation loss improves, then halves each time it plateaus. Early stopping restored the epoch-37 weights.

### Experiments: activations, depth and learning rates (`python main.py experiments --epochs 40`)

Each run: 40 epochs, batch size 64, best-validation checkpoint evaluated on the test set.

| Experiment | Best val acc | Test acc | Best epoch |
|---|---|---|---|
| ReLU, 3 hidden layers, plateau LR (baseline) | 89.85% | 89.05% | 37 |
| Sigmoid, 3 hidden layers, plateau LR | 88.90% | 87.20% | 37 |
| ReLU, 1 hidden layer [512] | 87.80% | 86.50% | 38 |
| ReLU, 2 hidden layers [512, 256] | 89.50% | 90.05% | 40 |
| ReLU, 4 hidden layers [512, 256, 128, 64] | 88.70% | 88.65% | 40 |
| ReLU, constant LR 0.01 | 87.30% | 87.05% | 37 |
| ReLU, step decay LR (x0.5 every 8 epochs) | 88.85% | 88.65% | 33 |
| ReLU, no momentum (plain mini-batch SGD, lr 0.05) | 87.75% | 87.00% | 40 |

What these show:
* **ReLU vs Sigmoid:** ReLU trains faster and generalises better (89.05% vs 87.20% test). Sigmoid saturates and passes smaller gradients back through deep stacks, even with Xavier initialisation and a 5× higher learning rate.
* **Depth:** one hidden layer is clearly weaker (86.5%); two or three layers do best; a fourth layer adds nothing. The 3-layer model is kept because it has the best *validation* accuracy, and the model is chosen on validation, not test.
* **Adaptive learning rate:** reduce-on-plateau beats a constant rate by about 2 points and step decay by about 0.4 points. Momentum is worth about 2 points over plain SGD.

### Preprocessing matters most (development runs)

The same 3-layer ReLU network with different inputs (validation accuracy):

| Input | Normalisation | Regularisation | Val acc |
|---|---|---|---|
| RGB pixels 48×36×3 | per-pixel | weight decay | 65.3% |
| Foreground map 48×36 | per-pixel | weight decay | 77.3% |
| Foreground map 48×36 | per-pixel | + flips + dropout 0.3 | 85.2% |
| **Foreground map 48×36** | **global** | **+ flips + dropout 0.3** | **89.9%** |

On raw RGB pixels the network memorised the training set (99.9% train accuracy) without learning to count. Background subtraction tells it where the objects are, and flips and dropout stop memorisation. Global instead of per-pixel scaling keeps rarely-active border pixels from being blown up into noise.

---

## Limitations and possible extensions

* The images are CLEVR-style renders, not real CLEVR photos. Real CLEVR has heavier occlusion and 3–10 objects; supporting it would need a loader for its `scenes.json` and different class bounds.
* A fully connected network has no built-in translation invariance, so it must learn "an object at the top-left" and "an object at the bottom-right" separately. A convolutional network would generalise better from the same data; this project deliberately sticks to an MLP written from scratch.
* Most remaining errors are between neighbouring counts (4 ↔ 5), usually when small, distant objects touch larger ones.

## License

MIT
