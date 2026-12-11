# Scale-MAE Representation Analysis

Code for the paper _Scale-MAE Representation Analysis_ This project examines how reduced spatial detail affects frozen Scale-MAE representations on EuroSAT, using linear probing and representational similarity analysis (RSA).

The experiments analyze an existing pretrained model; they do not train Scale-MAE from scratch.

## Research questions

- **RQ1:** How does decreasing spatial resolution affect the linear separability of EuroSAT land cover classes across Scale-MAE encoder layers?
- **H1:** Decreasing spatial resolution disproportionately reduces the linear separability of classes that depend on fine details.
- **RQ2:** To what extent are changes in inter-class representational dissimilarity associated with increased classification confusion under decreasing spatial resolution?
- **H2:** Class pairs whose representations become more similar at lower spatial resolutions exhibit greater increases in classification confusion.

## Experimental setup

| Component             | Configuration                                                                  |
| --------------------- | ------------------------------------------------------------------------------ |
| Dataset               | EuroSAT RGB bands from Sentinel-2 imagery; 27,000 images, 10 classes           |
| Split                 | Scale-MAE authors' split: 21,600 training and 5,400 held-out validation images |
| Original images       | 64 × 64 pixels; native ground sample distance of 10 m/pixel                    |
| Model                 | Frozen pretrained Scale-MAE ViT-Large                                          |
| Architecture          | 24 transformer blocks, 1,024 dimensions, 16 attention heads, 16 × 16 patches   |
| Evaluated layers      | 6, 12, 18, 24                                                                  |
| Effective resolutions | 64 × 64, 32 × 32, 16 × 16 pixels                                               |
| Probe/RSA input size  | Always 64 × 64 pixels                                                          |
| Representation        | CLS token at each selected layer, processed by the encoder's final LayerNorm   |

### Data and spatial degradation

The loader uses TorchGeo to download and decode EuroSAT, selects RGB bands B04, B03, and B02, and applies the Scale-MAE authors' RGB conversion and normalization. Sample membership and ordering follow `train-eurosat.txt` and `val-eurosat.txt` in `src/mae/splits/`.

For linear probing and RSA, images are downsampled using area interpolation to 32 × 32 or 16 × 16 pixels, then resized back to 64 × 64 using bilinear interpolation. This preserves geographical extent, encoder input size, and patch count while reducing spatial detail. Encoder resolution metadata remains fixed at 1.0; these conditions represent synthetic detail loss rather than a simulation of changing physical GSD.

### Linear probing

A separate StandardScaler and regularized multinomial logistic regression pipeline is fitted for each layer and resolution, giving 12 classifiers. The inverse regularization strength is selected from `C = {0.001, 0.01, 0.1, 1, 10, 100}` using macro-F1 on a stratified 80/20 split of the training set with seed 42. Each selected pipeline is then refitted on all training images and evaluated on the held-out validation set.

Evaluation includes accuracy, macro-F1, per-class precision/recall/F1, and confusion matrices. For H1, the exploratory higher-detail group contains Residential, PermanentCrop, and Highway; the remaining seven classes form the lower-detail group. Group results average class recall losses from 64 to 16 pixels across the four evaluated layers.

### Representational similarity analysis

RSA uses the cached held-out CLS features and probe predictions. For each layer and resolution, features are averaged within each class to obtain 10 centroids. Pairwise cosine dissimilarities form a 10 × 10 representational dissimilarity matrix (RDM), containing 45 unique class pairs.

For each reduced resolution, the analysis compares it with the 64-pixel baseline:

- **Representational convergence:** baseline cosine dissimilarity minus reduced-resolution dissimilarity. Positive values mean closer centroids.
- **Symmetric confusion:** the average of the two directional, row-normalized misclassification rates for a class pair.
- **Confusion increase:** reduced-resolution symmetric confusion minus baseline confusion.
- **`rho`:** Spearman correlation between convergence and confusion increase across the 45 pairs.
- **`stability_rho`:** Spearman correlation between baseline and reduced-resolution RDM distances across the same pairs.

The four layers and two reduced resolutions give eight comparisons. Results are descriptive point estimates. Confusion differences in saved files are proportions: multiply by 100 for percentage points.

### Checkpoint reproduction

The reproduction experiment uses temperature-weighted 20-nearest-neighbour classification on normalized final-layer CLS features, with temperature 0.07. Images are supplied directly at 64, 32, or 16 pixels. This protocol differs from probing and RSA, which resize degraded images back to 64 pixels. The reported reproduction uses base resolution 1.0 with GSD adjustment disabled.

## How to run

Run commands from the repository root. Use Python 3.11 or newer; feature-cache hashing uses `hashlib.file_digest`.

### 1. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Dependencies are declared in `pyproject.toml` and also listed in `requirements.txt`. The code selects CUDA when available, then Apple MPS, then CPU. The repository does not pin dependency versions; the probe implementation uses the scikit-learn `LogisticRegression(alpha=...)` API.

### 2. Configure data and checkpoint paths

Edit `src/config.py` if needed:

| Setting           | Default                                 | Purpose                               |
| ----------------- | --------------------------------------- | ------------------------------------- |
| `data_path`       | `data/`                                 | EuroSAT download and images           |
| `splits_path`     | `src/mae/splits/`                       | Authors' train and validation lists   |
| `checkpoint_path` | `checkpoints/scalemae-vitlarge-800.pth` | Released pretrained ViT-Large weights |
| `output_path`     | `output/`                               | Results, caches, figures, and logs    |

Obtain the released checkpoint from the authors' [Scale-MAE repository](https://github.com/bair-climate-initiative/scale-mae) and place it at the configured path. The checkpoint is required for reproduction and probe feature extraction. Keep the model helper files under `src/mae/lib/` and `src/mae/utils/` available as well.

### 3. Run the experiments in order

```bash
# Download EuroSAT and save/display a sample image.
python main.py load

# Reproduce the direct-input kNN accuracies in Table 1.
python main.py reproduce --scales 64 32 16

# Extract frozen features and train the 12 linear probes.
python main.py probe --scales 64 32 16 --layers 6 12 18 24

# Calculate RSA from the saved features and predictions.
python main.py rsa --scales 64 32 16 --layers 6 12 18 24

# Save sample, preprocessing, probing, and RSA figures.
python main.py visualize

# Log exact saved values and class-pair rankings for tables.
python main.py tables
```

`load` opens a sample plot; close it to continue when running interactively. For figures in a headless environment, prefix a plotting command with `MPLBACKEND=Agg`.

Feature extraction and probe fitting are the main computational steps. `probe` reuses compatible feature caches on subsequent runs but refits the classifiers. After changing preprocessing or feature inputs, rebuild the caches:

```bash
python main.py probe --rebuild-cache
```

Both `probe` and `reproduce` accept `--batch-size` and `--workers`. For example, use `--batch-size 16 --workers 0` to reduce batch memory and disable data-loading subprocesses. `reproduce` also exposes `--base-resolution` and `--gsd`; keep their defaults to match the reported results.

RSA can analyze a subset, provided 64 pixels and at least one reduced resolution are included. Corresponding probe caches and predictions must already exist:

```bash
python main.py rsa --scales 64 16 --layers 18
```

Subset RSA results and figures use matching subdirectories such as `layers_18_px_64-16/`. The `tables` command reads the default full-run results. It automatically computes missing kNN resolutions, so it may require the checkpoint and encoder inference. It logs JSON records rather than rendering LaTeX tables.

Use `python main.py --help` or `python main.py <command> --help` to inspect available options. Each command overwrites `output/logs/main.log`; results and figures are saved separately.

## Results reported in the paper

### Checkpoint reproduction: Table 1

The reference column below is transcribed from the paper's comparison with Reed et al. (2023). Reproduced values come from `output/reproduction/results.csv`.

| Input resolution | Reed et al. | Reproduced | Difference |
| ---------------- | ----------: | ---------: | ---------: |
| 64 × 64          |      95.60% |     95.28% |   −0.32 pp |
| 32 × 32          |      90.10% |     90.11% |   +0.01 pp |
| 16 × 16          |      74.40% |     74.94% |   +0.54 pp |

### Linear probing

Layer 18 achieves the highest accuracy at every evaluated resolution:

| Effective resolution | Layer 6 | Layer 12 | Layer 18 | Layer 24 |
| -------------------- | ------: | -------: | -------: | -------: |
| 64 × 64              |  96.28% |   97.50% |   98.00% |   97.85% |
| 32 × 32              |  95.56% |   96.57% |   96.85% |   96.65% |
| 16 × 16              |  93.69% |   94.61% |   95.06% |   94.70% |

From 64 to 16 pixels, mean recall loss is approximately **4.0 percentage points** for the higher-detail group and **2.5 percentage points** for the lower-detail group. PermanentCrop, AnnualCrop, and Highway have the largest mean losses across layers. Highway loses **6.6 percentage points** at layer 24. These findings provide preliminary support for H1, subject to the exploratory class grouping.

### RSA: Table 2

Each row compares a reduced resolution with 64 × 64 pixels.

| Layer | Effective resolution | Convergence–confusion ρ | RDM stability ρ |
| ----- | -------------------- | ----------------------: | --------------: |
| 6     | 32 × 32              |                   0.261 |           0.977 |
| 6     | 16 × 16              |                   0.488 |           0.928 |
| 12    | 32 × 32              |                   0.240 |           0.978 |
| 12    | 16 × 16              |                   0.327 |           0.911 |
| 18    | 32 × 32              |                  −0.051 |           0.971 |
| 18    | 16 × 16              |                   0.221 |           0.926 |
| 24    | 32 × 32              |                   0.068 |           0.929 |
| 24    | 16 × 16              |                   0.253 |           0.839 |

The strongest convergence–confusion association occurs at layer 6 under 16 × 16 detail (ρ = 0.488). Associations vary across conditions, providing limited support for H2. RDM stability remains relatively high (0.839–0.978), despite declining classification performance.

## Saved outputs and paper figures

| Location                                   | Contents                                                                 |
| ------------------------------------------ | ------------------------------------------------------------------------ |
| `output/reproduction/results.csv`          | Exact kNN counts, accuracies, and evaluation settings                    |
| `output/linear_probing/metadata.json`      | Checkpoint hash, preprocessing, layers, classes, and sample identities   |
| `output/linear_probing/features_*.pkl`     | Cached training and held-out features                                    |
| `output/linear_probing/metrics.csv`        | Accuracy, macro-F1, and selected C for each condition                    |
| `output/linear_probing/scale*_layer*.json` | Per-class reports and tuning scores                                      |
| `output/linear_probing/scale*_layer*.pkl`  | Fitted scaler/classifier pipelines                                       |
| `output/linear_probing/scale*_layer*.npz`  | Labels, predictions, probabilities, and confusion matrices               |
| `output/rsa/summary.csv`                   | Eight convergence–confusion and stability correlations                   |
| `output/rsa/pairs.csv`                     | Distances, confusion rates, and changes for 360 matched pair comparisons |
| `output/rsa/scale*_layer*.npz`             | Centroids, RDMs, confusion, class order, and change matrices             |
| `output/rsa/metadata.json`                 | Cache identity, analysis definitions, and library versions               |
| `output/figures/`                          | Generated PNG figures                                                    |
| `output/logs/main.log`                     | Log from the latest command                                              |

The visualization command creates the paper figures from available results:

| Paper figure                                        | File under `output/figures/`                                                                                                                  |
| --------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| Figure 1: preprocessing                             | `eurosat_preprocessing.png`                                                                                                                   |
| Figure 2: probe accuracy and macro-F1               | `linear_probing.png`                                                                                                                          |
| Figure 3: exploratory detail groups                 | `linear_probing_detail_groups.png`                                                                                                            |
| Figure 4: class recall loss                         | `linear_probing_class_recall_drop.png`                                                                                                        |
| Figure 5: convergence–confusion correlations        | `rsa_rho_by_layer.png`                                                                                                                        |
| Figure 6: class samples                             | `eurosat_class_samples.png`                                                                                                                   |
| Figure 7: per-class recall                          | `linear_probing_class_recall.png`                                                                                                             |
| Figures 8–11: pairwise changes at layers 6/12/18/24 | `rsa_pairwise_changes_layer6.png`, `rsa_pairwise_changes_layer12.png`, `rsa_pairwise_changes_layer18.png`, `rsa_pairwise_changes_layer24.png` |

## Repository structure

The tree lists source files and the main data/output directories. Each `__init__.py` marks a package; the loader initializer also exports the dataset loader and preprocessing function.

```text
.
├── README.md                         Project methods, results, and run instructions
├── main.py                           Command-line entry point
├── pyproject.toml                    Package metadata and dependencies
├── requirements.txt                  Dependency list
├── checkpoints/                      Pretrained model weights
├── data/                             Downloaded EuroSAT images
├── output/                           Generated results, caches, figures, and logs
├── temp/                             Local paper, proposal, and presentation PDFs
├── src/
│   ├── config.py                     Shared data, checkpoint, and output paths
│   ├── loaders/
│   │   ├── __init__.py                Public loader exports
│   │   └── eurosat.py                 EuroSAT splits, RGB conversion, normalization
│   ├── linear_probing/
│   │   ├── __init__.py                Probing package
│   │   ├── features.py                Image degradation and intermediate CLS extraction
│   │   ├── probe.py                   Regularization selection and classifier fitting
│   │   └── run.py                     Feature caching, probe evaluation, result saving
│   ├── reproduction/
│   │   ├── __init__.py                Reproduction package
│   │   └── eval_eurosat_mps.py        Direct-input weighted kNN evaluation
│   ├── rsa/
│   │   ├── __init__.py                RSA package
│   │   ├── analysis.py                Spearman correlations and condition comparisons
│   │   ├── confusion.py               Prediction checks and symmetric confusion
│   │   ├── rdm.py                     Cosine dissimilarity matrices
│   │   ├── representations.py         Cache validation and class centroids
│   │   └── run.py                     RSA workflow and saved comparisons
│   └── mae/
│       ├── models_mae.py              Scale-MAE encoder and reconstruction model
│       ├── lib/
│       │   ├── fpn.py                 Feature pyramid and reconstruction heads
│       │   ├── gpt.py                 Attention blocks with optional masks
│       │   └── transformer.py         Transformer encoder and decoder helpers
│       ├── utils/
│       │   └── pos_embed.py           Scale-aware positional embeddings
│       └── splits/
│           ├── train-eurosat.txt      Authors' training sample list
│           └── val-eurosat.txt        Authors' validation sample list
├── tables/
│   ├── __init__.py                    Table-reporting package
│   └── run.py                         Exact result records and class-pair rankings
└── vis/
    ├── __init__.py                    Visualization package
    ├── run.py                         Generate available project figures
    ├── probing_results.py             Log saved probe scores
    ├── plot_class_samples.py          One labeled sample per class
    ├── plot_preprocessing.py          Detail loss on example tiles
    ├── plot_probing_results.py        Accuracy and macro-F1 across layers
    ├── plot_class_metrics.py          Per-class recall and recall loss
    ├── plot_detail_groups.py          Recall losses for exploratory class groups
    └── plot_rsa_results.py            RSA correlations, geometry, and pairwise changes
```

## Limitations

The study covers one dataset, pretrained checkpoint, dataset split, and four encoder layers. The higher/lower-detail grouping is exploratory and based on qualitative assumptions. Linear probes measure information accessible to a linear classifier, while centroid-based RSA omits within-class variability and distributional overlap. The observed associations are descriptive and do not establish causal relationships.

## Attribution

The code under `src/mae/` is adapted from the authors' [Scale-MAE repository](https://github.com/bair-climate-initiative/scale-mae). Preserve its original copyright and license notices and cite the original work:

```bibtex
@inproceedings{reed2023scale,
  title={Scale-MAE: A Scale-Aware Masked Autoencoder for Multiscale Geospatial Representation Learning},
  author={Reed, Colorado J and Gupta, Ritwik and Li, Shufan and Brockman, Sarah and Funk, Christopher and Clipp, Brian and Keutzer, Kurt and Candido, Salvatore and Uyttendaele, Matt and Darrell, Trevor},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages={4088--4099},
  year={2023}
}
```

The analysis follows the paper's use of EuroSAT (Helber et al., 2019), linear probing (Alain and Bengio, 2017), and RSA (Kriegeskorte et al., 2008).
