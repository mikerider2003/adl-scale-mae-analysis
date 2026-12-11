# Scale-MAE 🛰️

This project contains code for exploring and reproducing results from _Scale-MAE: A Scale-Aware Masked Autoencoder for Multiscale Geospatial Representation Learning_.

## Loading EuroSAT data

The data and output paths are configured in `src/config.py`. Run the loader to download EuroSAT into the configured data directory:

```bash
python main.py load
```

The loader uses the Scale-MAE split files in `src/mae/splits/train-eurosat.txt` and `val-eurosat.txt`, selects bands B04, B03, and B02 as RGB, and applies the authors' RGB conversion and normalization. TorchGeo handles downloading and decoding the images. Edit `data_path` in `src/config.py` to use another location.

Set `checkpoint_path` in `src/config.py`, then evaluate the released checkpoint on EuroSAT with:

```bash
python main.py reproduce
```

Create a labeled sample grid with:

```bash
python main.py visualize
```

Figures are saved under `output/figures/`; run logs are saved under `output/logs/`.

---

The `src/mae/` folder contains code from the authors’ [Scale-MAE repository](https://github.com/bair-climate-initiative/scale-mae). Cite their paper.

```bibtex
@article{reed2022scale,
  title={Scale-MAE: A Scale-Aware Masked Autoencoder for Multiscale Geospatial Representation Learning},
  author={Reed, Colorado J and Gupta, Ritwik and Li, Shufan and Brockman, Sarah and Funk, Christopher and Clipp, Brian and Candido, Salvatore and Uyttendaele, Matt and Darrell, Trevor},
  journal={arXiv preprint arXiv:2212.14532},
  year={2022}
}
```

## Linear probes
Run `python main.py probe` to fit separate probes at layers 6/12/18/24 for 64/32/16px detail levels, resized back to 64px. Encoder resolution metadata stays fixed at 1.0; this is synthetic degradation, not physical GSD simulation. Features and predictions, confusion matrices, fitted pipelines, and metrics are saved in `output/linear_probing/`. Training uses a seed-42 stratified tuning subset; the existing validation split is held out for final evaluation. Use `--rebuild-cache` after changing inputs. Only load locally trusted pickle caches.

Log saved probe scores with `python main.py visualize`. Create a Seaborn figure comparing accuracy and macro-F1 by layer and effective resolution with `python main.py visualize`; it saves `output/figures/linear_probing.png`.

## Representational similarity analysis

After linear probing, run the held-out EuroSAT analysis with the existing feature and prediction caches.

```bash
python main.py rsa --scales 64 32 16 --layers 6 12 18 24
```

Open `output/rsa/summary.csv` for the eight comparisons. The primary column, `rho`, measures the rank association across 45 class pairs between centroid convergence and increased mutual confusion. A positive value supports the direction of H2. The supporting column, `stability_rho`, measures how well the ranking of inter-class distances persists across resolutions. Each row of `pairs.csv` records a matched pair. Confusion differences are proportions, so 0.01 means one percentage point.

RSA reports descriptive Spearman correlations. Centroids omit within-class variability, and correlations cannot establish causation.

The condition archives contain the matrices and their class order. Run `python main.py visualize` to plot the saved results. It writes RSA PNGs into `output/figures/`, covering representation geometry, convergence versus confusion, stability, and individual class pairs. RSA uses the cached CLS features directly. Subset runs use matching subdirectories for results and figures.

The visualization command also saves `eurosat_preprocessing.png`, showing the first training tile for each of Highway, PermanentCrop, and Residential at 64, 32, and 16 px effective resolution. Each `rsa_pairwise_changes_layer*.png` shows centroid convergence beside the change in symmetric, row-normalized confusion for the same pairs. Positive values mean closer centroids or greater confusion. Diagonals are masked, and each metric uses a shared color scale across layers and resolutions.

## Values for LaTeX tables

Run `python main.py tables` to log JSON records containing experimental configuration, saved kNN results, exact probe metrics, RDM stability and convergence–confusion correlations, and both class-pair rankings. CSV numeric strings retain their saved precision. Rankings are descending within each layer and reduced resolution, by confusion increase and by representational convergence. Confusion values use proportions, so multiply by 100 for percentage points.

The command writes to the terminal and `output/logs/main.log`. It logs values without rendering tables. It reuses saved kNN results and automatically evaluates any missing resolutions using the direct-input reproduction protocol with base resolution 1.0 and GSD adjustment disabled. The first run can take time for encoder inference. Reproduction runs now save exact kNN counts and accuracy in `output/reproduction/results.csv`. The tables command populates missing kNN results automatically.
