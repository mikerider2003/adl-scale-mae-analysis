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
