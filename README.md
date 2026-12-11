# Scale-MAE 🛰️

This project contains code for exploring and reproducing results from *Scale-MAE: A Scale-Aware Masked Autoencoder for Multiscale Geospatial Representation Learning*.

## Loading EuroSAT data

The data and output paths are configured in `src/config.py`. Run the loader to download EuroSAT into the configured data directory:

```bash
python main.py load
```

The loader uses TorchGeo's EuroSAT training split, selects bands B04, B03, and B02 as RGB, and applies the authors' RGB conversion and normalization. Edit `DATA_PATH` in `src/config.py` to use another location.

Create a labeled sample grid with:

```bash
python main.py visualize
```

Figures are saved under `output/figures/`; run logs are saved under `output/logs/`.

---

Parts of the code used to reproduce the original paper are based on the [Scale-MAE repository](https://github.com/bair-climate-initiative/scale-mae). Please cite the paper:

```bibtex
@article{reed2022scale,
  title={Scale-MAE: A Scale-Aware Masked Autoencoder for Multiscale Geospatial Representation Learning},
  author={Reed, Colorado J and Gupta, Ritwik and Li, Shufan and Brockman, Sarah and Funk, Christopher and Clipp, Brian and Candido, Salvatore and Uyttendaele, Matt and Darrell, Trevor},
  journal={arXiv preprint arXiv:2212.14532},
  year={2022}
}
```
