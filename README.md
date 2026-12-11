# Scale-MAE 🛰️

This project contains code for exploring and reproducing results from *Scale-MAE: A Scale-Aware Masked Autoencoder for Multiscale Geospatial Representation Learning*.

## Loading EuroSAT data

Run the loader to download EuroSAT into `data/eurosat` (or provide another data directory):

```bash
python main.py
```

The loader uses TorchGeo's EuroSAT training split, selects bands B04, B03, and B02 as RGB, and applies the authors' RGB conversion and normalization. Use `python main.py --data /path/to/data` to choose another location.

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
