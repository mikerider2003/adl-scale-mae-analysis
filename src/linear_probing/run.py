"""EuroSAT layer and resolution probe experiment."""
import hashlib
import json
import pickle
import warnings

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

from src.loaders import EuroSATLoader
from src.mae import models_mae

from .features import extract
from .probe import fit_probe


def run(config, args):
    if any(s < 16 or s > 64 or s % 16 for s in args.scales):
        raise ValueError("Scales must be multiples of 16 between 16 and 64")
    if any(l < 1 or l > 24 for l in args.layers):
        raise ValueError("Layers must be between 1 and 24")

    warnings.simplefilter("error", ConvergenceWarning)
    torch.manual_seed(42)

    train, test = [EuroSATLoader(config.data_path, split=s, splits_path=config.splits_path) for s in ("train", "val")]
    classes = train.dataset.classes
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    model = models_mae.mae_vit_large_patch16(fixed_output_size=224, target_size=[224], decoder_depth=3, independent_fcn_head=True, fcn_layers=2, fcn_dim=512)

    checkpoint = torch.load(config.checkpoint_path, map_location="cpu", weights_only=False)
    result = model.load_state_dict(checkpoint.get("model", checkpoint), strict=False)
    if set(result.missing_keys) != {"mask_token_decoder"} or result.unexpected_keys:
        raise RuntimeError(f"Checkpoint mismatch: {result}")
    model.requires_grad_(False).to(device).eval()

    root = config.output_path / "linear_probing"
    root.mkdir(parents=True, exist_ok=True)

    with config.checkpoint_path.open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()

    metadata = dict(checkpoint=checkpoint_hash, layers=args.layers, classes=classes, preprocessing="area-bilinear64-normalized-cls-finalnorm-inputres1-v1", samples={s: d.dataset.samples for s, d in (("train", train), ("test", test))})
    identity = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    (root / "metadata.json").write_text(json.dumps(metadata, indent=2))

    fitting, tuning = train_test_split(np.arange(len(train)), test_size=0.2, random_state=42, stratify=train.dataset.targets)

    rows = []
    for scale in tqdm(args.scales, desc="Resolutions", position=0):
        cache = root / f"features_{scale}.pkl"
        if cache.exists() and not args.rebuild_cache:
            with cache.open("rb") as stream:
                stored = pickle.load(stream)
            if stored[0] != identity:
                raise ValueError("Incompatible feature cache; use --rebuild-cache")
            _, x, y, xt, yt = stored
        else:
            x, y = extract(model, train, scale, args.layers, device, args.batch_size, args.workers)
            xt, yt = extract(model, test, scale, args.layers, device, args.batch_size, args.workers)
            with cache.open("wb") as stream:
                pickle.dump((identity, x, y, xt, yt), stream)

        for layer in tqdm(
            args.layers, desc=f"Probes at {scale}px", position=1, leave=False
        ):
            probe, c, score = fit_probe(x[layer], y, fitting, tuning)

            pred = probe.predict(xt[layer])
            prefix = root / f"scale{scale}_layer{layer}"
            with prefix.with_suffix(".pkl").open("wb") as stream:
                pickle.dump(probe, stream)

            report = classification_report(yt, pred, labels=list(range(len(classes))), target_names=classes, output_dict=True, zero_division=0)
            prefix.with_suffix(".json").write_text(json.dumps(dict(C=c, tuning_macro_f1=score, report=report), indent=2))

            np.savez(prefix.with_suffix(".npz"), labels=yt, predictions=pred, probabilities=probe.predict_proba(xt[layer]), sample_ids=[p for p, _ in test.dataset.samples], confusion=confusion_matrix(yt, pred), normalized_confusion=confusion_matrix(yt, pred, normalize="true"))
            rows.append([scale, layer, accuracy_score(yt, pred), f1_score(yt, pred, average="macro"), c])

    np.savetxt(root / "metrics.csv", rows, delimiter=",", header="scale,layer,accuracy,macro_f1,C", comments="")
