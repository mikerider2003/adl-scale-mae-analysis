"""Frozen intermediate CLS feature extraction."""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


def extract(model, dataset, scale, layers, device, batch_size, workers):
    chunks = {layer: [] for layer in layers}
    handles = []

    for layer in layers:
        def capture(module, inputs, output, layer=layer):
            chunks[layer].append(model.norm(output[:, 0]).cpu())

        handles.append(model.blocks[layer - 1].register_forward_hook(capture))

    labels = []

    try:
        with torch.inference_mode():
            for batch in tqdm(DataLoader(dataset, batch_size=batch_size, num_workers=workers), desc=f"Extracting {scale}px features", position=1, leave=False):
                images = batch["image"].to(device)
                if scale != 64:
                    images = F.interpolate(images, (scale, scale), mode="area")
                    images = F.interpolate(images, (64, 64), mode="bilinear", align_corners=False)
                model(images, input_res=torch.ones(len(images), device=device), knn_feats=True)
                labels.append(batch["label"].cpu())

    finally:
        for handle in handles:
            handle.remove()

    return {layer: torch.cat(values).numpy() for layer, values in chunks.items()}, torch.cat(labels).numpy()
