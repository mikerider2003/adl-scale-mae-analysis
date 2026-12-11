"""Frozen intermediate CLS feature extraction."""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


# Reduce image detail while keeping the encoder input size fixed.
def resize_for_probe(images, scale):
    """Simulate lower detail while preserving the 64 × 64 encoder input."""
    if scale == 64:
        return images
    reduced = F.interpolate(images, (scale, scale), mode="area")
    return F.interpolate(reduced, (64, 64), mode="bilinear", align_corners=False)


# Collect normalized CLS representations from the selected encoder blocks.
def extract(model, dataset, scale, layers, device, batch_size, workers):
    chunks = {layer: [] for layer in layers}
    handles = []

    # Capture each requested layer during the same encoder pass.
    for layer in layers:

        # Bind the current layer so each hook stores features in the correct list.
        def capture(module, inputs, output, layer=layer):
            chunks[layer].append(model.norm(output[:, 0]).cpu())

        handles.append(model.blocks[layer - 1].register_forward_hook(capture))

    labels = []

    # Run inference with fixed resolution metadata and retain labels in sample order.
    try:
        with torch.inference_mode():
            for batch in tqdm(
                DataLoader(dataset, batch_size=batch_size, num_workers=workers),
                desc=f"Extracting {scale}px features",
                position=1,
                leave=False,
            ):
                images = batch["image"].to(device)
                images = resize_for_probe(images, scale)
                model(
                    images,
                    input_res=torch.ones(len(images), device=device),
                    knn_feats=True,
                )
                labels.append(batch["label"].cpu())

    # Remove hooks even if feature extraction fails.
    finally:
        for handle in handles:
            handle.remove()

    # Combine batch outputs into one feature array per layer.
    return {
        layer: torch.cat(values).numpy() for layer, values in chunks.items()
    }, torch.cat(labels).numpy()
