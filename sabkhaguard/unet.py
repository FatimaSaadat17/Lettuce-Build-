"""U-Net segmentation with sparse soil labels and geographically isolated context."""

from dataclasses import dataclass
from itertools import product

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


PATCH_SIZE = 128
HALO = 16
CORE_SIZE = PATCH_SIZE - 2 * HALO
BATCH_SIZE = 4
IGNORE_LABEL = -100


def convolution_block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel_size=3, padding=1),
        nn.GroupNorm(4, outputs), nn.ReLU(inplace=True),
        nn.Conv2d(outputs, outputs, kernel_size=3, padding=1),
        nn.GroupNorm(4, outputs), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, channels, classes):
        super().__init__()
        self.encoder1 = convolution_block(channels, 8)
        self.encoder2 = convolution_block(8, 16)
        self.bottleneck = convolution_block(16, 32)
        self.decoder2 = convolution_block(32 + 16, 16)
        self.decoder1 = convolution_block(16 + 8, 8)
        self.classifier = nn.Conv2d(8, classes, kernel_size=1)

    def forward(self, inputs):
        first = self.encoder1(inputs)
        second = self.encoder2(F.max_pool2d(first, 2))
        center = self.bottleneck(F.max_pool2d(second, 2))
        upper = self.decoder2(torch.cat((self.upsample(center), second), dim=1))
        return self.classifier(self.decoder1(torch.cat((self.upsample(upper), first), dim=1)))

    @staticmethod
    def upsample(tensor):
        return F.interpolate(tensor, scale_factor=2, mode="bilinear", align_corners=False)


@dataclass(frozen=True)
class Tile:
    rows: slice
    cols: slice
    block_rows: slice
    block_cols: slice

    @property
    def core_in_patch(self):
        height = self.rows.stop - self.rows.start
        width = self.cols.stop - self.cols.start
        return slice(HALO, HALO + height), slice(HALO, HALO + width)


def block_slices(length, origin, step, block_metres):
    centers = origin + (np.arange(length) + 0.5) * step
    blocks = np.floor(centers / block_metres)
    boundaries = [0, *(np.flatnonzero(np.diff(blocks)) + 1), length]
    return [slice(start, stop) for start, stop in zip(boundaries, boundaries[1:])]


def tiles(valid, transform, block_metres):
    if transform.b != 0 or transform.d != 0 or transform.a <= 0 or transform.e >= 0:
        raise ValueError("U-Net requires a north-up Liwa grid.")
    height, width = valid.shape
    row_blocks = block_slices(height, transform.f, transform.e, block_metres)
    col_blocks = block_slices(width, transform.c, transform.a, block_metres)
    for block_rows, block_cols in product(row_blocks, col_blocks):
        if not valid[block_rows, block_cols].any():
            continue
        for row, col in product(range(block_rows.start, block_rows.stop, CORE_SIZE),
                                range(block_cols.start, block_cols.stop, CORE_SIZE)):
            rows = slice(row, min(row + CORE_SIZE, block_rows.stop))
            cols = slice(col, min(col + CORE_SIZE, block_cols.stop))
            if valid[rows, cols].any():
                yield Tile(rows, cols, block_rows, block_cols)


def patch_axis(core, block):
    patch_start = core.start - HALO
    start = max(patch_start, block.start)
    stop = min(patch_start + PATCH_SIZE, block.stop)
    return slice(start, stop), slice(start - patch_start, stop - patch_start)


def image_patch(cube, tile, mean, std):
    # A patch reads context only inside its own geographic block, including at inference.
    rows, patch_rows = patch_axis(tile.rows, tile.block_rows)
    cols, patch_cols = patch_axis(tile.cols, tile.block_cols)
    data = cube[:, rows, cols]
    observed = np.isfinite(data).all(axis=0)
    normalized = (data - mean[:, None, None]) / std[:, None, None]
    patch = np.zeros((len(cube) + 1, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    patch[:-1, patch_rows, patch_cols] = np.where(observed, normalized, 0)
    patch[-1, patch_rows, patch_cols] = observed
    return torch.from_numpy(patch)


def target_patch(labels, tile):
    patch = np.full((PATCH_SIZE, PATCH_SIZE), IGNORE_LABEL, dtype=np.int64)
    patch[tile.core_in_patch] = labels[tile.rows, tile.cols]
    return torch.from_numpy(patch)


@torch.inference_mode()
def predict(model, cube, valid, image_tiles, codes, mean, std):
    model.eval()
    risk = np.zeros(valid.shape, dtype=np.uint8)
    for start in range(0, len(image_tiles), BATCH_SIZE):
        batch = image_tiles[start:start + BATCH_SIZE]
        patches = torch.stack([image_patch(cube, tile, mean, std) for tile in batch])
        predictions = model(patches).argmax(dim=1).numpy()
        for tile, patch in zip(batch, predictions):
            classified = codes[patch[tile.core_in_patch]]
            risk[tile.rows, tile.cols] = np.where(valid[tile.rows, tile.cols], classified, 0)
    return risk


def train_unet(cube, valid, transform, rows, cols, labels, classes, block_metres, seed, epochs,
               training_cubes=None):
    torch.manual_seed(seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    rng = np.random.default_rng(seed)
    image_tiles = list(tiles(valid, transform, block_metres))

    # Both class weights and feature normalization use the training labels exclusively.
    codes = np.asarray(classes, dtype=np.uint8)
    encoded = np.searchsorted(codes, labels)
    training_labels = np.full(valid.shape, IGNORE_LABEL, dtype=np.int8)
    training_labels[rows, cols] = encoded
    labeled_tiles = [tile for tile in image_tiles
                     if (training_labels[tile.rows, tile.cols] != IGNORE_LABEL).any()]
    training_cubes = (cube,) if training_cubes is None else training_cubes
    patches = list(product(range(len(training_cubes)), labeled_tiles))
    samples = np.concatenate([image[:, rows, cols] for image in training_cubes], axis=1)
    mean = samples.mean(axis=1)
    std = np.maximum(samples.std(axis=1), 1e-6)
    weights = torch.tensor(len(labels) / (len(classes) * np.bincount(encoded)), dtype=torch.float32)
    model = UNet(len(cube) + 1, len(classes))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(weight=weights, ignore_index=IGNORE_LABEL)

    loss_history = []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(patches))
        model.train()
        total_loss = 0.0
        for start in range(0, len(order), BATCH_SIZE):
            inputs, targets = [], []
            for index in order[start:start + BATCH_SIZE]:
                season_index, tile = patches[index]
                image = image_patch(training_cubes[season_index], tile, mean, std)
                target = target_patch(training_labels, tile)
                axes = tuple(axis for axis in (-2, -1) if rng.integers(2))
                inputs.append(torch.flip(image, axes))
                targets.append(torch.flip(target, axes))
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(torch.stack(inputs)), torch.stack(targets))
            if not torch.isfinite(loss):
                raise ValueError("U-Net training loss became non-finite.")
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        loss_history.append(total_loss / ((len(patches) + BATCH_SIZE - 1) // BATCH_SIZE))
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"U-Net epoch {epoch}/{epochs}", flush=True)

    risk = predict(model, cube, valid, image_tiles, codes, mean, std)
    checkpoint = {"state_dict": model.state_dict(), "channel_mean": mean.tolist(),
                  "channel_std": std.tolist()}
    settings = {"patch_pixels": PATCH_SIZE, "halo_pixels": HALO, "epochs": epochs,
                "training_patches": len(patches), "observation_mask_channel": True,
                "mean_batch_loss_by_epoch": loss_history}
    return risk, checkpoint, settings
