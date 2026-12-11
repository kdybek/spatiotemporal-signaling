import argparse
import pickle
import os
import logging
import zarr
import tifffile as tiff
import numpy as np
import math
from tqdm import tqdm
import itertools


def load_tiff(path):
    arr = tiff.imread(path)

    # Normalize to (T, C, H, W)
    if arr.ndim == 3:
        arr = arr[:, None, ...]
    elif arr.ndim == 4:
        # detect channel position
        if arr.shape[-1] <= 10:
            arr = np.moveaxis(arr, -1, 1)
    else:
        raise ValueError(f"Unsupported TIFF shape {arr.shape} in file {path}")

    return arr


def load_pkl(pkl_path):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    if not isinstance(data, list):
        raise ValueError("PKL must contain a list of dicts")

    for i, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Item {i} in PKL is not a dict")

        if "Metadata" not in item:
            raise ValueError(f"Item {i} missing 'Metadata' key")

        if "Path" not in item and "Paths" not in item:
            raise ValueError(f"Item {i} must contain either 'Path' or 'Paths' key")

        if "Split_channels" not in item:
            raise ValueError(f"Item {i} missing 'Split_channels' key")

    return data


def extract_video(channel_mapping):
    if not channel_mapping["Split_channels"]:
        path = channel_mapping["Path"]

        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing file: {path}")

        video = load_tiff(path)

    else:
        paths = channel_mapping["Paths"]

        channels = []
        for path in paths:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing file: {path}")

            channel = load_tiff(path)

            if channel.shape[1] != 1:
                raise ValueError(f"Expected single channel in {
                                 path}, but got shape {channel.shape}")

            channels.append(channel)

        video = np.concatenate(channels, axis=1)

    return video


def throw_out_frames(video, metadata, acq_freq):
    T, C, H, W = video.shape
    original_acq_freq = metadata["Acq_freq_min"]
    step = acq_freq / original_acq_freq

    if not math.isclose(step, round(step), abs_tol=1e-5):
        raise ValueError(f"Acq_freq {acq_freq} is not an integer multiple of video Acq_freq_min {
                         original_acq_freq}")

    step = int(round(step))

    video = video[::step]
    metadata["Acq_freq_min"] = acq_freq
    metadata.pop("Acquisition_frequency_min", None)  # Remove redundancy

    return video, metadata


def stratified_split(items, train_fraction, seed):
    metas = [item["Metadata"] for item in items]
    layer_keys = ["Path", "Cell_type", "Inhibitor"]

    assert all(all(key in meta for key in layer_keys) for meta in metas), "All items must have 'Path', 'Cell_type', and 'Inhibitor' keys in Metadata"

    layers_inds = {}
    for i, meta in enumerate(metas):
        layer_key = tuple(meta[key] for key in layer_keys)
        if layer_key not in layers_inds:
            layers_inds[layer_key] = []
        layers_inds[layer_key].append(i)

    train_items = []
    val_items = []
    rng = np.random.default_rng(seed)
    for layer_inds in layers_inds.values():
        layer = [items[i] for i in layer_inds]
        rng.shuffle(layer)
        n_val = max(round(len(layer) * (1 - train_fraction)), 1)  # Take at least one item for the validation split

        logging.info(f"Layer {layer[0]['Metadata']['Path']}, {layer[0]['Metadata']['Cell_type']}, {layer[0]['Metadata']['Inhibitor']}: {len(layer)} items, {n_val} for validation, {len(layer) - n_val} for training")

        val_items.extend(layer[:n_val])
        train_items.extend(layer[n_val:])

    return train_items, val_items


def random_split(items, train_fraction, seed):
    """Shuffles all items together and puts a (1 - train_fraction) share in the validation split."""
    items = list(items)
    rng = np.random.default_rng(seed)
    rng.shuffle(items)
    n_val = round(len(items) * (1 - train_fraction))

    logging.info(f"Random split: {len(items)} items, {n_val} for validation, {len(items) - n_val} for training")

    return items[n_val:], items[:n_val]


def create_zarr_dataset(
        items,
        out_path,
        acq_freq,
        train_fraction,
        seed,
        stratified=True,
):
    items = list(items)

    if stratified:
        train_items, val_items = stratified_split(items, train_fraction, seed)
    else:
        train_items, val_items = random_split(items, train_fraction, seed)

    root = zarr.open(out_path, mode='w')

    compressors = zarr.codecs.BloscCodec(
        cname='zstd', clevel=3, shuffle=zarr.codecs.BloscShuffle.bitshuffle)

    for split_name, split_items in [("train", train_items), ("val", val_items)]:
        group = root.create_group(split_name)

        idx = 0
        for item in tqdm(split_items, desc=f"Writing {split_name}"):
            meta = item["Metadata"]

            try:
                video = extract_video(item)
                video, meta = throw_out_frames(video, meta, acq_freq)
            except Exception as e:
                logging.warning(f"Skipping {split_name} item {idx} due to error: {e}")
                continue

            arr = group.create_array(
                name=str(idx),
                data=video,
                chunks=(64, 1, 256, 256),
                compressors=compressors,
            )

            arr.attrs["Metadata"] = meta
            idx += 1


def main():
    parser = argparse.ArgumentParser(
        description="Convert PKL-listed TIFF videos to Zarr dataset"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to PKL file containing list of {'path','metadata'} dicts"
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Output Zarr directory"
    )

    parser.add_argument(
        "--log",
        default="gen.log",
        help="Log file to save warnings and info about the matching process"
    )

    parser.add_argument(
        "--acq_freq",
        type=float,
        default=15.0,
        help="Target acquisition frequency in minutes (default: 15.0)"
    )

    parser.add_argument(
        "--train_fraction",
        type=float,
        default=0.8,
        help="Fraction of data to use for training (default: 0.8)"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )

    parser.add_argument(
        "--stratified",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Split within every (experiment, cell type, inhibitor) group, with at least one item of "
             "each group in validation (default). With --no-stratified, all items are shuffled "
             "together and split at random."
    )

    args = parser.parse_args()

    logging.basicConfig(
        filename=args.log,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )

    try:
        items = load_pkl(args.input)
    except Exception as e:
        logging.error(f"Failed to load PKL file: {e}")
        return

    logging.info(f"Loaded {len(items)} items from PKL.")

    create_zarr_dataset(
        items, args.output, args.acq_freq, args.train_fraction, args.seed, stratified=args.stratified
    )

    logging.info(f"Zarr dataset created at {args.output}")


if __name__ == "__main__":
    main()
