"""Fixed evaluation bank of clips for downstream (probing) evaluation.

The bank is a CSV manifest: one row per clip, with the video, its labels and the clip
coordinates (in stored zarr frames / pixels, before the 2x downsampling of 40x videos). Every
row also defines two partner clips for the frame-order tasks:

    clip      frames from t1, location (y1, x1)
    same_loc  frames from t2, location (y1, x1)
    diff_loc  frames from t2, location (y2, x2)  (as little spatial overlap with clip as possible)

A clip with `frames` frames starts at its anchor time and takes `frames` frames with the
acquisition step, so all frame counts share the same anchors (shorter clips are prefixes).
"""

import json
import os
import re
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from queue import Queue, Empty, Full

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import zarr

from utils.dataloader import (
    downsample_video_2x,
    experiment_name_from_metadata,
    get_channel_selection,
    get_clip_geometry,
)

VIEWS = ("clip", "same_loc", "diff_loc")
VIEW_COORDS = {
    "clip": ("t1", "y1", "x1"),
    "same_loc": ("t2", "y1", "x1"),
    "diff_loc": ("t2", "y2", "x2"),
}
BANK_FRAMES = (1, 2, 4, 8)


def sanitize_cell_type(cell_type):
    s = re.sub(r"^MCF10A_", "", cell_type)
    s = re.sub(r"_Clone.*$", "", s)

    return s


# ---------------------------------------------------------------------------------------------
# Bank creation
# ---------------------------------------------------------------------------------------------


def _overlap_fraction(y1, x1, y2, x2, crop):
    oy = np.maximum(0, crop - np.abs(y2 - y1))
    ox = np.maximum(0, crop - np.abs(x2 - x1))
    return oy * ox / crop**2


def sample_video_clips(rng, T, H, W, crop, span, n, min_gap, n_candidates=64):
    """Samples n clips with distinct (t1, y1, x1) anchors and their order-task partners.

    Args:
        T, H, W: Video shape in stored frames / pixels.
        crop: Crop side in stored pixels.
        span: Stored frames covered by the longest clip.
        min_gap: Minimum |t2 - t1| in stored frames.
    """
    max_t = T - span
    if max_t < min_gap:
        raise ValueError(f"Video too short: {T} frames, need {span + min_gap}")
    n_anchors = (max_t + 1) * (H - crop + 1) * (W - crop + 1)
    if n_anchors < n:
        raise ValueError(f"Only {n_anchors} distinct anchors, need {n}")

    rows = []
    seen = set()
    while len(rows) < n:
        t1 = int(rng.integers(0, max_t + 1))
        y1 = int(rng.integers(0, H - crop + 1))
        x1 = int(rng.integers(0, W - crop + 1))
        if (t1, y1, x1) in seen:
            continue
        seen.add((t1, y1, x1))

        t2_candidates = np.concatenate(
            [np.arange(0, t1 - min_gap + 1), np.arange(t1 + min_gap, max_t + 1)]
        )
        t2 = int(rng.choice(t2_candidates))

        # The partner location with the least overlap among random candidates. Candidates are
        # random, so ties are broken randomly.
        ys = rng.integers(0, H - crop + 1, n_candidates)
        xs = rng.integers(0, W - crop + 1, n_candidates)
        overlaps = _overlap_fraction(y1, x1, ys, xs, crop)
        best = int(np.argmin(overlaps))

        rows.append(
            {
                "t1": t1,
                "y1": y1,
                "x1": x1,
                "t2": t2,
                "y2": int(ys[best]),
                "x2": int(xs[best]),
                "diff_overlap": float(overlaps[best]),
            }
        )

    return rows


def _video_sort_key(name):
    return (0, int(name)) if name.isdigit() else (1, name)


def create_bank(
    zarr_path,
    split_config,
    clip_size,
    acq_freq,
    clips_per_video,
    max_frames,
    min_gap_frames,
    seed,
    group="val",
):
    """Builds the bank manifest.

    Args:
        split_config: Dict with experiment path lists (e.g. "train" / "test" from
            downstream_split.yaml). The bank contains the videos of all listed experiments; the
            list a video's experiment came from is kept in the `split_list` column.
        min_gap_frames: Minimum |t2 - t1| in clip frames (multiplied by the acquisition step).

    Returns:
        (bank DataFrame, list of skipped (video, reason)).
    """
    path_to_list = {}
    for list_name, paths in split_config.items():
        for path in paths or []:
            path_to_list[path] = list_name

    root = zarr.open(zarr_path, mode="r")[group]
    rows = []
    skipped = []
    for video in sorted(root, key=_video_sort_key):
        arr = root[video]
        meta = arr.attrs["Metadata"]
        if meta["Path"] not in path_to_list:
            continue

        try:
            step, crop, _ = get_clip_geometry(meta, clip_size, acq_freq)
            T, _, H, W = arr.shape
            span = max_frames * step - (step - 1)
            # Seeded per video so a video's clips do not depend on which other videos exist.
            rng = np.random.default_rng([seed, zlib.crc32(video.encode())])
            clips = sample_video_clips(
                rng, T, H, W, crop, span, clips_per_video, min_gap_frames * step
            )
        except ValueError as e:
            skipped.append((video, str(e)))
            continue

        for rank, clip in enumerate(clips):
            rows.append(
                {
                    "clip_id": f"{video}_{rank:04d}",
                    "video": video,
                    "rank": rank,
                    "experiment": experiment_name_from_metadata(meta),
                    "split_list": path_to_list[meta["Path"]],
                    "cell_type": sanitize_cell_type(meta["Cell_type"]),
                    "treatment": meta["Inhibitor"],
                    "magnification": meta["Magnification"],
                    **clip,
                }
            )

    return pd.DataFrame(rows), skipped


def save_bank(bank, info, csv_path):
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    bank.to_csv(csv_path, index=False)
    with open(os.path.splitext(csv_path)[0] + ".json", "w") as f:
        json.dump(info, f, indent=4)


def load_bank(csv_path, max_clips_per_video=None):
    """Loads the bank, optionally keeping the first max_clips_per_video clips of every video.

    Clips are sampled i.i.d., so the first k ranks are a random subset of the video's clips.
    """
    bank = pd.read_csv(csv_path, dtype={"video": str, "clip_id": str})
    if max_clips_per_video is not None:
        bank = bank[bank["rank"] < max_clips_per_video]
    return bank.reset_index(drop=True)


def load_bank_info(csv_path):
    with open(os.path.splitext(csv_path)[0] + ".json") as f:
        return json.load(f)


def check_bank_compatible(csv_path, dataset_path, clip_size, acq_freq):
    """Raises if the bank's crops were planned for another clip size or frame rate; warns if it
    was made from a differently named dataset (rows refer to videos by zarr key)."""
    info = load_bank_info(csv_path)
    for key, value in (("clip_size", clip_size), ("acq_freq", acq_freq)):
        if float(info[key]) != float(value):
            raise ValueError(f"The bank was made with {key}={info[key]}, but {key}={value} is used")
    if os.path.basename(os.path.normpath(info["dataset_path"])) != os.path.basename(
        os.path.normpath(dataset_path)
    ):
        print(f"Warning: the bank was made from {info['dataset_path']}, the data is "
              f"{dataset_path}. Bank rows refer to videos by zarr key.")


# ---------------------------------------------------------------------------------------------
# Reading clips
# ---------------------------------------------------------------------------------------------


class _ProducerError:
    def __init__(self, exc):
        self.exc = exc


class BankClipReader:
    """Cuts bank clips out of the zarr dataset, one video at a time.

    A video's time range is read once and all its clips are cut from memory: with free
    coordinates, reading clips one by one would decompress the same chunks many times.
    """

    def __init__(
        self,
        zarr_path,
        clip_size,
        acq_freq,
        channel_names_list,
        transform_pipeline,
        group="val",
        num_threads=8,
    ):
        self.root = zarr.open(zarr_path, mode="r")[group]
        self.clip_size = clip_size
        self.acq_freq = acq_freq
        self.channel_names_list = channel_names_list
        self.transform_pipeline = transform_pipeline
        self.num_threads = num_threads

    def _video_batches(self, bank, frames_list, views, batch_size, pool):
        for video, rows in bank.groupby("video", sort=False):
            arr = self.root[video]
            meta = arr.attrs["Metadata"]
            # Bank rows refer to videos by zarr key, so a bank only fits the dataset it was made from.
            if experiment_name_from_metadata(meta) != rows["experiment"].iloc[0]:
                raise ValueError(
                    f"Video {video} is from {experiment_name_from_metadata(meta)}, but the bank "
                    f"says {rows['experiment'].iloc[0]}: was the bank made from another dataset?"
                )
            channel_indices, channel_inds, num_present = get_channel_selection(
                meta, self.channel_names_list
            )
            step, crop, downsample = get_clip_geometry(meta, self.clip_size, self.acq_freq)

            t_cols = sorted({VIEW_COORDS[v][0] for v in views})
            max_span = max(frames_list) * step - (step - 1)
            t_start = int(min(rows[c].min() for c in t_cols))
            t_end = int(max(rows[c].max() for c in t_cols)) + max_span
            if t_end > arr.shape[0]:
                raise ValueError(f"Bank clips of video {video} exceed its {arr.shape[0]} frames")

            unique_channels = sorted(set(channel_indices))
            positions = [unique_channels.index(c) for c in channel_indices]
            raw = arr.oindex[t_start:t_end, unique_channels]

            def prepare(t, y, x, frames):
                span = frames * step - (step - 1)
                clip = raw[t - t_start : t - t_start + span : step][
                    :, positions, y : y + crop, x : x + crop
                ]
                clip = clip.astype("float32")
                if downsample:
                    clip = downsample_video_2x(clip)
                clip = self.transform_pipeline(clip, meta)
                return np.ascontiguousarray(np.transpose(clip, (0, 2, 3, 1)))  # (T, H, W, C)

            for start in range(0, len(rows), batch_size):
                sub = rows.iloc[start : start + batch_size]
                clips = {}
                for frames in frames_list:
                    for view in views:
                        t_col, y_col, x_col = VIEW_COORDS[view]
                        args = zip(
                            sub[t_col].to_numpy(), sub[y_col].to_numpy(), sub[x_col].to_numpy()
                        )
                        clips[(frames, view)] = np.stack(
                            list(pool.map(lambda a: prepare(*a, frames), args))
                        )

                n = len(sub)
                yield {
                    "index": sub.index.to_numpy(),
                    "clips": clips,
                    "channel_inds": np.tile(channel_inds, (n, 1)),
                    "num_present": np.full((n,), num_present, dtype=np.int32),
                }

    def iter_batches(self, bank, frames_list, views=VIEWS, batch_size=32, prefetch=2):
        """Yields batches of clips; all clips of a batch come from the same video.

        Batches are prepared in a background thread while the caller encodes the previous one.

        Yields dicts with:
            index: Row positions in `bank` (which must have a RangeIndex).
            clips: {(frames, view): (n, frames, H, W, C) float32}.
            channel_inds: (n, c). num_present: (n,).
        """
        queue = Queue(maxsize=prefetch)
        stop = threading.Event()
        done = object()

        def put(item):
            while not stop.is_set():
                try:
                    queue.put(item, timeout=0.1)
                    return
                except Full:
                    pass

        def producer():
            try:
                with ThreadPoolExecutor(self.num_threads) as pool:
                    for batch in self._video_batches(bank, frames_list, views, batch_size, pool):
                        if stop.is_set():
                            return
                        put(batch)
                put(done)
            except Exception as e:
                put(_ProducerError(e))

        thread = threading.Thread(target=producer, daemon=True)
        thread.start()
        try:
            while True:
                try:
                    item = queue.get(timeout=1.0)
                except Empty:
                    if not thread.is_alive():
                        raise RuntimeError("Bank reader thread exited unexpectedly")
                    continue
                if item is done:
                    return
                if isinstance(item, _ProducerError):
                    raise item.exc
                yield item
        finally:
            stop.set()


# ---------------------------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------------------------


def pad_batch(x, batch_size):
    n = x.shape[0]
    if n == batch_size:
        return x
    pad = np.repeat(x[-1:], batch_size - n, axis=0)
    return np.concatenate([x, pad], axis=0)


def make_encode_fn(model):
    """Jitted encoder: (params, clips (B,T,H,W,C), channel_inds (B,c)) -> (B,T,c,h,w,D)."""
    key = jax.random.PRNGKey(0)

    @jax.jit
    def encode(params, clips, channel_inds):
        return model.apply(
            {"params": params}, clips, channel_inds, method=model.encode, rngs={"default": key}
        )

    return encode


def make_pooled_encode_fn(model):
    """Jitted encoder followed by mean pooling over all tokens: -> (B, D)."""
    key = jax.random.PRNGKey(0)

    @jax.jit
    def pooled_encode(params, clips, channel_inds):
        tokens = model.apply(
            {"params": params}, clips, channel_inds, method=model.encode, rngs={"default": key}
        )
        B, D = tokens.shape[0], tokens.shape[-1]
        return tokens.astype(jnp.float32).reshape(B, -1, D).mean(axis=1)

    return pooled_encode


def feature_names(channel_names_list, features=("all", "channels")):
    """Expands "channels" into one feature per channel name."""
    names = []
    for feat in features:
        names.extend(channel_names_list if feat == "channels" else [feat])
    unknown = set(names) - {"all", *channel_names_list}
    if unknown:
        raise ValueError(f"Unknown features {sorted(unknown)}: use 'all', 'channels' or channel names")
    return list(dict.fromkeys(names))


def feature_channel_inds(feat, channel_inds, num_present, channel_names_list):
    """Channel slots to encode for a feature, or None when the video does not have the channel.

    "all" encodes the video's channels together (as the model sees them in training); a channel
    name encodes that channel alone.

    Args:
        channel_inds: (B, c) slots of the batch (all clips of a batch come from one video).
        num_present: (B,) number of leading slots that are real channels.
    """
    if feat == "all":
        return channel_inds
    channel = channel_names_list.index(feat)
    if channel not in channel_inds[0, : num_present[0]]:
        return None
    return np.full((channel_inds.shape[0], 1), channel, dtype=channel_inds.dtype)


def feature_key(frames, view, feat):
    return f"f{frames}/{view}/{feat}"


def extract_bank_features(
    model,
    params,
    reader,
    bank,
    channel_names_list,
    frames_list=BANK_FRAMES,
    views=VIEWS,
    features=("all",),
    batch_size=32,
    progress=None,
):
    """Encodes every bank clip and returns mean-pooled features.

    Args:
        features: "all" and / or channel names (see feature_names).

    Returns:
        {feature_key(frames, view, feat): (len(bank), D) float32 array}, rows aligned with bank.
        Rows of clips whose video lacks a feature's channel are NaN.
    """
    pooled_encode = make_pooled_encode_fn(model)
    out = {}
    batches = reader.iter_batches(bank, frames_list, views, batch_size=batch_size)
    if progress is not None:
        batches = progress(batches)

    for batch in batches:
        index = batch["index"]
        n = len(index)
        for feat in features:
            channel_inds = feature_channel_inds(
                feat, batch["channel_inds"], batch["num_present"], channel_names_list
            )
            if channel_inds is None:
                continue
            channel_inds = pad_batch(channel_inds, batch_size)
            for (frames, view), clips in batch["clips"].items():
                values = np.asarray(pooled_encode(params, pad_batch(clips, batch_size), channel_inds)[:n])
                key = feature_key(frames, view, feat)
                if key not in out:
                    out[key] = np.full((len(bank), values.shape[1]), np.nan, np.float32)
                out[key][index] = values

    for key, values in out.items():
        if key.endswith("/all") and np.isnan(values).any():
            raise RuntimeError(f"Features {key} are missing for some bank clips")

    return out


def save_features(path, features, bank, computed):
    """Saves features; `computed` lists every key that was extracted, including channel features
    that no bank clip has (and so are absent from `features`)."""
    np.savez(
        path, clip_id=bank["clip_id"].to_numpy(), computed=np.array(sorted(computed)), **features
    )


def load_features(path, bank):
    """Returns (features aligned with bank, set of extracted keys)."""
    data = np.load(path, allow_pickle=True)
    clip_ids = data["clip_id"]
    position = {c: i for i, c in enumerate(clip_ids)}
    missing = [c for c in bank["clip_id"] if c not in position]
    if missing:
        raise ValueError(f"{len(missing)} bank clips are missing from {path}")
    rows = np.array([position[c] for c in bank["clip_id"]])
    keys = [k for k in data.files if k not in ("clip_id", "computed")]
    computed = set(data["computed"].tolist()) if "computed" in data.files else set(keys)
    return {k: data[k][rows] for k in keys}, computed
