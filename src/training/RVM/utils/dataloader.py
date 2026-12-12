import os
import zarr
import numpy as np
import jax.numpy as jnp
from skimage.filters import butterworth
import math
from concurrent.futures import ThreadPoolExecutor
from queue import Queue, Full
from threading import Event

from utils.normalization_stats import EXPERIMENT_CHANNEL_STATS, GEMININ_DRUGS_GLOBAL_CHANNEL_STATS


def percentile_norm(video):
    for c in range(video.shape[1]):  # per channel
        p1, p99 = np.percentile(video[:, c], (1, 99))
        video[:, c] = np.clip(video[:, c], p1, p99)
        video[:, c] = (video[:, c] - p1) / max(p99 - p1, 1e-8)

    return video


def experiment_name_from_metadata(metadata):
    """Experiment name = last component of metadata["Path"]."""
    return os.path.basename(os.path.normpath(metadata["Path"]))


def stats_norm(video, mean, std):
    """Standardize each channel of a (T, C, H, W) video with per-channel mean / std arrays of shape (C,)."""
    return (video - mean[None, :, None, None]) / std[None, :, None, None]


def butterworth_filter(video, cutoff, order, per_frame):
    if per_frame:
        filtered_video = np.empty_like(video)
        for t in range(video.shape[0]):
            for c in range(video.shape[1]):
                filtered_video[t, c] = butterworth(
                    video[t, c],
                    cutoff_frequency_ratio=cutoff,
                    order=order,
                    high_pass=False
                )
        return filtered_video
    else:
        # Apply the filter across the entire video (treating it as a 3D volume)
        filtered_video = np.empty_like(video)
        for c in range(video.shape[1]):
            filtered_video[:, c] = butterworth(
                video[:, c],
                cutoff_frequency_ratio=cutoff,
                order=order,
                high_pass=False
            )
        return filtered_video


def downsample_video_2x(video):
    # Average 2x2 blocks to downsample by a factor of 2 in height and width
    return (
        video[:, :, 0::2, 0::2] +
        video[:, :, 0::2, 1::2] +
        video[:, :, 1::2, 0::2] +
        video[:, :, 1::2, 1::2]
    ) / 4.0


def snap_to_chunk_size(value, chunk_size):
    return (value // chunk_size) * chunk_size


def find_chunk_size(zarr_chunk, frames):
    for d in range(frames, zarr_chunk + 1):
        if zarr_chunk % d == 0:
            return d

    return zarr_chunk


def get_channel_selection(video_metadata, channel_names_list, num_available_channels=3):
    """Map the requested channels onto the channels stored in a video.

    Returns:
        channel_indices: For each name in channel_names_list, its index on the video's C axis
            (0 as a placeholder for channels the video does not have).
        channel_inds: Indices into channel_names_list of the channels fed to the model: the
            present channels first, truncated to num_available_channels.
        num_present: How many entries of channel_inds are channels the video actually has.
    """
    channel_indices = [video_metadata.get(f"{name}_idx", 0) for name in channel_names_list]
    channel_mask = [video_metadata.get(f"{name}_idx", 10000) for name in channel_names_list]
    channel_mask = np.array(channel_mask) < 10000  # True for channels that are present
    channel_inds = np.argsort(~channel_mask, kind='stable')[:num_available_channels]
    num_present = int(min(channel_mask.sum(), num_available_channels))
    return channel_indices, channel_inds, num_present


def get_clip_geometry(video_metadata, clip_size, acq_freq):
    """Frame step and crop size (in stored pixels) needed to cut a clip from a video.

    Returns:
        step: Number of stored frames between consecutive clip frames.
        crop_size: Side of the crop in stored pixels (2 * clip_size for 40x videos).
        downsample_2x: Whether the crop has to be downsampled 2x to clip_size.
    """
    original_acq_freq = video_metadata["Acq_freq_min"]
    magnification = video_metadata["Magnification"]
    step = acq_freq / original_acq_freq

    if not math.isclose(step, round(step), abs_tol=1e-5):
        raise ValueError(f"Acq_freq {acq_freq} is not an integer multiple of video Acq_freq_min {
                         original_acq_freq}")

    step = int(round(step))

    if magnification == 40:
        return step, 2 * clip_size, True  # Double the crop to get the same field of view
    elif magnification == 20:
        return step, clip_size, False
    else:
        raise ValueError(f"Unsupported Magnification {magnification}")


def get_clip(
        root,
        video_name,
        clip_frames,
        clip_size,
        acq_freq,
        channel_names_list,
        random_crop,
        num_available_channels=3,
        validation=False,
    ):
    video_shape = root[video_name].shape
    video_metadata = root[video_name].attrs["Metadata"]
    channel_indices, channel_inds, _ = get_channel_selection(
        video_metadata, channel_names_list, num_available_channels
    )
    T, C, H, W = video_shape
    step, clip_size, downsample_2x = get_clip_geometry(video_metadata, clip_size, acq_freq)

    # Total frames needed to get clip_frames with the given step
    min_frames_needed = clip_frames * step - (step - 1)
    if T < min_frames_needed or H < clip_size or W < clip_size:
        raise ValueError(f"Video shape {video_shape} is smaller than clip requirements: "
                         f"clip_frames={clip_frames}, clip_size={clip_size}")

    if validation:  # This is ugly, but all the things that can be wrong with the video should be caught up to this point
        return

    if random_crop:
        start_t = np.random.randint(0, T - min_frames_needed + 1)
        start_h = np.random.randint(0, H - clip_size + 1)
        start_w = np.random.randint(0, W - clip_size + 1)
    else:
        start_t = (T - min_frames_needed) // 2
        start_h = (H - clip_size) // 2
        start_w = (W - clip_size) // 2

    optimal_chunk_size_t = find_chunk_size(root[video_name].chunks[0], min_frames_needed)

    start_t = snap_to_chunk_size(start_t, optimal_chunk_size_t)
    start_h = snap_to_chunk_size(start_h, root[video_name].chunks[2])
    start_w = snap_to_chunk_size(start_w, root[video_name].chunks[3])

    clip = root[video_name][start_t:start_t + min_frames_needed:step, channel_indices,
                            start_h:start_h + clip_size, start_w:start_w + clip_size]

    if downsample_2x:
        clip = downsample_video_2x(clip)

    return clip, channel_inds


STATS_NORM_TRANSFORMS = ("global_norm", "experiment_norm")


class TransformPipeline:
    def __init__(
        self,
        transform_names_list,
        arcsinh_cofactor,
        butterworth_cutoff,
        butterworth_order,
        per_frame_butterworth,
        channel_names_list=None,
    ):
        """
        Args:
            transform_names_list: Transforms applied in order. Supported: percentile_norm, arcsinh,
                log1p, butterworth, global_norm, experiment_norm.
                global_norm / experiment_norm standardize each channel with the geminin_drugs dataset-wide /
                per-experiment statistics from utils/normalization_stats.py. Those statistics were
                computed after "arcsinh butterworth", so use them as the last step of that pipeline.
            channel_names_list: Channel order of the videos (C axis). Required for global_norm and
                experiment_norm.
        """
        self.transform_names_list = transform_names_list
        self.arcsinh_cofactor = arcsinh_cofactor
        self.butterworth_cutoff = butterworth_cutoff
        self.butterworth_order = butterworth_order
        self.per_frame_butterworth = per_frame_butterworth
        self.channel_names_list = channel_names_list

        if any(name in STATS_NORM_TRANSFORMS for name in transform_names_list):
            if channel_names_list is None:
                raise ValueError(
                    f"channel_names_list is required for the {STATS_NORM_TRANSFORMS} transforms."
                )
            unknown = [name for name in channel_names_list if name not in GEMININ_DRUGS_GLOBAL_CHANNEL_STATS]
            if unknown:
                raise ValueError(f"No normalization statistics for channels {unknown}.")

            self.global_mean, self.global_std = self._stats_arrays(GEMININ_DRUGS_GLOBAL_CHANNEL_STATS)
            # Channels not recorded in an experiment fall back to the global statistics. Their
            # (placeholder) data is never fed to the model, since channel_inds excludes them.
            self.experiment_stats = {
                experiment: self._stats_arrays({**GEMININ_DRUGS_GLOBAL_CHANNEL_STATS, **channel_stats})
                for experiment, channel_stats in EXPERIMENT_CHANNEL_STATS.items()
            }

    def check_experiments(self, experiments):
        """Raise if experiment_norm is used and some experiments have no normalization statistics.

        Called before training / evaluation so a missing experiment fails at startup instead of
        when its first clip is drawn.

        Args:
            experiments: Iterable of experiment names or video metadata dicts.
        """
        if "experiment_norm" not in self.transform_names_list:
            return
        counts = {}
        for item in experiments:
            name = experiment_name_from_metadata(item) if isinstance(item, dict) else item
            counts[name] = counts.get(name, 0) + 1
        missing = sorted(name for name in counts if name not in self.experiment_stats)
        if missing:
            listing = "\n".join(f"  {name} ({counts[name]} videos)" for name in missing)
            raise ValueError(
                f"experiment_norm: no normalization statistics for {len(missing)} experiment(s):\n"
                f"{listing}\nCompute them with examine_dataset.py and add them to "
                "utils/normalization_stats.py, or drop experiment_norm from --transforms."
            )

    def _stats_arrays(self, channel_stats):
        mean = np.array([channel_stats[name]["mean"] for name in self.channel_names_list], dtype=np.float32)
        std = np.array([channel_stats[name]["std"] for name in self.channel_names_list], dtype=np.float32)
        return mean, std

    def __call__(self, video, metadata=None):
        """
        Args:
            video: (T, C, H, W) array, channels ordered as channel_names_list.
            metadata: The video's metadata dict. Required for experiment_norm.
        """
        for transform_name in self.transform_names_list:
            if transform_name == 'percentile_norm':
                video = percentile_norm(video)
            elif transform_name == 'global_norm':
                video = stats_norm(video, self.global_mean, self.global_std)
            elif transform_name == 'experiment_norm':
                if metadata is None:
                    raise ValueError("experiment_norm requires the video metadata.")
                experiment = experiment_name_from_metadata(metadata)
                if experiment not in self.experiment_stats:
                    raise KeyError(f"No normalization statistics for experiment '{experiment}'.")
                video = stats_norm(video, *self.experiment_stats[experiment])
            elif transform_name == 'arcsinh':
                video = np.arcsinh(video / self.arcsinh_cofactor)
            elif transform_name == 'log1p':
                video = np.log1p(video)
            elif transform_name == 'butterworth':
                video = butterworth_filter(
                    video, cutoff=self.butterworth_cutoff, order=self.butterworth_order, per_frame=self.per_frame_butterworth)
            else:
                raise ValueError(f"Unsupported transform: {transform_name}")

        return video


class ZarrVideoDataset():
    def __init__(
        self,
        videos,
        clip_frames,
        clip_size,
        acq_freq,
        channel_names_list,
        transform_pipeline,
        augment,
        random_crop,
    ):
        """
        Args:
            videos: List of (zarr_group, video_name) pairs. The groups may come from different
                zarr files, so one dataset can combine several datasets.
        """
        self.videos = videos
        self.clip_frames = clip_frames
        self.clip_size = clip_size
        self.acq_freq = acq_freq
        self.channel_names_list = channel_names_list
        self.transform_pipeline = transform_pipeline
        self.augment = augment
        self.random_crop = random_crop

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, idx):
        group, video_name = self.videos[idx]
        video, channel_inds = get_clip(
            group,
            video_name,
            self.clip_frames,
            self.clip_size,
            self.acq_freq,
            self.channel_names_list,
            self.random_crop,
        )

        metadata = group[video_name].attrs["Metadata"]

        video = video.astype("float32")
        video = self.transform_pipeline(video, metadata)

        if self.augment:
            # Random horizontal flip
            if np.random.rand() < 0.5:
                video = video[:, :, :, ::-1].copy()

            # Random vertical flip
            if np.random.rand() < 0.5:
                video = video[:, :, ::-1, :].copy()

        return video, channel_inds, metadata

    def get_all_metadata(self):
        return [group[video_name].attrs["Metadata"] for group, video_name in self.videos]


# Usefull for debugging
class DummyDataset():
    def __init__(self, clip_frames, clip_size, acq_freq, channel_names_list):
        self.clip_frames = clip_frames
        self.clip_size = clip_size
        self.acq_freq = acq_freq
        self.channel_names_list = channel_names_list

    def __len__(self):
        return 8  # Arbitrary length for the dummy dataset

    def __getitem__(self, idx):
        # Generate a dummy video clip with random values
        video = np.random.rand(self.clip_frames, len(self.channel_names_list), self.clip_size, self.clip_size).astype("float32")
        video = np.clip(video, 0, 1)
        channel_inds = np.arange(len(self.channel_names_list) - 1)  # Dummy channel indices
        metadata = {"Cell_type": f"{idx%3}", "Inhibitor": f"{idx%4}", "Path": f"video_{idx%5}"}  # Dummy metadata

        return video, channel_inds, metadata

    def get_all_metadata(self):
        return [
            {"Cell_type": f"{i%3}", "Inhibitor": f"{i%4}", "Path": f"video_{i%5}"} for i in range(len(self))
        ]  # Dummy metadata for all items


def create_train_val_dummy_datasets(
    clip_frames,
    clip_size,
    acq_freq,
    channel_names_list,
):
    return (
        DummyDataset(clip_frames, clip_size, acq_freq, channel_names_list),
        DummyDataset(clip_frames, clip_size, acq_freq, channel_names_list),
    )


def create_train_val_datasets(
    zarr_path,
    clip_frames,
    clip_size,
    acq_freq,
    channel_names_list,
    transform_pipeline,
    augment_train=True,
    augment_val=False,
    random_crop_train=True,
    random_crop_val=True,
    extra_train_zarr_paths=(),
):
    """
    Args:
        zarr_path: Main dataset. Its "train" group is used for training and its "val" group for
            validation (and the eval bank refers to its videos).
        extra_train_zarr_paths: Additional zarr datasets whose "train" groups are added to the
            training set. Their "val" groups are not used.
    """
    '''
    return create_train_val_dummy_datasets(
        clip_frames=clip_frames,
        clip_size=clip_size,
        acq_freq=acq_freq,
        channel_names_list=channel_names_list,
    )
    '''

    def get_valid_videos(zarr_group, label):
        valid_videos = []
        for video_name in zarr_group:
            try:
                get_clip(
                    root=zarr_group,
                    video_name=video_name,
                    clip_frames=clip_frames,
                    clip_size=clip_size,
                    acq_freq=acq_freq,
                    channel_names_list=channel_names_list,
                    random_crop=False,
                    validation=True,
                )
            except Exception as e:
                print(f"Skipping video {label}/{video_name} due to error: {e}")
                continue

            valid_videos.append((zarr_group, video_name))
        return valid_videos

    root = zarr.open(zarr_path, mode="r")
    train_videos = get_valid_videos(root["train"], f"{zarr_path}/train")
    val_videos = get_valid_videos(root["val"], f"{zarr_path}/val")
    print(f"{zarr_path}: {len(train_videos)} train videos, {len(val_videos)} val videos.")

    for extra_path in extra_train_zarr_paths:
        extra_root = zarr.open(extra_path, mode="r")
        if "train" not in extra_root:
            raise ValueError(f"Extra training dataset {extra_path} has no 'train' group.")
        extra_videos = get_valid_videos(extra_root["train"], f"{extra_path}/train")
        print(f"{extra_path}: {len(extra_videos)} extra train videos.")
        train_videos.extend(extra_videos)

    print(f"Using {len(train_videos)} videos for training and {len(val_videos)} videos for testing.")

    train_dataset = ZarrVideoDataset(
        videos=train_videos,
        clip_frames=clip_frames,
        clip_size=clip_size,
        acq_freq=acq_freq,
        channel_names_list=channel_names_list,
        transform_pipeline=transform_pipeline,
        augment=augment_train,
        random_crop=random_crop_train,
    )

    val_dataset = ZarrVideoDataset(
        videos=val_videos,
        clip_frames=clip_frames,
        clip_size=clip_size,
        acq_freq=acq_freq,
        channel_names_list=channel_names_list,
        transform_pipeline=transform_pipeline,
        augment=augment_val,
        random_crop=random_crop_val,
    )

    # Fail now rather than at the first clip of an experiment without statistics.
    transform_pipeline.check_experiments(
        train_dataset.get_all_metadata() + val_dataset.get_all_metadata()
    )

    return train_dataset, val_dataset


class _WorkerError:
    """Wraps an exception raised in a batch_iterator worker so it can be re-raised by the consumer."""

    def __init__(self, exc):
        self.exc = exc


def batch_iterator(
    dataset,
    batch_size,
    shuffle=True,
    max_workers=8,
    prefetch_buffer_size=128,
):
    indices = np.arange(len(dataset))
    if shuffle:
        np.random.shuffle(indices)

    queue = Queue(maxsize=prefetch_buffer_size)
    stop = Event()

    def worker(idx):
        try:
            item = dataset[idx]
        except Exception as e:
            item = _WorkerError(e)

        while not stop.is_set():
            try:
                queue.put(item, timeout=0.1)
                return
            except Full:
                pass

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(worker, idx) for idx in indices]

        remaining = len(indices)

        try:
            while remaining > 0:
                n = min(batch_size, remaining)

                samples = [queue.get() for _ in range(n)]
                for s in samples:
                    if isinstance(s, _WorkerError):
                        raise s.exc
                remaining -= n

                clips, channel_inds, metadata = zip(*samples)

                yield (
                    np.stack(clips),
                    np.stack(channel_inds),
                    list(metadata),
                )

            # Propagate worker exceptions
            for f in futures:
                f.result()

        finally:
            stop.set()
            executor.shutdown(wait=False, cancel_futures=True)


def prepare_rvm_src_tgt_pairs(
        clip_batch,
        src_frames,
        tgt_frames,
        src_sample_prefix,
        min_offset,
        max_offset
):
    """
    Prepares source and target pairs for RVM training.

    Args:
        clip_batch: A batch of video clips with shape (B, T, C, H, W).
        src_frames: Number of source frames to select.
        tgt_frames: Number of target frames to select.
        src_sample_prefix: Prefix length for source sample selection.
        min_offset: Minimum offset for target frame selection.
        max_offset: Maximum offset for target frame selection.

    Returns:
        src_batch: A batch of source frames.
        tgt_batch: A batch of target frames.
        offsets: A batch of offsets used for target frames.
    """
    # (B, T, C, H, W) -> (B, T, H, W, C)
    clip_batch = np.transpose(clip_batch, (0, 1, 3, 4, 2))

    B, T = clip_batch.shape[:2]

    assert src_sample_prefix + max_offset <= T
    assert src_frames <= src_sample_prefix

    max_src_init_idx = src_sample_prefix - src_frames
    init_src_idx = np.random.randint(
        low=0,
        high=max_src_init_idx + 1,
        size=(B,),
    )

    src_idx = init_src_idx[:, None] + np.arange(src_frames)[None, :]
    src_batch = clip_batch[np.arange(B)[:, None], src_idx]

    offsets = np.random.randint(
        low=min_offset,
        high=max_offset + 1,
        size=(B, tgt_frames),
    )

    tgt_idx = src_idx[:, -1:] + offsets
    tgt_batch = clip_batch[np.arange(B)[:, None], tgt_idx]

    src_batch = jnp.asarray(src_batch)
    tgt_batch = jnp.asarray(tgt_batch)
    offsets = jnp.asarray(offsets)

    return src_batch, tgt_batch, offsets
