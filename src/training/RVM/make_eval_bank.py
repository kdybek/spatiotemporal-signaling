"""Creates the fixed evaluation bank (a CSV manifest of clips) for downstream probing.

Example:
    python make_eval_bank.py --dataset_path $DATA_DIR/geminin_drugs.zarr \
                             --output eval_bank/bank_v1.csv
"""

from datetime import datetime

import yaml
from absl import app, flags

from utils.eval_bank import BANK_FRAMES, create_bank, save_bank

FLAGS = flags.FLAGS

flags.DEFINE_string("dataset_path", None, "Path to the zarr dataset.", required=True)
flags.DEFINE_string("group", "val", "Zarr group (split) the bank clips come from.")
flags.DEFINE_string(
    "split_config",
    "downstream_split.yaml",
    "YAML with lists of experiment paths; the bank covers all listed experiments.",
)
flags.DEFINE_string("output", "eval_bank/bank_v1.csv", "Output CSV (a .json with the settings is written next to it).")
flags.DEFINE_integer("clip_size", 256, "Clip side in model pixels (40x crops are twice as large and downsampled).")
flags.DEFINE_float("acq_freq", 15.0, "Acquisition frequency (minutes) of the clips.")
flags.DEFINE_integer("clips_per_video", 200, "Clips per video.")
flags.DEFINE_integer("max_frames", max(BANK_FRAMES), "Longest clip (frames) the bank must allow.")
flags.DEFINE_integer(
    "min_gap_frames",
    max(BANK_FRAMES),
    "Minimum |t2 - t1| (clip frames) between a clip and its order-task partners.",
)
flags.DEFINE_integer("seed", 0, "Random seed.")


def main(_):
    with open(FLAGS.split_config) as f:
        split_config = yaml.safe_load(f)

    bank, skipped = create_bank(
        zarr_path=FLAGS.dataset_path,
        split_config=split_config,
        clip_size=FLAGS.clip_size,
        acq_freq=FLAGS.acq_freq,
        clips_per_video=FLAGS.clips_per_video,
        max_frames=FLAGS.max_frames,
        min_gap_frames=FLAGS.min_gap_frames,
        seed=FLAGS.seed,
        group=FLAGS.group,
    )

    for video, reason in skipped:
        print(f"Skipped video {video}: {reason}")

    info = {
        "dataset_path": FLAGS.dataset_path,
        "group": FLAGS.group,
        "split_config": FLAGS.split_config,
        "clip_size": FLAGS.clip_size,
        "acq_freq": FLAGS.acq_freq,
        "clips_per_video": FLAGS.clips_per_video,
        "max_frames": FLAGS.max_frames,
        "min_gap_frames": FLAGS.min_gap_frames,
        "seed": FLAGS.seed,
        "num_clips": len(bank),
        "num_videos": int(bank["video"].nunique()),
        "skipped_videos": [v for v, _ in skipped],
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    save_bank(bank, info, FLAGS.output)

    videos = bank.drop_duplicates("video")
    print(f"\n{len(bank)} clips from {len(videos)} videos written to {FLAGS.output}\n")
    print("Videos per experiment:")
    print(videos.groupby("experiment").size().to_string())
    print("\nVideos per cell type / treatment:")
    print(videos.groupby(["cell_type", "treatment"]).size().unstack(fill_value=0).to_string())
    print(f"\nMean overlap of diff_loc partners: {bank['diff_overlap'].mean():.3f}")


if __name__ == "__main__":
    app.run(main)
