"""Full downstream evaluation of a checkpoint on the fixed evaluation bank.

1. Encodes every bank clip (and its order-task partners) once and caches the pooled features.
2. Cross-validates a linear probe for every (task, feature, frames): leave-one-experiment-out
   with the L2 strength chosen by an inner group CV.
3. Draws token attribution maps for a few clips, each computed with the probe of the fold in
   which the clip was held out.

Features: "all" encodes a clip's channels together; each channel name encodes that channel alone
(only for clips whose video has the channel).

Example:
    python downstream_eval.py --run_config eval/rvm_500K_multi_Ch/config.json \
        --checkpoint_path checkpoints/rvm_500K_multi_Ch/checkpoint_500000 \
        --eval_bank eval_bank/bank_v1.csv --out_dir eval/rvm_500K_multi_Ch/bank_v1

Model and preprocessing flags (rvm_variant, channel_names, transforms, ...) are read from
--run_config (a training run's config.json) unless given explicitly; --checkpoint_path is
always explicit.
"""

import json
import os

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import pandas as pd
from absl import app, flags
from tqdm import tqdm

from utils.attribution import class_contrast, plot_attribution, token_contributions
from utils.dataloader import TransformPipeline
from utils.downstream import (
    CLASS_TASKS,
    TASKS,
    evaluate_bank_probes,
    task_inputs,
    task_labels,
    views_for_tasks,
)
from utils.eval_bank import (
    BANK_FRAMES,
    BankClipReader,
    check_bank_compatible,
    extract_bank_features,
    feature_channel_inds,
    feature_key,
    feature_names,
    load_bank,
    load_features,
    make_encode_fn,
    pad_batch,
    save_features,
)
from utils.model import ChannelStatsBaseline, get_rvm
from utils.probing import DEFAULT_LAMBDAS, probe_logits

FLAGS = flags.FLAGS

# Model and data (read from --run_config unless set explicitly)
flags.DEFINE_string("run_config", None, "config.json of the training run.")
flags.DEFINE_string("checkpoint_path", None, "Checkpoint to evaluate.")
flags.DEFINE_boolean(
    "baseline_model", False, "Evaluate the per-channel mean / std baseline instead of a checkpoint."
)
flags.DEFINE_string("dataset_path", None, "Path to the zarr dataset.")
flags.DEFINE_string("rvm_variant", "S", "Variant of the RVM.")
flags.DEFINE_float("src_masking_ratio", 0.0, "Only needed to build the model.")
flags.DEFINE_float("tgt_masking_ratio", 0.95, "Only needed to build the model.")
flags.DEFINE_string("channel_names", "Ch_H2B Ch_ERK-KTR Ch_AKT-KTR Ch_Geminin", "Channel list of the model.")
flags.DEFINE_integer("clip_size", 256, "Clip side in model pixels.")
flags.DEFINE_float("acq_freq", 15.0, "Acquisition frequency (minutes).")
flags.DEFINE_string("transforms", "arcsinh butterworth percentile_norm", "Preprocessing transforms.")
flags.DEFINE_float("arcsinh_cofactor", 5.0, "Cofactor for arcsinh transform.")
flags.DEFINE_float("butterworth_cutoff", 0.2, "Butterworth cutoff.")
flags.DEFINE_integer("butterworth_order", 2, "Butterworth order.")
flags.DEFINE_boolean("per_frame_butterworth", True, "Butterworth per frame.")

# Bank and features
flags.DEFINE_string("eval_bank", None, "Evaluation bank CSV.", required=True)
flags.DEFINE_integer("max_clips_per_video", -1, "Use only the first k bank clips of every video (-1: all).")
flags.DEFINE_string("out_dir", None, "Output directory.", required=True)
flags.DEFINE_list("frames", [str(f) for f in BANK_FRAMES], "Clip frame counts.")
flags.DEFINE_list(
    "features",
    ["all", "channels"],
    "'all' (channels encoded together), 'channels' (each channel encoded alone) and / or "
    "channel names.",
)
flags.DEFINE_list("tasks", list(TASKS), "Tasks.")
flags.DEFINE_integer("batch_size", 32, "Encoding batch size.")
flags.DEFINE_integer("num_threads", 8, "Threads that cut and preprocess clips.")
flags.DEFINE_boolean("reuse_features", True, "Reuse out_dir/features.npz if it has all needed features.")

# Probing
flags.DEFINE_enum("cv", "loeo", ["loeo", "kfold"], "Outer CV over experiments.")
flags.DEFINE_integer("n_folds", 5, "Folds for --cv=kfold and for the experiment control task.")
flags.DEFINE_list("lambdas", [str(lam) for lam in DEFAULT_LAMBDAS], "L2 strengths for the inner CV.")
flags.DEFINE_integer("inner_folds", 3, "Inner group folds for choosing lambda.")
flags.DEFINE_integer("maxiter", 100, "L-BFGS iterations per probe.")
flags.DEFINE_list("probes", ["linear", "knn"], "Probes: linear (logistic regression) and / or knn.")
flags.DEFINE_integer("knn_k", 20, "Neighbours of the kNN probe.")
flags.DEFINE_float("knn_temperature", 0.07, "Temperature of the kNN vote weights exp(sim / T).")

# Attribution
flags.DEFINE_list("attribution_tasks", ["cell_type", "treatment"], "Classification tasks to draw maps for.")
flags.DEFINE_list(
    "attribution_features", ["all", "channels"], "Features to draw maps for (as --features)."
)
flags.DEFINE_integer("attribution_frames", 4, "Clip frames for attribution maps.")
flags.DEFINE_integer("attribution_clips_per_class", 2, "Clips (from different videos) per class.")

flags.DEFINE_boolean("wandb", False, "Log the results table to wandb.")
flags.DEFINE_string("run_group", "downstream_eval", "wandb group.")

RUN_CONFIG_KEYS = (
    "dataset_path", "rvm_variant", "src_masking_ratio", "tgt_masking_ratio", "channel_names",
    "clip_size", "acq_freq", "transforms", "arcsinh_cofactor", "butterworth_cutoff",
    "butterworth_order", "per_frame_butterworth",
)  # Not checkpoint_path: a training config stores the checkpoint the run resumed from.


def apply_run_config():
    if FLAGS.run_config is None:
        return
    with open(FLAGS.run_config) as f:
        config = json.load(f)
    for key in RUN_CONFIG_KEYS:
        if key in config and config[key] is not None and not FLAGS[key].present:
            FLAGS[key].value = config[key]


def load_params(model, num_channels, checkpoint_path):
    """Restores only the model parameters of a main.py checkpoint."""
    C = num_channels
    clip = jax.ShapeDtypeStruct((1, 4, FLAGS.clip_size, FLAGS.clip_size, C), jnp.float32)
    abstract = jax.eval_shape(
        lambda src, tgt: model.init(
            jax.random.PRNGKey(0), src, tgt, jnp.arange(C)[None], jnp.zeros((1, 4), jnp.int32)
        )["params"],
        clip,
        clip,
    )
    sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    abstract = jax.tree.map(
        lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sharding), abstract
    )
    target = {"params": abstract}
    state = ocp.Checkpointer(ocp.PyTreeCheckpointHandler()).restore(
        os.path.abspath(checkpoint_path),
        args=ocp.args.PyTreeRestore(
            item=target,
            restore_args=ocp.checkpoint_utils.construct_restore_args(target),
            partial_restore=True,
        ),
    )
    return state["params"]


def get_features(model, params, reader, bank, channel_names, frames_list, views, feats):
    path = os.path.join(FLAGS.out_dir, "features.npz")
    needed = [feature_key(f, v, feat) for f in frames_list for v in views for feat in feats]
    if FLAGS.reuse_features and os.path.exists(path):
        try:
            features, computed = load_features(path, bank)
            if set(needed) <= computed:
                print(f"Reusing features from {path}")
                return features
        except ValueError as e:
            print(f"Not reusing {path}: {e}")

    num_batches = sum(
        -(-n // FLAGS.batch_size) for n in bank.groupby("video", sort=False).size()
    )
    features = extract_bank_features(
        model,
        params,
        reader,
        bank,
        channel_names,
        frames_list=frames_list,
        views=views,
        features=feats,
        batch_size=FLAGS.batch_size,
        progress=lambda it: tqdm(it, total=num_batches, desc="Encoding bank"),
    )
    save_features(path, features, bank, computed=needed)
    return features


def fold_of_rows(folds, n):
    fold_index = np.full(n, -1)
    for i, fold in enumerate(folds):
        fold_index[fold["test_idx"]] = i
    return fold_index


def draw_attributions(model, params, reader, bank, features, fold_models, channel_names):
    frames = FLAGS.attribution_frames
    jobs = {}  # feat -> [(task, row position)]
    for task in FLAGS.attribution_tasks:
        if task not in CLASS_TASKS or task == "experiment":
            print(f"No attribution maps for task {task}")
            continue
        y, _ = task_labels(bank, task)
        for feat in feature_names(channel_names, FLAGS.attribution_features):
            if (task, feat, frames) not in fold_models:
                print(f"No attribution maps for {task} / {feat} / {frames} frames")
                continue
            # Only clips that have the feature (for a channel: whose video has the channel).
            has_feature = np.isfinite(features[feature_key(frames, "clip", feat)]).all(axis=1)
            chosen = (
                bank[has_feature]
                .assign(_y=y[has_feature])
                .drop_duplicates("video")
                .groupby("_y", sort=True)
                .head(FLAGS.attribution_clips_per_class)
            )
            jobs.setdefault(feat, []).extend((task, i) for i in chosen.index)
    if not jobs:
        return

    out_dir = os.path.join(FLAGS.out_dir, "attribution")
    os.makedirs(out_dir, exist_ok=True)
    encode = make_encode_fn(model)
    maps = {}
    for feat, feat_jobs in jobs.items():
        positions = sorted({i for _, i in feat_jobs})
        sub = bank.loc[positions].reset_index(drop=True)
        cache = {}
        for batch in reader.iter_batches(sub, (frames,), ("clip",), batch_size=FLAGS.batch_size):
            clips = batch["clips"][(frames, "clip")]
            n = len(clips)
            channel_inds = feature_channel_inds(
                feat, batch["channel_inds"], batch["num_present"], channel_names
            )
            # Same padded batch size as the feature extraction (bf16 results depend on the shape).
            tokens = encode(
                params,
                pad_batch(clips, FLAGS.batch_size),
                pad_batch(channel_inds, FLAGS.batch_size),
            )
            tokens = np.asarray(tokens[:n], np.float32)
            for k, i in enumerate(batch["index"]):
                cache[positions[i]] = (clips[k], tokens[k], channel_inds[k])

        for task, i in feat_jobs:
            folds, classes = fold_models[(task, feat, frames)]
            fold = folds[fold_of_rows(folds, len(bank))[i]]
            y, _ = task_labels(bank, task)
            clip, tokens, channel_inds = cache[i]
            s = token_contributions(tokens, fold["params"])

            # The decomposition must give back the probe's logits on the same tokens, pooled.
            pooled = tokens.reshape(-1, tokens.shape[-1]).mean(axis=0, keepdims=True)
            expected = np.asarray(probe_logits(pooled, *fold["params"]))[0]
            recombined = s.mean(axis=(0, 1, 2, 3)) + fold["params"][1]
            if not np.allclose(recombined, expected, rtol=1e-3, atol=1e-3):
                print(f"Warning: attribution of clip {bank.loc[i, 'clip_id']} does not add up "
                      f"({recombined} vs {expected})")

            k = int(y[i])
            contrast = class_contrast(s, k)
            pred = classes[int(np.argmax(expected))]
            clip_id = bank.loc[i, "clip_id"]
            title = (f"{task} / {feat} / fold {fold['name']}\nclip {clip_id}: "
                     f"true {classes[k]}, predicted {pred}")
            plot_attribution(
                clip, contrast, channel_inds, channel_names, title,
                os.path.join(out_dir, f"{task}_{feat}_{clip_id}.png"),
            )
            maps[f"{task}/{feat}/{clip_id}"] = contrast.astype(np.float32)

    np.savez(os.path.join(out_dir, "contrast_maps.npz"), **maps)
    print(f"Wrote {len(maps)} attribution maps to {out_dir}")


def main(_):
    apply_run_config()
    if FLAGS.dataset_path is None:
        raise ValueError("--dataset_path is required (directly or via --run_config)")
    if not FLAGS.baseline_model and FLAGS.checkpoint_path is None:
        raise ValueError("Give --checkpoint_path or --baseline_model")

    os.makedirs(FLAGS.out_dir, exist_ok=True)
    with open(os.path.join(FLAGS.out_dir, "eval_config.json"), "w") as f:
        json.dump(FLAGS.flag_values_dict(), f, indent=4, default=str)

    channel_names = FLAGS.channel_names.split()
    frames_list = tuple(int(f) for f in FLAGS.frames)
    feats = tuple(feature_names(channel_names, FLAGS.features))
    tasks = tuple(FLAGS.tasks)
    lambdas = tuple(float(lam) for lam in FLAGS.lambdas)
    unknown = set(tasks) - set(TASKS)
    if unknown:
        raise ValueError(f"Unknown tasks: {unknown}")
    if FLAGS.attribution_frames not in frames_list:
        print(f"Attribution frames {FLAGS.attribution_frames} not among --frames: no maps")

    max_clips = None if FLAGS.max_clips_per_video < 0 else FLAGS.max_clips_per_video
    bank = load_bank(FLAGS.eval_bank, max_clips_per_video=max_clips)
    check_bank_compatible(FLAGS.eval_bank, FLAGS.dataset_path, FLAGS.clip_size, FLAGS.acq_freq)
    print(f"{len(bank)} clips, {bank['video'].nunique()} videos, {bank['experiment'].nunique()} experiments")

    transform_pipeline = TransformPipeline(
        transform_names_list=FLAGS.transforms.split(),
        arcsinh_cofactor=FLAGS.arcsinh_cofactor,
        butterworth_cutoff=FLAGS.butterworth_cutoff,
        butterworth_order=FLAGS.butterworth_order,
        per_frame_butterworth=FLAGS.per_frame_butterworth,
        channel_names_list=channel_names,
    )
    transform_pipeline.check_experiments(bank["experiment"])
    reader = BankClipReader(
        zarr_path=FLAGS.dataset_path,
        clip_size=FLAGS.clip_size,
        acq_freq=FLAGS.acq_freq,
        channel_names_list=channel_names,
        transform_pipeline=transform_pipeline,
        num_threads=FLAGS.num_threads,
    )

    if FLAGS.baseline_model:
        model, params = ChannelStatsBaseline(num_channels=len(channel_names)), {}
    else:
        model = get_rvm(
            num_channels=len(channel_names),
            src_masking_ratio=FLAGS.src_masking_ratio,
            tgt_masking_ratio=FLAGS.tgt_masking_ratio,
            variant=FLAGS.rvm_variant,
        )
        params = load_params(model, len(channel_names), FLAGS.checkpoint_path)

    features = get_features(
        model, params, reader, bank, channel_names, frames_list, views_for_tasks(tasks), feats
    )

    results, fold_rows, fold_models = evaluate_bank_probes(
        features,
        bank,
        tasks,
        feats,
        frames_list,
        scheme=FLAGS.cv,
        n_folds=FLAGS.n_folds,
        lambdas=lambdas,
        inner_folds=FLAGS.inner_folds,
        maxiter=FLAGS.maxiter,
        probes=tuple(FLAGS.probes),
        knn_k=FLAGS.knn_k,
        knn_temperature=FLAGS.knn_temperature,
        keep_folds=True,
    )
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(FLAGS.out_dir, "results.csv"), index=False)
    pd.DataFrame(fold_rows).to_csv(os.path.join(FLAGS.out_dir, "folds.csv"), index=False)

    if FLAGS.attribution_frames in frames_list:
        draw_attributions(model, params, reader, bank, features, fold_models, channel_names)

    if FLAGS.wandb:
        import wandb

        wandb.init(project="Spaciotemporal Signaling", group=FLAGS.run_group,
                   name=os.path.basename(os.path.normpath(FLAGS.out_dir)),
                   config=FLAGS.flag_values_dict())
        wandb.log({"downstream_results": wandb.Table(dataframe=results_df)})
        wandb.finish()

    print(f"Results written to {FLAGS.out_dir}")


if __name__ == "__main__":
    app.run(main)
