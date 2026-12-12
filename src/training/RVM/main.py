import functools
import re
import numpy as np
from tqdm import tqdm
from absl import app, flags
import optax
import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp
import random
import os
import wandb
import json
import pandas as pd

from utils.model import get_rvm, get_optimizer
from utils.logging import get_exp_name, setup_wandb
from utils.dataloader import (
    create_train_val_datasets,
    TransformPipeline,
    prepare_rvm_src_tgt_pairs,
    batch_iterator,
)
from utils.evaluation import partial_evaluation
from utils.downstream import fast_downstream_evaluation
from utils.eval_bank import BankClipReader, check_bank_compatible, load_bank
from utils.loss import update_model

FLAGS = flags.FLAGS

flags.DEFINE_string("run_group", "Debug", "Run group.")
flags.DEFINE_integer("seed", 0, "Random seed.")

flags.DEFINE_integer("steps", 500_000, "Number of training steps.")
flags.DEFINE_integer("eval_steps", 250, "Number of steps for evaluation.")
flags.DEFINE_integer("eval_interval", 25_000, "Evaluation interval.")
flags.DEFINE_integer("save_interval", 50_000, "Saving interval.")

flags.DEFINE_integer("downstream_interval", 100_000, "Downstream (probing) evaluation interval.")
flags.DEFINE_string(
    "eval_bank",
    None,
    "Path to the evaluation bank CSV (see make_eval_bank.py). Without it, probing is skipped.",
)
flags.DEFINE_integer(
    "downstream_clips_per_video", 25, "Bank clips per video used for probing during training."
)
flags.DEFINE_integer("downstream_frames", 4, "Clip frames used for probing during training.")
flags.DEFINE_float("downstream_lambda", 1e-4, "L2 strength of the probes during training.")
flags.DEFINE_integer(
    "downstream_folds", 5, "Folds (grouped by experiment) for probing during training."
)
flags.DEFINE_list(
    "downstream_probes", ["linear", "knn"], "Probes used during training: linear and / or knn."
)
flags.DEFINE_list(
    "downstream_features",
    ["all", "channels"],
    "Features probed during training: 'all' (channels encoded together), 'channels' (each "
    "channel encoded alone) and / or channel names.",
)

flags.DEFINE_string("dataset_path", "toy_dataset.zarr", "Path to the train dataset.")
flags.DEFINE_list(
    "extra_train_datasets",
    [],
    "Comma-separated zarr datasets whose 'train' groups are added to the training set. Validation, "
    "reconstructions and the eval bank use only --dataset_path.",
)
flags.DEFINE_string("save_dir", "checkpoints", "Directory to save model checkpoints.")

flags.DEFINE_float("learning_rate", 1e-4, "Learning rate for the optimizer.")
flags.DEFINE_integer("batch_size", 4, "Batch size for training and evaluation.")
flags.DEFINE_integer(
    "grad_accumulation_steps",
    4,
    "Number of steps to accumulate gradients before updating the model.",
)
flags.DEFINE_integer("clip_size", 256, "Height and width of input images.")
flags.DEFINE_integer("clip_frames", 64, "Number of frames in each video clip.")
flags.DEFINE_float(
    "acq_freq", 15.0, "Acquisition frequency (in minutes) for sampling video clips."
)
flags.DEFINE_string(
    "channel_names",
    "Ch_H2B Ch_ERK-KTR Ch_AKT-KTR Ch_Geminin",
    "Space-separated list of channel names to use from the videos.",
)

flags.DEFINE_integer("src_frames", 4, "Number of source frames for reconstruction.")
flags.DEFINE_integer("tgt_frames", 4, "Number of target frames for reconstruction.")
flags.DEFINE_integer(
    "src_sample_prefix", 16, "Clip prefix length for source frames sampling."
)
flags.DEFINE_integer(
    "min_offset", 4, "Minimum offset between source and target frames."
)
flags.DEFINE_integer(
    "max_offset", 48, "Maximum offset between source and target frames."
)
flags.DEFINE_float(
    "src_masking_ratio", 0.0, "Ratio of source tokens to mask during training."
)
flags.DEFINE_float(
    "tgt_masking_ratio", 0.95, "Ratio of target tokens to mask during training."
)
flags.DEFINE_string("rvm_variant", "S", "Variant of the RVM to use.")
flags.DEFINE_boolean("var_scaled_loss", False, "Whether to use variance-scaled loss for training.")

flags.DEFINE_string(
    "transforms",
    "arcsinh butterworth percentile_norm",
    "Space-separated list of transforms to apply to the videos. Supported: percentile_norm, arcsinh, "
    "log1p, butterworth, global_norm, experiment_norm. global_norm / experiment_norm standardize each "
    "channel with the geminin_drugs dataset-wide / per-experiment stats in utils/normalization_stats.py, which were "
    "computed after 'arcsinh butterworth' (e.g. use 'arcsinh butterworth experiment_norm').",
)
flags.DEFINE_float("arcsinh_cofactor", 5.0, "Cofactor for arcsinh transform.")
flags.DEFINE_float(
    "butterworth_cutoff", 0.2, "Cutoff frequency for Butterworth low-pass filter."
)
flags.DEFINE_integer("butterworth_order", 2, "Order of Butterworth low-pass filter.")
flags.DEFINE_boolean(
    "per_frame_butterworth",
    True,
    "Whether to apply Butterworth filter independently to each frame (instead of across time).",
)

flags.DEFINE_string(
    "checkpoint_path", None, "Path to a checkpoint to load model parameters from."
)
flags.DEFINE_boolean("eval_only", False, "Whether to only run evaluation without training.")

flags.register_validator(
    "max_offset",
    lambda v: v < 64,
    message="max_offset must be < 64 (one_hot size of target_deltas in VideoSiamMAE)",
)


def set_seed(seed):
    # Python
    random.seed(seed)

    # NumPy. Note: batch_iterator's worker threads draw from this shared state in
    # nondeterministic order, so data sampling is not reproducible across runs.
    np.random.seed(seed)


def initialize_model(model, rng_key):
    num_channels = len(FLAGS.channel_names.split())
    dummy_src = jnp.ones(
        (1, FLAGS.src_frames, FLAGS.clip_size, FLAGS.clip_size, num_channels),
        dtype=jnp.float32,
    )
    dummy_tgt = jnp.ones(
        (1, FLAGS.tgt_frames, FLAGS.clip_size, FLAGS.clip_size, num_channels),
        dtype=jnp.float32,
    )
    dummy_channel_inds = jnp.arange(num_channels, dtype=jnp.int32)[None, :]
    dummy_deltas = jnp.zeros((1, FLAGS.tgt_frames), dtype=jnp.int32)

    params = model.init(
        rng_key, dummy_src, dummy_tgt, dummy_channel_inds, dummy_deltas
    )["params"]
    return params


def load_checkpoint(checkpointer, checkpoint_path, target):
    state = checkpointer.restore(
        os.path.abspath(checkpoint_path),
        args=ocp.args.PyTreeRestore(
            item=target,
            restore_args=ocp.checkpoint_utils.construct_restore_args(target),
        ),
    )
    return state["params"], state["opt_state"], int(state["step"])


def main(_):
    exp_name = get_exp_name(FLAGS.seed)
    setup_wandb(
        project="Spaciotemporal Signaling", group=FLAGS.run_group, name=exp_name
    )
    set_seed(FLAGS.seed)
    rng_key = jax.random.PRNGKey(FLAGS.seed)

    transform_pipeline = TransformPipeline(
        transform_names_list=FLAGS.transforms.split(),
        arcsinh_cofactor=FLAGS.arcsinh_cofactor,
        butterworth_cutoff=FLAGS.butterworth_cutoff,
        butterworth_order=FLAGS.butterworth_order,
        per_frame_butterworth=FLAGS.per_frame_butterworth,
        channel_names_list=FLAGS.channel_names.split(),
    )

    train_dataset, val_dataset = (
        create_train_val_datasets(
            zarr_path=FLAGS.dataset_path,
            clip_frames=FLAGS.clip_frames,
            clip_size=FLAGS.clip_size,
            acq_freq=FLAGS.acq_freq,
            channel_names_list=FLAGS.channel_names.split(),
            transform_pipeline=transform_pipeline,
            extra_train_zarr_paths=FLAGS.extra_train_datasets,
        )
    )

    if FLAGS.eval_bank is not None:
        check_bank_compatible(FLAGS.eval_bank, FLAGS.dataset_path, FLAGS.clip_size, FLAGS.acq_freq)
        bank = load_bank(FLAGS.eval_bank, max_clips_per_video=FLAGS.downstream_clips_per_video)
        transform_pipeline.check_experiments(bank["experiment"])
        bank_reader = BankClipReader(
            zarr_path=FLAGS.dataset_path,
            clip_size=FLAGS.clip_size,
            acq_freq=FLAGS.acq_freq,
            channel_names_list=FLAGS.channel_names.split(),
            transform_pipeline=transform_pipeline,
        )
        print(f"Probing on {len(bank)} bank clips from {bank['video'].nunique()} videos.")
    else:
        print("No --eval_bank given: downstream probing is skipped.")

    def run_downstream(params):
        if FLAGS.eval_bank is None:
            return {}, []
        return fast_downstream_evaluation(
            model,
            params,
            bank_reader,
            bank,
            channel_names_list=FLAGS.channel_names.split(),
            frames=FLAGS.downstream_frames,
            lam=FLAGS.downstream_lambda,
            n_folds=FLAGS.downstream_folds,
            feats=FLAGS.downstream_features,
            probes=FLAGS.downstream_probes,
            batch_size=FLAGS.batch_size,
        )

    os.makedirs(FLAGS.save_dir, exist_ok=True)
    flags_dict = FLAGS.flag_values_dict()

    with open(os.path.join(FLAGS.save_dir, "config.json"), "w") as f:
        json.dump(flags_dict, f, indent=4)

    model = get_rvm(
        num_channels=len(FLAGS.channel_names.split()),
        src_masking_ratio=FLAGS.src_masking_ratio,
        tgt_masking_ratio=FLAGS.tgt_masking_ratio,
        variant=FLAGS.rvm_variant,
    )

    optimizer = get_optimizer(
        base_lr=FLAGS.learning_rate,
        warmup_steps=int(0.05 * FLAGS.steps),
        total_steps=FLAGS.steps,
        grad_accumulation_steps=FLAGS.grad_accumulation_steps,
    )

    wandb.define_metric("fd_step")
    wandb.define_metric("*", step_metric="fd_step")

    checkpointer = ocp.Checkpointer(ocp.PyTreeCheckpointHandler())

    init_key, rng_key = jax.random.split(rng_key)
    params = initialize_model(model, init_key)
    opt_state = optimizer.init(params)
    step = 0
    if FLAGS.checkpoint_path is not None:
        params, opt_state, step = load_checkpoint(
            checkpointer,
            FLAGS.checkpoint_path,
            {"step": step, "params": params, "opt_state": opt_state},
        )

    later = [
        d for d in os.listdir(FLAGS.save_dir)
        if (m := re.fullmatch(r"checkpoint_(\d+)", d)) and int(m.group(1)) > step
    ]
    if later and not FLAGS.eval_only:
        raise ValueError(
            f"{FLAGS.save_dir} already has checkpoints past step {step}: "
            f"{sorted(later)}. Use a new --save_dir."
        )

    eval_key, rng_key = jax.random.split(rng_key)
    init_metrics = partial_evaluation(
        model,
        val_dataset,
        params,
        FLAGS.src_frames,
        FLAGS.tgt_frames,
        FLAGS.channel_names.split(),
        FLAGS.src_sample_prefix,
        FLAGS.min_offset,
        FLAGS.max_offset,
        FLAGS.batch_size,
        FLAGS.eval_steps,
        FLAGS.var_scaled_loss,
        eval_key,
    )
    downstream_metrics, results_csv = run_downstream(params)
    init_metrics.update(downstream_metrics)
    init_metrics.update({"fd_step": step})
    wandb.log(init_metrics)

    if FLAGS.eval_only:
        results_csv_path = os.path.join(FLAGS.save_dir, "downstream_results.csv")
        df = pd.DataFrame(results_csv)
        df.to_csv(results_csv_path, index=False)
        return

    step += 1

    @functools.partial(jax.jit, static_argnames=("var_scaled_loss",))
    def training_step(
        params,
        opt_state,
        sources,
        targets,
        channel_inds,
        target_deltas,
        var_scaled_loss,
        rng_key,
    ):
        return update_model(
            model,
            params,
            opt_state,
            optimizer,
            sources,
            targets,
            channel_inds,
            target_deltas,
            var_scaled_loss,
            rng_key,
        )

    measure_flops = True  # Set to True to measure FLOPs for the first training step

    while step <= FLAGS.steps:
        loader = batch_iterator(train_dataset, batch_size=FLAGS.batch_size)
        for clips, channel_inds, _ in tqdm(loader, desc="Training epoch"):
            metrics = {}

            src, tgt, offsets = prepare_rvm_src_tgt_pairs(
                clips,
                FLAGS.src_frames,
                FLAGS.tgt_frames,
                FLAGS.src_sample_prefix,
                FLAGS.min_offset,
                FLAGS.max_offset,
            )

            train_key, rng_key = jax.random.split(rng_key)
            params, opt_state, train_metrics = training_step(
                params,
                opt_state,
                src,
                tgt,
                channel_inds,
                offsets,
                FLAGS.var_scaled_loss,
                train_key,
            )
            metrics.update(train_metrics)

            if measure_flops:
                compiled = training_step.lower(
                    params,
                    opt_state,
                    src,
                    tgt,
                    channel_inds,
                    offsets,
                    FLAGS.var_scaled_loss,
                    train_key,
                ).compile()
                cost = compiled.cost_analysis()
                wandb.log({
                    "training_step_flops": cost["flops"],
                    "training_step_bytes_accessed": cost["bytes accessed"],
                    "training_step_transcendentals": cost["transcendentals"],
                })
                measure_flops = False  # Only measure FLOPs for the first training step

            if step % FLAGS.eval_interval == 0:
                eval_key, rng_key = jax.random.split(rng_key)
                eval_metrics = partial_evaluation(
                    model,
                    val_dataset,
                    params,
                    FLAGS.src_frames,
                    FLAGS.tgt_frames,
                    FLAGS.channel_names.split(),
                    FLAGS.src_sample_prefix,
                    FLAGS.min_offset,
                    FLAGS.max_offset,
                    FLAGS.batch_size,
                    FLAGS.eval_steps,
                    FLAGS.var_scaled_loss,
                    eval_key,
                )
                metrics.update(eval_metrics)

            if step % FLAGS.downstream_interval == 0:
                downstream_metrics, _ = run_downstream(params)
                metrics.update(downstream_metrics)

            if step % FLAGS.save_interval == 0:
                state = {
                    "step": step,
                    "params": params,
                    "opt_state": opt_state,
                }
                checkpointer.save(
                    os.path.abspath(os.path.join(FLAGS.save_dir, f"checkpoint_{step}")),
                    state,
                )

            metrics.update({"fd_step": step})
            wandb.log(metrics)

            step += 1
            if step > FLAGS.steps:
                break


if __name__ == "__main__":
    app.run(main)
