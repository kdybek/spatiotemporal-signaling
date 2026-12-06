from tqdm import tqdm
import jax
import jax.numpy as jnp
import numpy as np
import wandb
from sklearn.manifold import TSNE
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
from collections import defaultdict

from utils.dataloader import batch_iterator, prepare_rvm_src_tgt_pairs
from utils.loss import reconstruction_metrics

EVAL_SUBFOLDER = "evaluation"
RECONSTRUCTION_SUBFOLDER = "reconstruction"
DIM_RED_SUBFOLDER = "dimensionality_reduction"


def compute_outputs(
    model,
    test_dataset,
    params,
    src_frames,
    tgt_frames,
    src_sample_prefix,
    min_offset,
    max_offset,
    batch_size,
    eval_steps,
    var_scaled_loss,
    rng_key,
    max_vis_samples=8,
):
    @jax.jit
    def forward(sources, targets, channel_inds, target_deltas, rng):
        output = model.apply(
            {"params": params},
            sources,
            targets,
            channel_inds,
            target_deltas,
            rngs={"default": rng},
        )

        assert output["mask"].shape[-1] == channel_inds.shape[-1]

        output["reconstructed"] = jnp.take_along_axis(
            output["reconstructed"], channel_inds[:, None, None, None, :], axis=-1
        )
        output["targets"] = jnp.take_along_axis(
            targets, channel_inds[:, None, None, None, :], axis=-1
        )

        assert (
            output["reconstructed"].shape[-3] % output["mask"].shape[-3] == 0
        ), "Target height must be divisible by mask height"
        assert (
            output["reconstructed"].shape[-2] % output["mask"].shape[-2] == 0
        ), "Target width must be divisible by mask width"

        patch_scaling_factor_h = (
            output["reconstructed"].shape[-3] // output["mask"].shape[-3]
        )
        patch_scaling_factor_w = (
            output["reconstructed"].shape[-2] // output["mask"].shape[-2]
        )

        mask = output["mask"].repeat(patch_scaling_factor_h, axis=-3)
        mask = mask.repeat(patch_scaling_factor_w, axis=-2)

        output["mask"] = mask

        mse_loss, spearman_corr, pearson_corr = reconstruction_metrics(
            output["reconstructed"], output["targets"], mask, var_scaled_loss
        )
        output["metrics"] = {
            "loss": mse_loss,
            "spearman_correlation": spearman_corr,
            "pearson_correlation": pearson_corr,
        }

        return output

    # Only the first max_vis_samples samples are kept for visualization; metrics are
    # accumulated per batch (weighted by batch size) to avoid holding the whole eval set in memory.
    reconstruced = []
    masks = []
    targets = []
    channel_inds = []
    metric_sums = defaultdict(float)
    num_samples = 0
    step = 1
    while step <= eval_steps:
        loader = batch_iterator(test_dataset, batch_size=batch_size)
        for clips, channel_inds_, _ in tqdm(loader, desc="Evaluation"):
            src, tgt, offsets = prepare_rvm_src_tgt_pairs(
                clips, src_frames, tgt_frames, src_sample_prefix, min_offset, max_offset
            )

            eval_key, rng_key = jax.random.split(rng_key)
            output = forward(src, tgt, channel_inds_, offsets, rng=eval_key)

            n = clips.shape[0]
            for k, v in output["metrics"].items():
                metric_sums[k] += float(v) * n
            num_samples += n

            n_keep = max_vis_samples - len(reconstruced)
            if n_keep > 0:
                reconstruced.extend(np.array(output["reconstructed"][:n_keep]))
                masks.extend(np.array(output["mask"][:n_keep]))
                targets.extend(np.array(output["targets"][:n_keep]))
                channel_inds.extend(np.array(channel_inds_[:n_keep]))

            step += 1
            if step > eval_steps:
                break

    reconstruced = np.array(reconstruced)
    masks = np.array(masks)
    targets = np.array(targets)
    channel_inds = np.array(channel_inds)

    metrics = {
        f"{EVAL_SUBFOLDER}/{k}": v / max(num_samples, 1) for k, v in metric_sums.items()
    }

    return {
        "reconstructed": reconstruced,
        "masks": masks,
        "targets": targets,
        "channel_inds": channel_inds,
        "metrics": metrics,
    }


def visualize_reconstructions(
    reconstructed, targets, masks, channel_inds, channel_names, max_samples=8
):
    reconstructed = reconstructed[:max_samples]
    targets = targets[:max_samples]
    masks = masks[:max_samples]
    
    # Targets are only guaranteed to lie in [0, 1] with percentile_norm; other
    # transforms (arcsinh, log1p, global/experiment normalization, none) give arbitrary
    # ranges. Casting such values to uint8 wraps around (e.g. 1.7*255 -> 177) instead
    # of saturating, so rescale per sample/channel using the target's min/max, then clip.
    # Reduce over (T, H, W) -> shape (N, 1, 1, 1, C), shared by target and reconstruction.
    lo = np.min(targets, axis=(1, 2, 3), keepdims=True)
    hi = np.max(targets, axis=(1, 2, 3), keepdims=True)
    scale = np.maximum(hi - lo, 1e-8)

    targets = np.clip((targets - lo) / scale, 0, 1)
    reconstructed = np.clip((reconstructed - lo) / scale, 0, 1)
    masked_view = targets * (1 - masks) + 0.5 * masks
    combined = targets * (1 - masks) + reconstructed * masks

    masked_view = np.round(masked_view * 255).astype(np.uint8)
    combined = np.round(combined * 255).astype(np.uint8)
    target = np.round(targets * 255).astype(np.uint8)

    metrics = {}

    C = target.shape[-1]
    for c in range(C):
        for i in range(min(max_samples, target.shape[0])):
            channel_ind = channel_inds[i, c]
            metrics[
                f"{RECONSTRUCTION_SUBFOLDER}/{channel_names[channel_ind]}/image_set_{i}"
            ] = [
                wandb.Image(target[i, 0, ..., c], caption="Target"),
                wandb.Image(masked_view[i, 0, ..., c], caption="Masked View"),
                wandb.Image(combined[i, 0, ..., c], caption="Reconstructed"),
            ]

    return metrics


def visualize_features(features, labels):
    assert (
        len(labels) == features.shape[0]
    ), "Number of labels must match the number of feature vectors."

    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)

    if len(features) < 2:
        return {}

    tsne = TSNE(
        n_components=2,
        perplexity=min(30, len(features)),
    )
    tsne_features = tsne.fit_transform(features)

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(
        tsne_features[:, 0],
        tsne_features[:, 1],
        c=y,
        s=10,
    )

    ax.set_title("t-SNE Embeddings")

    return {f"{DIM_RED_SUBFOLDER}/tsne": wandb.Image(fig)}


def partial_evaluation(
    model,
    test_dataset,
    params,
    src_frames,
    tgt_frames,
    channel_names_list,
    src_sample_prefix,
    min_offset,
    max_offset,
    batch_size,
    eval_steps,
    var_scaled_loss,
    rng_key,
):
    outputs = compute_outputs(
        model,
        test_dataset,
        params,
        src_frames,
        tgt_frames,
        src_sample_prefix,
        min_offset,
        max_offset,
        batch_size,
        eval_steps,
        var_scaled_loss,
        rng_key,
    )

    reconstructed = outputs["reconstructed"]
    masks = outputs["masks"]
    targets = outputs["targets"]
    channel_inds = outputs["channel_inds"]

    metrics = {}
    metrics.update(outputs["metrics"])
    metrics.update(
        visualize_reconstructions(
            reconstructed=reconstructed,
            targets=targets,
            masks=masks,
            channel_inds=channel_inds,
            channel_names=channel_names_list,
        )
    )

    return metrics
