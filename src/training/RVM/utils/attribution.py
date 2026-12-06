"""Per-token attributions of linear probes on mean-pooled tokens.

A probe on mean-pooled tokens is linear in every token, so its logits split exactly into
per-token contributions:

    logits = mean_i s_i + b,        s_i = ((z_i - mu) / sigma) @ W

For multi-class probes, s_i[k] - mean_k' s_i[k'] is the token's evidence for class k against the
average class (softmax ignores what is added to every class).
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def token_contributions(tokens, params):
    """
    Args:
        tokens: (T, c, h, w, D) encoder tokens of one clip (c = 1 for a single-channel feature).
        params: (W (D, K), b (K,), mu (D,), sigma (D,)) of the probe.

    Returns:
        s: (T, c, h, w, K) token contributions; logits = s.mean((0, 1, 2, 3)) + b.
    """
    W, b, mu, sigma = (np.asarray(a, np.float64) for a in params)
    return (np.asarray(tokens, np.float64) - mu) @ (W / sigma[:, None])


def class_contrast(s, k):
    """Evidence for class k against the average class: (..., K) -> (...)."""
    if s.shape[-1] == 1:
        return s[..., 0]
    return s[..., k] - s.mean(axis=-1)


def plot_attribution(clip, contrast, channel_inds, channel_names, title, path):
    """Saves a frames x channels grid: each channel image with its token contrast overlaid.

    Args:
        clip: (T, H, W, C) model input.
        contrast: (T, c, h, w) per-token contrast for the class of interest.
        channel_inds: (c,) channel (index into channel_names) of every contrast slot.
    """
    T, c = contrast.shape[:2]
    H, W = clip.shape[1:3]
    h, w = contrast.shape[2:4]
    vmax = np.abs(contrast).max() + 1e-12

    fig, axes = plt.subplots(T, c, figsize=(3 * c, 3 * T), squeeze=False)
    for t in range(T):
        for j in range(c):
            ax = axes[t, j]
            ax.imshow(clip[t, :, :, channel_inds[j]], cmap="gray")
            heat = np.kron(contrast[t, j], np.ones((H // h, W // w)))
            im = ax.imshow(heat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, alpha=0.45)
            ax.set_xticks([])
            ax.set_yticks([])
            if t == 0:
                ax.set_title(channel_names[channel_inds[j]])
            if j == 0:
                ax.set_ylabel(f"frame {t}")
    fig.colorbar(im, ax=axes, shrink=0.6, label="evidence (logit contrast)")
    fig.suptitle(title)
    fig.savefig(path, dpi=80, bbox_inches="tight")
    plt.close(fig)
