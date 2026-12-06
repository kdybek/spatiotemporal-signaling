"""Downstream tasks on the evaluation bank, shared by main.py and downstream_eval.py.

Tasks:
    cell_type, treatment, cell_type_treatment: classify the clip's video label.
    experiment: classify the clip's experiment. A control for batch effects: if experiments are
        easy to tell apart, a probe can score on the other tasks by recognizing the experiment.
        It is cross-validated over videos (an experiment never seen in training cannot be
        predicted).
    order_same_loc / order_diff_loc: is the partner clip (same location / another location,
        frames from t2) later than the clip (frames from t1)? The probe is antisymmetric:
        logits = (z_partner - z_clip) @ W.

All other tasks are cross-validated over experiments: leave-one-experiment-out ("loeo") or
group k-fold ("kfold").

Features: "all" encodes the video's channels together; a channel name encodes that channel
alone. A channel feature exists only for clips whose video has the channel, so its probe is
cross-validated on those clips (and their experiments) only.

Probes: "linear" (L2 logistic regression, lambda chosen by inner CV) and "knn" (weighted cosine
kNN, nothing tuned). Both use the same outer splits.
"""

import numpy as np

from utils.eval_bank import extract_bank_features, feature_key, feature_names
from utils.probing import (
    DEFAULT_KNN_K,
    DEFAULT_KNN_TEMPERATURE,
    DEFAULT_LAMBDAS,
    cross_validate,
    knn_cross_validate,
    group_k_fold,
    leave_one_group_out,
    summarize_cv,
)

CLASS_TASKS = ("cell_type", "treatment", "cell_type_treatment", "experiment")
ORDER_TASKS = {"order_same_loc": "same_loc", "order_diff_loc": "diff_loc"}
TASKS = CLASS_TASKS + tuple(ORDER_TASKS)
PROBES = ("linear", "knn")


def views_for_tasks(tasks):
    views = ["clip"]
    for task in tasks:
        if task in ORDER_TASKS and ORDER_TASKS[task] not in views:
            views.append(ORDER_TASKS[task])
    return tuple(views)


def task_labels(bank, task):
    """Returns (integer labels, class names)."""
    if task in ORDER_TASKS:
        y = (bank["t2"].to_numpy() > bank["t1"].to_numpy()).astype(int)
        return y, ["partner_earlier", "partner_later"]

    if task == "cell_type_treatment":
        labels = (bank["cell_type"] + "_" + bank["treatment"]).to_numpy()
    elif task in CLASS_TASKS:
        labels = bank[task].to_numpy()
    else:
        raise ValueError(f"Unknown task: {task}")
    classes, y = np.unique(labels.astype(str), return_inverse=True)
    return y, list(classes)


def task_inputs(features, task, frames, feat):
    clip = features[feature_key(frames, "clip", feat)]
    if task in ORDER_TASKS:
        return features[feature_key(frames, ORDER_TASKS[task], feat)] - clip
    return clip


def task_splits(bank, task, scheme, n_folds, seed=0):
    """Returns (outer splits, inner CV groups)."""
    if task == "experiment":
        videos = bank["video"].to_numpy()
        y, _ = task_labels(bank, task)
        return group_k_fold(videos, n_folds, y=y, seed=seed), videos

    experiments = bank["experiment"].to_numpy()
    if scheme == "loeo":
        return leave_one_group_out(experiments), experiments
    if scheme == "kfold":
        return group_k_fold(experiments, n_folds), experiments
    raise ValueError(f"Unknown CV scheme: {scheme}")


def evaluate_bank_probes(
    features,
    bank,
    tasks,
    feats,
    frames_list,
    scheme="loeo",
    n_folds=5,
    lambdas=DEFAULT_LAMBDAS,
    inner_folds=3,
    maxiter=100,
    probes=PROBES,
    knn_k=DEFAULT_KNN_K,
    knn_temperature=DEFAULT_KNN_TEMPERATURE,
    keep_folds=False,
    log=print,
):
    """Cross-validates every probe for every (task, feature, frames).

    Returns:
        results: [summary dict per (task, feat, frames, probe)].
        fold_rows: [per-fold metrics].
        fold_models: {(task, feat, frames): (linear probe folds, class names)} if keep_folds.
    """
    unknown = set(probes) - set(PROBES)
    if unknown:
        raise ValueError(f"Unknown probes: {sorted(unknown)}")
    results, fold_rows, fold_models = [], [], {}
    for task in tasks:
        y_all, classes = task_labels(bank, task)
        full_splits = task_splits(bank, task, scheme, n_folds)
        is_order = task in ORDER_TASKS

        for frames in frames_list:
            for feat in feats:
                tag = {"task": task, "feat": feat, "frames": frames}
                try:
                    X = task_inputs(features, task, frames, feat)
                except KeyError:
                    log(f"{task:20s} {feat:12s} {frames}f  no clips have this feature")
                    continue

                # Clips whose video lacks the feature's channel have NaN features.
                rows = np.flatnonzero(np.isfinite(X).all(axis=1))
                if len(rows) == len(bank):
                    sub, splits, inner_groups = bank, *full_splits
                else:
                    sub = bank.iloc[rows].reset_index(drop=True)
                    if sub["experiment"].nunique() < 2:
                        log(f"{task:20s} {feat:12s} {frames}f  fewer than 2 experiments have this feature")
                        continue
                    splits, inner_groups = task_splits(sub, task, scheme, n_folds)
                X, y = X[rows], y_all[rows]

                videos = None if is_order else sub["video"].to_numpy()
                for probe in probes:
                    if probe == "linear":
                        oof_logits, folds = cross_validate(
                            X,
                            y,
                            len(classes),
                            splits,
                            inner_groups=inner_groups,
                            lambdas=lambdas,
                            inner_folds=inner_folds,
                            fit_intercept=not is_order,
                            center=not is_order,
                            maxiter=maxiter,
                        )
                    else:
                        oof_logits, folds = knn_cross_validate(
                            X,
                            y,
                            len(classes),
                            splits,
                            k=knn_k,
                            temperature=knn_temperature,
                            center=not is_order,
                            symmetric=is_order,
                        )
                    summary, fold_metrics = summarize_cv(oof_logits, y, folds, videos)
                    probe_tag = {**tag, "probe": probe}
                    results.append(
                        {**probe_tag, "num_classes": len(classes), "n_clips": len(rows),
                         "n_experiments": int(sub["experiment"].nunique()), **summary}
                    )
                    fold_rows.extend({**probe_tag, **row} for row in fold_metrics)
                    if keep_folds and probe == "linear":
                        for fold in folds:  # Test indices as row positions in the full bank
                            fold["test_idx"] = rows[fold["test_idx"]]
                        fold_models[(task, feat, frames)] = (folds, classes)
                    log(
                        f"{task:20s} {feat:12s} {frames}f {probe:6s}  "
                        f"bal_acc {summary['fold_mean_bal_acc']:.3f} ± {summary['fold_std_bal_acc']:.3f}  "
                        f"pooled acc {summary['pooled_acc']:.3f}  ({len(rows)} clips)"
                    )

    return results, fold_rows, fold_models


FAST_TASKS = ("cell_type", "treatment", "order_diff_loc")
FAST_FEATURES = ("all", "channels")
FAST_METRICS = ("fold_mean_bal_acc", "fold_std_bal_acc", "pooled_acc", "pooled_log_loss", "video_acc")


def fast_downstream_evaluation(
    model,
    params,
    reader,
    bank,
    channel_names_list,
    frames=4,
    lam=1e-4,
    n_folds=5,
    tasks=FAST_TASKS,
    feats=FAST_FEATURES,
    probes=PROBES,
    batch_size=32,
    prefix="downstream",
):
    """Cheap probing for use during training: one frame count, a fixed lambda (no inner CV) and
    group k-fold over experiments.

    Args:
        feats: "all", "channels" (one feature per channel) and / or channel names.

    Returns:
        metrics: {f"{prefix}/{task}/{feat}/{probe}/{metric}": value}.
        results: [summary dict per (task, feat, probe)].
    """
    feats = feature_names(channel_names_list, feats)
    features = extract_bank_features(
        model,
        params,
        reader,
        bank,
        channel_names_list,
        frames_list=(frames,),
        views=views_for_tasks(tasks),
        features=feats,
        batch_size=batch_size,
    )
    results, _, _ = evaluate_bank_probes(
        features,
        bank,
        tasks,
        feats,
        (frames,),
        scheme="kfold",
        n_folds=n_folds,
        lambdas=(lam,),
        probes=probes,
    )

    metrics = {}
    for row in results:
        for metric in FAST_METRICS:
            if metric in row:
                metrics[f"{prefix}/{row['task']}/{row['feat']}/{row['probe']}/{metric}"] = row[metric]
    return metrics, results
