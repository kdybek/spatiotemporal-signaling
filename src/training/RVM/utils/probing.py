"""Linear probes with grouped, nested cross-validation.

The probe is multinomial logistic regression with L2 penalty on standardized features:

    logits = ((x - mu) / sigma) @ W + b
    loss   = mean_i CE_i + lam / 2 * ||W||^2       (mean over the training samples)

(sklearn's C corresponds to 1 / (lam * n_train)). mu and sigma are the training-fold mean and
std. For the order tasks the probe is antisymmetric: no centering (sigma is the RMS) and no
intercept, so negating the input negates the logits.

Many fits (outer folds x inner folds x lambdas) are solved at once on the accelerator: a fold is
a 0/1 weight vector over all samples, and the solver is vmapped over (weights, lambda).
"""

import warnings
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedGroupKFold

DEFAULT_LAMBDAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)


# ---------------------------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------------------------


def probe_logits(X, W, b, mu, sigma):
    """Logits of a fitted probe; written so (X - mu) / sigma is never materialized."""
    W_scaled = W / sigma[:, None]
    return X @ W_scaled + (b - mu @ W_scaled)


def _loss(params, X, Y, weights, lam, mu, sigma, fit_intercept):
    W, b = params
    b = b if fit_intercept else jnp.zeros_like(b)
    logits = probe_logits(X, W, b, mu, sigma)
    ce = -(Y * jax.nn.log_softmax(logits)).sum(-1)
    return (weights * ce).sum() / weights.sum() + 0.5 * lam * (W**2).sum()


@partial(jax.jit, static_argnames=("fit_intercept", "center", "maxiter"))
def _solve(X, Y, weights, lams, fit_intercept, center, maxiter):
    """Fits one probe per row of weights / entry of lams.

    Args:
        X: (N, d). Y: (N, K) one-hot. weights: (P, N) training weights. lams: (P,).

    Returns:
        W (P, d, K), b (P, K), mu (P, d), sigma (P, d).
    """
    X2 = X * X  # Not batched, so computed once for all problems

    def solve_one(w, lam):
        n = w.sum()
        if center:
            mu = (w @ X) / n
            var = (w @ X2) / n - mu**2
        else:
            mu = jnp.zeros(X.shape[1], X.dtype)
            var = (w @ X2) / n
        sigma = jnp.sqrt(jnp.maximum(var, 0.0))
        sigma = jnp.where(sigma > 1e-6, sigma, 1.0)  # Constant features

        loss = partial(
            _loss, X=X, Y=Y, weights=w, lam=lam, mu=mu, sigma=sigma, fit_intercept=fit_intercept
        )
        params = (jnp.zeros((X.shape[1], Y.shape[1]), X.dtype), jnp.zeros(Y.shape[1], X.dtype))
        # Under vmap, a lax.cond whose branches close over X becomes a select that broadcasts X
        # to (problems, N, d). The default zoom line search and value_and_grad_from_state
        # both have one, so: backtracking line search and a plain value_and_grad.
        opt = optax.lbfgs(
            linesearch=optax.scale_by_backtracking_linesearch(max_backtracking_steps=20)
        )
        value_and_grad = jax.value_and_grad(loss)

        def step(carry, _):
            params, state = carry
            value, grad = value_and_grad(params)
            updates, state = opt.update(
                grad, state, params, value=value, grad=grad, value_fn=loss
            )
            return (optax.apply_updates(params, updates), state), None

        (params, _), _ = jax.lax.scan(step, (params, opt.init(params)), None, length=maxiter)
        W, b = params
        b = b if fit_intercept else jnp.zeros_like(b)
        return W, b, mu, sigma

    return jax.vmap(solve_one)(weights, lams)


class ProbeSolver:
    """Solves batches of probes on fixed data (X, y)."""

    def __init__(self, X, y, num_classes, fit_intercept=True, center=True, maxiter=100, chunk=16):
        self.X = jnp.asarray(X, jnp.float32)
        self.Y = jax.nn.one_hot(jnp.asarray(y), num_classes, dtype=jnp.float32)
        self.N = X.shape[0]
        self.fit_intercept = fit_intercept
        self.center = center
        self.maxiter = maxiter
        self.chunk = chunk

    def fit(self, train_indices, lams):
        """Fits one probe per (train index array, lambda). Returns a list of (W, b, mu, sigma)."""
        results = []
        for start in range(0, len(train_indices), self.chunk):
            idx_chunk = train_indices[start : start + self.chunk]
            lam_chunk = list(lams[start : start + self.chunk])
            P = len(idx_chunk)
            # Pad to a fixed chunk size so the solver compiles once.
            pad = self.chunk - P
            idx_chunk = list(idx_chunk) + [idx_chunk[-1]] * pad
            lam_chunk = lam_chunk + [lam_chunk[-1]] * pad

            weights = np.zeros((self.chunk, self.N), np.float32)
            for p, idx in enumerate(idx_chunk):
                weights[p, idx] = 1.0
            W, b, mu, sigma = _solve(
                self.X,
                self.Y,
                jnp.asarray(weights),
                jnp.asarray(lam_chunk, jnp.float32),
                fit_intercept=self.fit_intercept,
                center=self.center,
                maxiter=self.maxiter,
            )
            for p in range(P):
                results.append((W[p], b[p], mu[p], sigma[p]))
        return results

    def logits(self, params, indices):
        W, b, mu, sigma = params
        return np.asarray(probe_logits(self.X[indices], W, b, mu, sigma))


# ---------------------------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------------------------


def leave_one_group_out(groups):
    """[(train_idx, test_idx, held-out group name)] for every group."""
    groups = np.asarray(groups)
    return [
        (tr, te, str(groups[te[0]]))
        for tr, te in LeaveOneGroupOut().split(np.zeros(len(groups)), groups=groups)
    ]


def group_k_fold(groups, n_splits, y=None, seed=0):
    """[(train_idx, test_idx, fold name)]; stratified by y when given."""
    groups = np.asarray(groups)
    n_splits = min(n_splits, len(np.unique(groups)))
    if y is not None:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = splitter.split(np.zeros(len(groups)), y, groups=groups)
    else:
        splits = GroupKFold(n_splits=n_splits).split(np.zeros(len(groups)), groups=groups)
    return [(tr, te, f"fold{i}") for i, (tr, te) in enumerate(splits)]


def _inner_splits(train_idx, groups, n_splits):
    """Group k-fold within a training set, as global indices."""
    inner_groups = np.asarray(groups)[train_idx]
    n_splits = min(n_splits, len(np.unique(inner_groups)))
    if n_splits < 2:
        return []
    splitter = GroupKFold(n_splits=n_splits)
    return [
        (train_idx[itr], train_idx[ite])
        for itr, ite in splitter.split(np.zeros(len(train_idx)), groups=inner_groups)
    ]


# ---------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------


def _log_softmax(logits):
    logits = logits - logits.max(-1, keepdims=True)
    return logits - np.log(np.exp(logits).sum(-1, keepdims=True))


def classification_metrics(logits, y):
    log_probs = _log_softmax(logits)
    pred = log_probs.argmax(-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # y_pred may contain classes absent from y_true
        balanced = balanced_accuracy_score(y, pred)
        macro_f1 = f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0)
    return {
        "acc": float(np.mean(pred == y)),
        "bal_acc": float(balanced),
        "macro_f1": float(macro_f1),
        "log_loss": float(-np.mean(log_probs[np.arange(len(y)), y])),
        "n": int(len(y)),
    }


def video_level_metrics(logits, y, videos):
    """Averages per-clip log-probabilities within a video, then scores one prediction per video."""
    log_probs = _log_softmax(logits)
    videos = np.asarray(videos)
    unique_videos, inverse = np.unique(videos, return_inverse=True)
    summed = np.zeros((len(unique_videos), logits.shape[1]))
    np.add.at(summed, inverse, log_probs)
    video_y = np.zeros(len(unique_videos), dtype=int)
    video_y[inverse] = y
    pred = summed.argmax(-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        balanced = balanced_accuracy_score(video_y, pred)
    return {
        "video_acc": float(np.mean(pred == video_y)),
        "video_bal_acc": float(balanced),
        "n_videos": int(len(unique_videos)),
    }


# ---------------------------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------------------------


def cross_validate(
    X,
    y,
    num_classes,
    outer_splits,
    inner_groups=None,
    lambdas=DEFAULT_LAMBDAS,
    inner_folds=3,
    fit_intercept=True,
    center=True,
    maxiter=100,
    chunk=16,
):
    """Out-of-fold logits with lambda chosen by inner group CV (by mean inner log-loss).

    Inner validation clips whose class is absent from the inner training split are left out of
    the lambda selection: no probe can predict a class it was not trained on, and their huge
    log-loss would otherwise decide the choice. (Experiments carry different subsets of the
    classes, so grouped inner folds often hold out every example of a class.)

    Args:
        outer_splits: [(train_idx, test_idx, fold name)].
        inner_groups: Groups for the inner CV (needed when more than one lambda is given).

    Returns:
        oof_logits: (N, K), NaN for samples in no test fold.
        folds: [{"name", "lambda", "test_idx", "params", "inner_unseen_frac"}] for every outer
            fold; inner_unseen_frac is the fraction of inner validation clips left out of the
            selection because their class was not in inner training.
    """
    lambdas = list(lambdas)
    solver = ProbeSolver(X, y, num_classes, fit_intercept, center, maxiter, chunk)

    best = {}
    if len(lambdas) > 1:
        jobs = []  # (fold, lambda index, inner val idx restricted to seen classes)
        train_sets, job_lams = [], []
        n_val, n_unseen = np.zeros(len(outer_splits)), np.zeros(len(outer_splits))
        for f, (tr, _, _) in enumerate(outer_splits):
            for itr, ite in _inner_splits(tr, inner_groups, inner_folds):
                seen = np.isin(y[ite], np.unique(y[itr]))
                n_val[f] += len(ite)
                n_unseen[f] += (~seen).sum()
                if not seen.any():
                    continue
                for li, lam in enumerate(lambdas):
                    jobs.append((f, li, ite[seen]))
                    train_sets.append(itr)
                    job_lams.append(lam)
        unseen_frac = {f: n_unseen[f] / n_val[f] for f in range(len(outer_splits)) if n_val[f] > 0}

        if jobs:
            params = solver.fit(train_sets, job_lams)
            ce_sum = np.zeros((len(outer_splits), len(lambdas)))
            count = np.zeros((len(outer_splits), len(lambdas)))
            for (f, li, ite), p in zip(jobs, params):
                log_probs = _log_softmax(solver.logits(p, ite))
                ce_sum[f, li] += -log_probs[np.arange(len(ite)), y[ite]].sum()
                count[f, li] += len(ite)
            for f in range(len(outer_splits)):
                if count[f].sum() > 0:
                    best[f] = lambdas[int(np.argmin(ce_sum[f] / np.maximum(count[f], 1)))]
    else:
        unseen_frac = {}

    # Folds without an inner CV (e.g. too few groups) use the median lambda.
    fallback = lambdas[len(lambdas) // 2]
    fold_lams = [best.get(f, fallback) for f in range(len(outer_splits))]
    params = solver.fit([tr for tr, _, _ in outer_splits], fold_lams)

    oof_logits = np.full((len(y), num_classes), np.nan, np.float32)
    folds = []
    for f, ((tr, te, name), lam, p) in enumerate(zip(outer_splits, fold_lams, params)):
        oof_logits[te] = solver.logits(p, te)
        folds.append(
            {
                "name": name,
                "lambda": lam,
                "test_idx": te,
                "params": tuple(np.asarray(a) for a in p),
                "inner_unseen_frac": unseen_frac.get(f, np.nan),
            }
        )

    return oof_logits, folds


DEFAULT_KNN_K = 20
DEFAULT_KNN_TEMPERATURE = 0.07


@partial(jax.jit, static_argnames=("k", "num_classes"))
def _knn_log_probs(Z_train, y_train, train_mask, Z_test, k, num_classes, temperature):
    """Weighted kNN (cosine similarity, weights exp(sim / T)) over the rows in train_mask."""
    sims = Z_test @ Z_train.T
    sims = jnp.where(train_mask[None, :], sims, -jnp.inf)
    top, idx = jax.lax.top_k(sims, k)
    weights = jnp.exp((top - 1.0) / temperature)  # sim <= 1; the shift only rescales the votes
    rows = jnp.arange(Z_test.shape[0])[:, None]
    votes = jnp.zeros((Z_test.shape[0], num_classes), jnp.float32).at[rows, y_train[idx]].add(weights)
    probs = votes / jnp.maximum(votes.sum(-1, keepdims=True), 1e-30)
    return jnp.log(probs + 1e-6)


def knn_cross_validate(
    X,
    y,
    num_classes,
    outer_splits,
    k=DEFAULT_KNN_K,
    temperature=DEFAULT_KNN_TEMPERATURE,
    center=True,
    symmetric=False,
    chunk=1024,
):
    """Out-of-fold log-probabilities of a weighted kNN classifier (as the kNN evaluation of DINO).

    Features are standardized with the training fold's statistics (as for the linear probe) and
    L2-normalized. With symmetric=True (binary order tasks) every training sample is also added
    negated with the flipped label, so that negating the input swaps the prediction.

    Returns:
        oof_log_probs: (N, K), NaN for samples in no test fold.
        folds: [{"name", "test_idx"}] for every outer fold.
    """
    X = jnp.asarray(X, jnp.float32)
    y = np.asarray(y)
    N = X.shape[0]
    oof = np.full((N, num_classes), np.nan, np.float32)
    folds = []
    for tr, te, name in outer_splits:
        X_train = X[tr]
        if center:
            mu = X_train.mean(axis=0)
            sigma = X_train.std(axis=0)
        else:
            mu = jnp.zeros(X.shape[1], jnp.float32)
            sigma = jnp.sqrt((X_train**2).mean(axis=0))
        sigma = jnp.where(sigma > 1e-6, sigma, 1.0)
        Z = (X - mu) / sigma
        Z = Z / jnp.maximum(jnp.linalg.norm(Z, axis=1, keepdims=True), 1e-12)

        mask = np.zeros(N, bool)
        mask[tr] = True
        Z_train, y_train = Z, y
        if symmetric:
            Z_train = jnp.concatenate([Z, -Z])
            y_train = np.concatenate([y, 1 - y])
            mask = np.concatenate([mask, mask])
        y_train = jnp.asarray(y_train)
        mask = jnp.asarray(mask)

        for start in range(0, len(te), chunk):
            idx = te[start : start + chunk]
            padded = np.concatenate([idx, np.repeat(idx[-1:], chunk - len(idx))])
            log_probs = _knn_log_probs(
                Z_train, y_train, mask, Z[padded], min(k, len(tr)), num_classes, temperature
            )
            oof[idx] = np.asarray(log_probs[: len(idx)])
        folds.append({"name": name, "test_idx": te})

    return oof, folds


def summarize_cv(oof_logits, y, folds, videos=None):
    """Per-fold metrics, their mean / std, metrics on the pooled out-of-fold predictions and,
    when videos are given, video-level metrics."""
    fold_rows = []
    for fold in folds:
        te = fold["test_idx"]
        row = {
            "fold": fold["name"],
            "lambda": fold.get("lambda", np.nan),
            "inner_unseen_frac": fold.get("inner_unseen_frac", np.nan),
        }
        row.update(classification_metrics(oof_logits[te], y[te]))
        fold_rows.append(row)

    tested = np.concatenate([fold["test_idx"] for fold in folds])
    summary = {}
    for metric in ("acc", "bal_acc"):
        values = np.array([r[metric] for r in fold_rows])
        summary[f"fold_mean_{metric}"] = float(values.mean())
        summary[f"fold_std_{metric}"] = float(values.std())
    pooled = classification_metrics(oof_logits[tested], y[tested])
    summary.update({f"pooled_{k}": v for k, v in pooled.items()})
    if videos is not None:
        summary.update(video_level_metrics(oof_logits[tested], y[tested], np.asarray(videos)[tested]))
    lams = [fold["lambda"] for fold in folds if "lambda" in fold]
    summary["median_lambda"] = float(np.median(lams)) if lams else np.nan
    unseen = [f["inner_unseen_frac"] for f in folds if np.isfinite(f.get("inner_unseen_frac", np.nan))]
    summary["mean_inner_unseen_frac"] = float(np.mean(unseen)) if unseen else np.nan
    summary["n_folds"] = len(folds)

    return summary, fold_rows
