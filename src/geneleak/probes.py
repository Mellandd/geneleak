"""Probes on frozen embeddings: simple supervised readouts of what an embedding encodes.

Every probe scores many GO terms at once, out of fold: genes are split into folds shared by all
terms, and a gene is only scored by a probe trained without it.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler

ALPHAS = np.logspace(-1, 4, 11)
LOGISTIC_L2 = 1e-3
KNN_K = 50


def reduce(X: np.ndarray, n_components: int = 256, seed: int = 0) -> np.ndarray:
    """Standardise and project to at most `n_components` PCs (unsupervised, label-free)."""
    X = StandardScaler().fit_transform(X)
    k = min(n_components, X.shape[1], X.shape[0] - 1)
    if k < X.shape[1]:
        X = PCA(n_components=k, random_state=seed, svd_solver="randomized").fit_transform(X)
    return X / np.sqrt(k)


def folds(n: int, groups: np.ndarray | None = None, n_folds: int = 5, seed: int = 0) -> list:
    """Gene folds shared by every target; with `groups`, a group never spans two folds."""
    if groups is None:
        return list(KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(np.arange(n)))
    # Shuffle group labels so GroupKFold's size balancing does not follow gene order.
    rng = np.random.default_rng(seed)
    _, inverse = np.unique(groups, return_inverse=True)
    shuffled = rng.permutation(inverse.max() + 1)[inverse]
    return list(GroupKFold(n_splits=n_folds).split(np.arange(n), groups=shuffled))


def ridge(X_train, Y_train, X_test):
    """Linear least squares; the penalty is chosen per term by leave-one-out."""
    model = RidgeCV(alphas=ALPHAS, alpha_per_target=True)
    return model.fit(X_train, Y_train).predict(X_test)


def logistic(X_train, Y_train, X_test, l2: float = LOGISTIC_L2):
    """L2 logistic regression with balanced class weights, all terms fitted jointly.

    The objective is a sum of independent per-term losses, so one L-BFGS run over the stacked
    weights gives the same solution as one fit per term.
    """
    n, d = X_train.shape
    t = Y_train.shape[1]
    Xb = np.hstack([X_train, np.ones((n, 1))])
    n_pos = Y_train.sum(axis=0)
    weights = np.where(Y_train > 0, 0.5 / np.maximum(n_pos, 1), 0.5 / np.maximum(n - n_pos, 1))

    def loss_grad(w):
        W = w.reshape(d + 1, t)
        Z = Xb @ W
        data = (weights * (np.logaddexp(0, Z) - Y_train * Z)).sum()
        loss = data + 0.5 * l2 * (W[:-1] ** 2).sum()
        G = Xb.T @ (weights * (expit(Z) - Y_train))
        G[:-1] += l2 * W[:-1]
        return loss, G.ravel()

    w0 = np.zeros((d + 1) * t)
    res = minimize(loss_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
    W = res.x.reshape(d + 1, t)
    return np.hstack([X_test, np.ones((len(X_test), 1))]) @ W


def knn(X_train, Y_train, X_test, k: int = KNN_K):
    """Similarity-weighted share of positives among the k nearest training genes (cosine)."""
    A = X_train / np.linalg.norm(X_train, axis=1, keepdims=True).clip(1e-12)
    B = X_test / np.linalg.norm(X_test, axis=1, keepdims=True).clip(1e-12)
    S = B @ A.T
    k_eff = min(k, len(X_train))
    nearest = np.argpartition(-S, k_eff - 1, axis=1)[:, :k_eff]
    sims = np.take_along_axis(S, nearest, axis=1).clip(0)
    labels = Y_train[nearest]  # test x k x terms
    return (sims[:, :, None] * labels).sum(axis=1) / (sims.sum(axis=1, keepdims=True) + 1e-12)


PROBES = {"ridge": ridge, "logistic": logistic, "knn": knn}


def out_of_fold_scores(
    X: np.ndarray, Y: np.ndarray, splits: list | None = None, probe: str = "ridge"
) -> np.ndarray:
    """Out-of-fold scores for many binary targets (X: genes x features, Y: genes x terms)."""
    splits = splits if splits is not None else folds(len(X))
    fit_predict = PROBES[probe]
    scores = np.zeros(Y.shape, dtype=np.float32)
    for train, test in splits:
        scores[test] = fit_predict(X[train], Y[train].astype(np.float64), X[test])
    return scores
