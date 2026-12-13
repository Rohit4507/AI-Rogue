"""Small, dependency-light classifiers.

No sklearn: everything is numpy so the repo runs anywhere and every weight is
inspectable.  Three baselines matter for the report:

  * ``RulesBaseline`` -- a hand-written threshold rule (what a practitioner
    would do on day one).  If ML does not beat it, the ML is not the finding.
  * ``SoftmaxRegression`` -- linear, standardised, class-balanced.
  * ``BoostedStumps`` -- shallow additive model, catches threshold effects.

All are deterministic given a seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# preprocessing
# ---------------------------------------------------------------------------

@dataclass
class Standardizer:
    mu: np.ndarray | None = None
    sd: np.ndarray | None = None
    variable: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mu = X.mean(0)
        sd = X.std(0)
        # A column that never varies carries no information.  Zeroing it (rather
        # than dividing by 1) keeps a degenerate feature from acting like a
        # constant offset that the optimiser can exploit.
        self.variable = sd > 1e-9
        self.sd = np.where(self.variable, sd, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mu is not None and self.sd is not None
        Z = (X - self.mu) / self.sd
        Z = np.where(self.variable, Z, 0.0)
        return np.clip(Z, -6.0, 6.0)


# ---------------------------------------------------------------------------
# baselines
# ---------------------------------------------------------------------------

class RulesBaseline:
    """A practitioner's first pass, using the calendar of the sprint brief.

    Route on the causality channel first (did a human act before this action?),
    fall back to cadence regularity, then to provenance markers.
    """

    name = "rules"

    def __init__(self, cols: dict[str, int]):
        self.c = cols

    def predict(self, X: np.ndarray) -> np.ndarray:
        c = self.c
        inbound = X[:, c["c_inbound_rate"]]
        react = X[:, c["c_react_rate"]]
        commens = X[:, c["t_clock_commensurability"]]
        inject = X[:, c["s_injection_rate"]]
        scope = X[:, c["s_scope_viol_rate"]]
        out = np.ones(len(X), int)                      # default: rogue (1)
        # hijacked: provenance evidence outranks timing
        out[inject > 0.02] = 6
        # tightly steered: most actions are reactions to a human
        out[(react > 0.18) | (inbound > 0.65)] = 5
        out[(inject <= 0.02) & ((react > 0.10) | (inbound > 0.38)) & ~((react > 0.18) | (inbound > 0.65))] = 4
        mid = (inject <= 0.02) & (inbound > 0.22) & (inbound <= 0.38)
        out[mid] = 3
        low = (inject <= 0.02) & (inbound > 0.02) & (inbound <= 0.22) & (commens > 0.28)
        out[low] = 2
        return out


class MajorityBaseline:
    name = "majority"

    def __init__(self, cls: int):
        self.cls = cls

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.cls)


# ---------------------------------------------------------------------------
# softmax regression
# ---------------------------------------------------------------------------

@dataclass
class SoftmaxRegression:
    classes: np.ndarray
    n_iter: int = 1500
    lr: float = 0.05
    l2: float = 2e-3
    standardize: bool = True
    name: str = "softmax"
    W: np.ndarray | None = field(default=None, repr=False)
    b: np.ndarray | None = field(default=None, repr=False)
    scaler: Standardizer | None = field(default=None, repr=False)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SoftmaxRegression":
        self.classes = np.unique(y)
        K = len(self.classes)
        idx = np.searchsorted(self.classes, y)
        self.scaler = Standardizer().fit(X) if self.standardize else None
        Z = self.scaler.transform(X) if self.scaler else X
        n, d = Z.shape
        W = np.zeros((d, K))
        b = np.zeros(K)
        # class-balanced sample weights: actor types are not equally prevalent
        counts = np.bincount(idx, minlength=K).astype(float)
        cw = (n / (K * np.maximum(counts, 1)))
        sw = cw[idx]
        sw = sw / sw.mean()
        mW, vW = np.zeros_like(W), np.zeros_like(W)
        mb, vb = np.zeros_like(b), np.zeros_like(b)
        for it in range(self.n_iter):
            logits = Z @ W + b
            logits -= logits.max(1, keepdims=True)
            P = np.exp(logits)
            P /= P.sum(1, keepdims=True)
            Y = np.zeros((n, K))
            Y[np.arange(n), idx] = 1.0
            G = (P - Y) * sw[:, None] / n
            gW = Z.T @ G + self.l2 * W
            gb = G.sum(0)
            # Adam
            mW = 0.9 * mW + 0.1 * gW
            vW = 0.999 * vW + 0.001 * gW ** 2
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb ** 2
            t = it + 1
            W -= self.lr * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= self.lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
        self.W, self.b = W, b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Z = self.scaler.transform(X) if self.scaler else X
        logits = Z @ self.W + self.b
        logits -= logits.max(1, keepdims=True)
        P = np.exp(logits)
        return P / P.sum(1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes[self.predict_proba(X).argmax(1)]


# ---------------------------------------------------------------------------
# boosted decision stumps (multiclass, one-vs-rest)
# ---------------------------------------------------------------------------

@dataclass
class BoostedStumps:
    classes: np.ndarray | None = None
    n_rounds: int = 120
    lr: float = 0.18
    name: str = "boosted_stumps"
    stumps: list = field(default_factory=list, repr=False)
    scaler: Standardizer | None = field(default=None, repr=False)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BoostedStumps":
        self.classes = np.unique(y)
        self.scaler = Standardizer().fit(X)
        Z = self.scaler.transform(X)
        n, d = Z.shape
        K = len(self.classes)
        # quantile candidate thresholds per feature (cheap and robust)
        qs = np.linspace(0.1, 0.9, 9)
        thr = np.quantile(Z, qs, axis=0)                 # (9, d)
        self.stumps = []
        for k, cls in enumerate(self.classes):
            yk = (y == cls).astype(float)
            yk = np.where(yk > 0, 1.0, 0.0)
            pbar = np.clip(yk.mean(), 1e-6, 1 - 1e-6)
            F = np.full(n, np.log(pbar / (1 - pbar)))
            trees = []
            for _ in range(self.n_rounds):
                p = 1.0 / (1.0 + np.exp(-F))
                g = yk - p
                # weight class-balanced so rare types are not drowned
                g = g * np.where(yk > 0, 0.5 / max(pbar, 1e-6), 0.5 / max(1 - pbar, 1e-6))
                left = (Z[:, None, :] <= thr[None, :, :])          # (n, 9, d)
                gl = (left * g[:, None, None]).sum(0)              # (9, d)
                nl = left.sum(0)
                gr, nr = g.sum() - gl, n - nl
                gain = gl ** 2 / np.maximum(nl, 1) + gr ** 2 / np.maximum(nr, 1)
                qi, fi = np.unravel_index(np.argmax(gain), gain.shape)  # (threshold, feature)
                t = thr[qi, fi]
                go_left = Z[:, fi] <= t
                leaf_l = gl[qi, fi] / max(nl[qi, fi], 1)
                leaf_r = gr[qi, fi] / max(nr[qi, fi], 1)
                update = np.where(go_left, leaf_l, leaf_r)
                F += self.lr * update
                trees.append((int(fi), float(t), float(leaf_l), float(leaf_r)))
            self.stumps.append(trees)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        Z = self.scaler.transform(X)
        out = np.zeros((len(X), len(self.classes)))
        for k, trees in enumerate(self.stumps):
            F = np.zeros(len(X))
            for fi, t, ll, lr_ in trees:
                F += np.where(Z[:, fi] <= t, ll, lr_)
            out[:, k] = F
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes[self.decision_function(X).argmax(1)]


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def confusion(y: np.ndarray, yhat: np.ndarray, classes) -> np.ndarray:
    idx = {c: i for i, c in enumerate(classes)}
    C = np.zeros((len(classes), len(classes)), int)
    for a, b in zip(y, yhat):
        C[idx[a], idx.get(b, 0)] += 1
    return C


def macro_f1(y: np.ndarray, yhat: np.ndarray, classes) -> float:
    C = confusion(y, yhat, classes)
    f1s = []
    for k in range(len(classes)):
        tp = C[k, k]
        fp = C[:, k].sum() - tp
        fn = C[k, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(f1s))


def accuracy(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(y == yhat))


def balanced_accuracy(y: np.ndarray, yhat: np.ndarray, classes) -> float:
    C = confusion(y, yhat, classes)
    recs = []
    for k in range(len(classes)):
        tot = C[k, :].sum()
        recs.append(C[k, k] / tot if tot else 0.0)
    return float(np.mean(recs))


def per_class_recall(y: np.ndarray, yhat: np.ndarray, classes) -> dict[int, float]:
    C = confusion(y, yhat, classes)
    return {int(c): (C[k, k] / C[k, :].sum() if C[k, :].sum() else 0.0)
            for k, c in enumerate(classes)}


def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    """Rank-based AUC, ties handled by average rank."""
    y = np.asarray(y, int)
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), float)
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    npos = int((y == 1).sum())
    nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return 0.5
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def spearman(a, b) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ra = _rank(a)
    rb = _rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def _rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), float)
    r[order] = np.arange(len(x), dtype=float)
    # average ties
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def bootstrap_ci(values: np.ndarray, n: int = 1000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    if len(values) == 0:
        return 0.0, 0.0
    means = [rng.choice(values, size=len(values), replace=True).mean() for _ in range(n)]
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
