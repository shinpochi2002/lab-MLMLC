"""容量制約つき Balanced K-means（割当をハンガリー法で解く）と、再帰的トップダウン分割。

既存の category_word2vec.balanced_kmeans_clustering（容量 floor(n/k) を距離順に詰め、余りを
上限なしで最寄りへ入れる実装）とは別物。既存関数・既存階層は変更しない。

定義
- n 点を k クラスタに分ける。q, r = divmod(n, k)。サイズ q+1 のクラスタがちょうど r 個、
  サイズ q のクラスタが k-r 個（サイズ差は最大1、合計 n）。
- 割当ステップ: 各クラスタに q 個の必須スロットと（r>0 のとき）1 個の任意スロットを用意し、
  点×スロットのコスト（中心までの二乗ユークリッド距離。任意スロットには大きな定数 M を加える）
  の割当問題を scipy.optimize.linear_sum_assignment（ハンガリー法系の厳密解法）で解く。
  M は距離の総和の上界より大きいので、必須スロットはすべて埋まり、任意スロットはちょうど r 個使われる。
  したがって、この割当は上のサイズ制約のもとで二乗距離の和を最小にする。
- 更新ステップ: 中心 = 各クラスタの平均。ラベルが変わらなくなるまで反復（目的関数は単調非増加）。
- 初期化: k-means++（numpy.random.default_rng(seed)）。n_init 回試し、二乗距離和が最小のものを採る
  （同値なら試行番号の小さい方）。
- 入力順への非依存: カテゴリ名で並べ替えてから計算し、ラベルは「クラスタ内で名前が最小のカテゴリ」の
  名前順に 0,1,… と付け直す。

モジュールの import 時に I/O はしない。
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

__all__ = [
    "balanced_kmeans_hungarian",
    "balanced_kmeans_categories",
    "build_hierarchy_paths",
    "capacity_sizes",
]


def capacity_sizes(n: int, k: int) -> tuple[int, int]:
    """(floor(n/k), n mod k)。サイズ floor+1 のクラスタが n mod k 個になる。"""
    if k < 1 or n < k:
        raise ValueError(f"need 1 <= k <= n, got n={n}, k={k}")
    return divmod(n, k)


def _sq_dists(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    d = (x * x).sum(1)[:, None] - 2.0 * x @ centers.T + (centers * centers).sum(1)[None, :]
    return np.maximum(d, 0.0)


def _kmeanspp(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = x.shape[0]
    idx = [int(rng.integers(n))]
    for _ in range(1, k):
        d = _sq_dists(x, x[idx]).min(1)
        total = d.sum()
        p = np.full(n, 1.0 / n) if total <= 0 or not np.isfinite(total) else d / total
        idx.append(int(rng.choice(n, p=p)))
    return x[idx].copy()


def _assign(x: np.ndarray, centers: np.ndarray, q: int, r: int) -> np.ndarray:
    k = centers.shape[0]
    d = _sq_dists(x, centers)  # (n, k)
    mandatory = np.repeat(d, q, axis=1)  # 列 j*q..j*q+q-1 がクラスタ j
    owners = np.repeat(np.arange(k), q)
    if r:
        big = float(d.sum()) + 1.0  # 任意の割当の距離総和の上界より大きい
        cost = np.hstack([mandatory, d + big])
        owners = np.concatenate([owners, np.arange(k)])
    else:
        cost = mandatory
    rows, cols = linear_sum_assignment(cost)
    labels = np.empty(x.shape[0], dtype=int)
    labels[rows] = owners[cols]
    return labels


def _canonical(labels: np.ndarray, k: int) -> np.ndarray:
    """ラベルを「各クラスタの最小の行番号」の順に 0..k-1 へ付け直す。"""
    first = {}
    for i, lab in enumerate(labels):
        first.setdefault(int(lab), i)
    order = sorted(first, key=first.get)
    remap = {old: new for new, old in enumerate(order)}
    return np.array([remap[int(v)] for v in labels], dtype=int)


def balanced_kmeans_hungarian(
    vectors: np.ndarray,
    num_clusters: int,
    *,
    random_state: int = 42,
    n_init: int = 10,
    max_iter: int = 100,
) -> tuple[np.ndarray, float]:
    """行の順序どおりの点を k クラスタに分ける。返り値は (labels, 二乗距離和)。

    ラベルは最小の行番号の順に正規化する。行の並べ替えに依存しない結果が欲しいときは
    balanced_kmeans_categories を使う。
    """
    x = np.asarray(vectors, dtype=np.float64)
    n = x.shape[0]
    q, r = capacity_sizes(n, num_clusters)
    best = None
    for trial in range(n_init):
        rng = np.random.default_rng([random_state, trial])
        centers = _kmeanspp(x, num_clusters, rng)
        labels = None
        for _ in range(max_iter):
            new = _assign(x, centers, q, r)
            if labels is not None and np.array_equal(new, labels):
                break
            labels = new
            centers = np.stack([x[labels == j].mean(0) for j in range(num_clusters)])
        sse = float(sum(((x[labels == j] - centers[j]) ** 2).sum() for j in range(num_clusters)))
        if best is None or sse < best[1] - 1e-12:
            best = (labels, sse)
    labels = _canonical(best[0], num_clusters)
    sizes = np.bincount(labels, minlength=num_clusters)
    assert sizes.sum() == n and set(sizes.tolist()) <= {q, q + 1} and int((sizes == q + 1).sum()) == r
    return labels, best[1]


def balanced_kmeans_categories(
    names: Sequence[str],
    vectors: np.ndarray,
    num_clusters: int,
    **kwargs,
) -> dict[str, int]:
    """カテゴリ名 → クラスタ番号。名前順に並べてから計算するので入力順に依存しない。"""
    if len(set(names)) != len(names):
        raise ValueError("duplicate category names")
    order = sorted(range(len(names)), key=lambda i: names[i])
    x = np.asarray(vectors, dtype=np.float64)[order]
    labels, _ = balanced_kmeans_hungarian(x, num_clusters, **kwargs)
    return {names[i]: int(lab) for i, lab in zip(order, labels)}


def build_hierarchy_paths(
    names: Sequence[str],
    vectors: np.ndarray,
    branching: Sequence[int],
    **kwargs,
) -> dict[str, list[int]]:
    """再帰的トップダウン分割。branching=(k1, k2, …) の順に各ノードを分ける。

    返り値はカテゴリ名 → 経路（長さ len(branching)）。最下層のノードにカテゴリが入る
    （その下がカテゴリ層 = 第 L-1 層、さらに下が API 層）。各ノードで同じ random_state を使う。
    """
    vec = {nm: np.asarray(v, dtype=np.float64) for nm, v in zip(names, vectors)}
    paths: dict[str, list[int]] = {nm: [] for nm in names}

    def rec(members: list[str], depth: int) -> None:
        if depth == len(branching):
            return
        assign = balanced_kmeans_categories(members, np.stack([vec[m] for m in members]), branching[depth], **kwargs)
        for m in members:
            paths[m].append(assign[m])
        for child in range(branching[depth]):
            rec(sorted(m for m in members if assign[m] == child), depth + 1)

    rec(sorted(names), 0)
    return paths
