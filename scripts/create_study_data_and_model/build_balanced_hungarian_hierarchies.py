"""容量制約つき Balanced K-means（ハンガリー法）で論文Aの16構成のカテゴリ階層を生成する（正式版）。

- 既定の出力先: data/hierarchical_api_selection/hierarchy_balanced_hungarian_v1（既に存在すれば停止）
- 既存の階層・学習データ・results は読むだけ。学習はしない。
- 決定事項（2026-12-22 本人）: seed 42 固定。進行中の 5-fold CV（旧階層）とは別に扱う。
- 生成後、ファイルを 0444、ディレクトリを 0555 にする。

使い方: .venv/bin/python -I scripts/create_study_data_and_model/build_balanced_hungarian_hierarchies.py [--output-dir DIR]
検討の経緯・新旧比較: reports/balanced_kmeans_hungarian_v1/README.md
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_OUTPUT = ROOT / "data/hierarchical_api_selection/hierarchy_balanced_hungarian_v1"
GN = ROOT / "models/embeddings/GoogleNews-vectors-negative300.bin"
SEED = 42
N_INIT = 10
MAX_ITER = 100

# 論文Aの16構成: ID → (各層の分岐数, 旧階層ファイル)。旧ファイルはカテゴリ集合と分岐数の照合だけに使う。
CONFIGS = {
    1: ((4,), "results/hierarchy/output/by_pattern/4-43/category_hierarchy_4-43.json"),
    2: ((6,), "results/hierarchy/output/by_pattern/6-25/category_hierarchy_6-25.json"),
    3: ((8,), "results/hierarchy/output/by_pattern/8-19/category_hierarchy_8-19.json"),
    4: ((12,), "results/hierarchy/output/by_pattern/12_13/category_hierarchy_12_13.json"),
    5: ((15,), "results/hierarchy/output/by_pattern/15-10/category_hierarchy_15-10.json"),
    6: ((24,), "results/hierarchy/output/by_pattern/24-7/category_hierarchy_24-7.json"),
    7: ((33,), "results/hierarchy/output/by_pattern/33-4/category_hierarchy_33-4.json"),
    8: ((51,), "results/hierarchy/output/by_pattern/51-3/category_hierarchy_51-3.json"),
    9: ((4, 4), "results/hierarchy/output/by_pattern/4cluster/category_hierarchy_4_4_8.json"),
    10: ((8, 4), "results/hierarchy/output/by_pattern/8_4_4/category_hierarchy_8_4_4.json"),
    11: ((12, 2), "results/hierarchy/output/by_pattern/12_2_6/category_hierarchy_12_2_6.json"),
    12: ((12, 4), "results/hierarchy/output/by_pattern/12_4_3/category_hierarchy_12_4_3.json"),
    13: ((12, 6), "results/hierarchy/output/by_pattern/12_6_2/category_hierarchy_12_6_2.json"),
    14: ((16, 4), "results/hierarchy/output/by_pattern/16cluster/category_hierarchy_16_4_3.json"),
    15: ((8, 3, 2), "results/hierarchy/output/by_pattern/8_3_2_3/category_hierarchy_8_3_2_3.json"),
    16: ((12, 2, 2), "results/hierarchy/output/by_pattern/12_2_3_2/category_hierarchy_12_2_3_2.json"),
}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


BK_PATH = HERE / "balanced_kmeans_hungarian.py"
CHD_PATH = ROOT / "scripts/data_prep/create_hierarchical_testdata.py"
bk = _load("balanced_kmeans_hungarian", BK_PATH)
# 既存の階層 JSON 組み立て関数（import 時の副作用は sys.path 追加のみ）。旧階層と同じ形式にするため再利用する。
chd = _load("create_hierarchical_testdata", CHD_PATH)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(path: Path) -> str:
    p = path.resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)  # 試験出力（リポジトリ外）は絶対パス


def write_json(path: Path, obj) -> None:
    with open(path, "x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def old_paths(relpath: str) -> dict[str, tuple[int, ...]]:
    h = json.loads((ROOT / relpath).read_text(encoding="utf-8"))
    return {c: tuple(int(x) for x in p) for c, p in h["category_paths"].items()}


def branching_of(paths: dict[str, tuple[int, ...]]) -> tuple[int, ...]:
    depth = len(next(iter(paths.values())))
    ks = []
    for level in range(depth):
        children = defaultdict(set)
        for p in paths.values():
            children[p[:level]].add(p[level])
        counts = {len(v) for v in children.values()}
        if len(counts) != 1:
            raise ValueError(f"non-uniform branching at level {level}: {counts}")
        ks.append(counts.pop())
    return tuple(ks)


def category_list() -> list[str]:
    cats = None
    for cid, (br, relpath) in CONFIGS.items():
        p = old_paths(relpath)
        if branching_of(p) != br:
            raise ValueError(f"ID{cid}: declared branching {br} != old file {branching_of(p)}")
        if cats is None:
            cats = sorted(p)
        elif sorted(p) != cats:
            raise ValueError(f"ID{cid}: category set differs")
    return cats


def extract_vectors(cats: list[str]) -> tuple[np.ndarray, dict]:
    """category_word2vec.get_category_vectors と同じ作り方（'-' 区切りの語の平均、語がなければゼロ）。"""
    words = {w for c in cats for w in c.split("-")}
    kv = {}
    with open(GN, "rb") as f:
        n, dim = map(int, f.readline().split())
        for _ in range(n):
            w = bytearray()
            while True:
                ch = f.read(1)
                if ch == b" ":
                    break
                if ch != b"\n":
                    w += ch
            vec = f.read(4 * dim)
            word = w.decode("utf-8", errors="replace")
            if word in words and word not in kv:
                kv[word] = np.frombuffer(vec, dtype=np.float32).copy()
    vecs, zero = [], []
    for c in cats:
        ws = [kv[w] for w in c.split("-") if w in kv]
        if ws:
            vecs.append(np.mean(ws, axis=0))
        else:
            vecs.append(np.zeros(dim, dtype=np.float32))
            zero.append(c)
    meta = {"dim": dim, "zero_vector_categories": zero, "words_not_in_vocab": sorted(words - set(kv)),
            "rule": "mean of '-'-split GoogleNews word vectors (float32); zero vector if no word is in vocab"}
    return np.stack(vecs), meta


def save_hierarchy(out: Path, cid: int, branching: tuple[int, ...], paths: dict[str, list[int]]) -> list[Path]:
    name = f"id{cid:02d}_" + "_".join(map(str, branching))
    d = out / "hierarchies" / name
    (d / "cluster").mkdir(parents=True)
    written = []
    nodes = defaultdict(lambda: defaultdict(list))
    for c, p in sorted(paths.items()):
        for level in range(len(p)):
            nodes[tuple(p[:level])][str(p[level])].append(c)
    for prefix, clusters in nodes.items():
        token = "_".join([str(branching[0])] + [str(x) for x in prefix])
        f = d / "cluster" / f"category_balanced_hungarian_results_{token}ver.json"
        write_json(f, {"clusters": {k: clusters[k] for k in sorted(clusters, key=int)}})
        written.append(f)
    root, back = chd.build_category_paths(chd.load_cluster_maps(str(d / "cluster")))
    if back != {c: list(p) for c, p in paths.items()}:
        raise ValueError(f"round trip mismatch: {name}")
    ordered = dict(sorted(paths.items()))
    payload = {
        "cluster_dir": rel(d / "cluster"),
        "root_token": list(root),
        "num_categories": len(paths),
        "max_depth": len(branching),
        "labels_by_level": {f"level{l + 1}": sorted({p[l] for p in paths.values()}) for l in range(len(branching))},
        "layer_connections": chd.build_layer_connections(paths),
        "category_routes": chd.build_category_routes(paths),
        "category_paths": ordered,
        "tree": chd.build_tree_from_paths(ordered),
        "method": {"function": "balanced_kmeans_hungarian.build_hierarchy_paths", "branching": list(branching),
                   "random_state": SEED, "n_init": N_INIT, "distance": "squared euclidean"},
    }
    f = d / f"category_hierarchy_{name}.json"
    write_json(f, payload)
    written.append(f)
    return written


def check_sizes(paths: dict[str, list[int]], branching: tuple[int, ...]) -> None:
    for level in range(len(branching)):
        groups = defaultdict(lambda: defaultdict(int))
        for p in paths.values():
            groups[tuple(p[:level])][p[level]] += 1
        for prefix, cnt in groups.items():
            n, k = sum(cnt.values()), branching[level]
            if len(cnt) != k or not set(cnt.values()) <= {n // k, -(-n // k)}:
                raise ValueError(f"size constraint violated at {prefix}: {dict(cnt)}")


def git_head() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


README = """# hierarchy_balanced_hungarian_v1

論文Aの16構成のカテゴリ階層を、容量制約つき Balanced K-means（割当をハンガリー法で解く）で作り直したもの。
既存の階層（results/hierarchy/output/by_pattern/、data/cluster_definitions/）とは別物で、それらは変更していない。

- 生成: scripts/create_study_data_and_model/build_balanced_hungarian_hierarchies.py
- 関数: scripts/create_study_data_and_model/balanced_kmeans_hungarian.py
- 各分割で子のサイズは floor(n/k) か ceil(n/k)（ceil のものがちょうど n mod k 個）。カテゴリ層は既定の152カテゴリ。
- ベクトル: GoogleNews word2vec。'-' で区切った語の平均、語がなければゼロベクトル（旧実装と同じ）。距離は二乗ユークリッド。
- 決定事項（2026-12-22 本人）: seed 42 固定（n_init 10）。進行中の 5-fold CV（旧階層）とは別に扱う。
- 注意: 分割は seed への依存が大きい（seed を変えると第1層の同一クラスタがほぼ0）。カテゴリ数はそろうが、学習データ件数はそろわない。
- 学習・評価にはまだ使っていない（2026-12-22 時点）。
- 新旧比較・検討の経緯: reports/balanced_kmeans_hungarian_v1/README.md
- 来歴・ハッシュ: manifests/build_manifest.json

構成: hierarchies/idNN_<分岐数>/category_hierarchy_*.json（旧階層と同じ形式＋method）と cluster/（ノード別のクラスタ JSON、
create_hierarchical_testdata.load_cluster_maps で読める）。inputs/category_vectors.npz は152カテゴリのベクトル。
"""


def build(out: Path) -> dict:
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cats = category_list()
    vectors, vmeta = extract_vectors(cats)
    (out / "inputs").mkdir()
    np.savez(out / "inputs" / "category_vectors.npz", names=np.array(cats), vectors=vectors)
    x = vectors.astype(np.float64)
    cache: dict[tuple[int, ...], dict[str, list[int]]] = {}
    written, configs = [], {}
    for cid, (br, old_rel) in CONFIGS.items():
        if br not in cache:
            cache[br] = bk.build_hierarchy_paths(cats, x, br, random_state=SEED, n_init=N_INIT, max_iter=MAX_ITER)
        paths = cache[br]
        if set(paths) != set(cats):
            raise ValueError(f"ID{cid}: categories not covered")
        check_sizes(paths, br)
        files = save_hierarchy(out, cid, br, paths)
        written += files
        configs[cid] = {"branching": list(br), "hierarchy_file": rel(files[-1]), "old_hierarchy_file": old_rel,
                        "layer_node_counts": [len({tuple(p[:l + 1]) for p in paths.values()}) for l in range(len(br))]
                        + [len(cats)]}
    (out / "README.md").write_text(README, encoding="utf-8")
    written += [out / "inputs" / "category_vectors.npz", out / "README.md"]
    (out / "manifests").mkdir()
    manifest = {
        "schema_version": 1,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_head": git_head(),
        "params": {"random_state": SEED, "n_init": N_INIT, "max_iter": MAX_ITER, "distance": "squared euclidean",
                   "capacity": "floor(n/k) or ceil(n/k); exactly n mod k clusters of ceil",
                   "assignment": "scipy.optimize.linear_sum_assignment over q mandatory + 1 penalized optional slot per cluster",
                   "order_invariance": "categories sorted by name; labels renumbered by smallest member name"},
        "decisions": {"seed": "42 fixed (2026-12-22, owner)",
                      "relation_to_cv": "kept separate from the running 5-fold CV on old hierarchies (2026-12-22, owner)"},
        "implementation_sha256": {rel(p): sha256(p) for p in (Path(__file__).resolve(), BK_PATH, CHD_PATH)},
        "inputs": {"word2vec": {"path": rel(GN), "sha256": sha256(GN)},
                   "category_source_files": {r: sha256(ROOT / r) for _, r in CONFIGS.values()},
                   "n_categories": len(cats), "vectors": vmeta},
        "configs": {str(k): v for k, v in configs.items()},
        "outputs_sha256": {str(p.relative_to(out)): sha256(p) for p in sorted(written)},
    }
    write_json(out / "manifests" / "build_manifest.json", manifest)
    return manifest


def make_read_only(out: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(out, topdown=False):
        for fn in filenames:
            os.chmod(os.path.join(dirpath, fn), 0o444)
        os.chmod(dirpath, 0o555)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--no-read-only", action="store_true", help="試験出力用。権限を変えない")
    args = ap.parse_args(argv)
    if args.output_dir.exists():
        raise SystemExit(f"output exists, stop: {args.output_dir}")
    m = build(args.output_dir)
    if not args.no_read_only:
        make_read_only(args.output_dir.resolve())
    print(f"configs={len(m['configs'])} outputs={len(m['outputs_sha256'])} -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
