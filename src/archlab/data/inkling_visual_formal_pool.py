"""Assemble a versioned Inkling Mini pool from two verified visual inputs and native Lean tasks."""

import argparse
import json
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from archlab.artifacts import sha256_file
from archlab.data import inkling_formal, inkling_formal_cases, inkling_formal_period_cases
from archlab.evaluation import lean_reward

NAME = "inkling-mini-visual-formal-actions-v2"
PARENT = "96e9128a617a83407adcf24b84efd64ed4cc5c4ee37279209ad4864c7c4c102e"
EXPANSION = "2ac51abf1427f3bc658f5f6f73d5e40e4e09c4c9d11995a869eec0fa1409e7e9"


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def verify_files(root, files):
    for f, sha in files.items():
        if sha256_file(root / f) != sha:
            raise ValueError(f"checksum mismatch for {root / f}")


def build(args):
    from archlab.data import inkling_formal_extra_cases

    output = args.output
    if output.exists():
        raise FileExistsError(output)
    parents = []
    for root, sha in [(args.parent, PARENT), (args.visual, EXPANSION)]:
        verify_files(root, {"manifest.json": sha})
        meta = json.loads((root / "manifest.json").read_text())
        verify_files(root, {k: v["sha256"] for k, v in meta["files"].items()})
        parents.append(meta)
    sources = json.loads(args.sources.read_text())
    tasks = []
    for case in [*inkling_formal_cases.CASES, *inkling_formal_period_cases.CASES]:
        fam = case["family"]
        src = sources[fam]
        root = args.source_cache / src["repository"].split("/")[1] / src["commit"]
        verify_files(root, src["artifacts"])
        raw = (root / src["lean_source"]).read_text()
        tasks.extend(
            inkling_formal.bodies(
                case,
                src,
                raw,
                inkling_formal_extra_cases.EXTRA.get(fam, []),
            )
        )
        for j, extended in enumerate(inkling_formal_extra_cases.LONG.get(fam, [])):
            tasks.extend(
                inkling_formal.bodies(
                    case | extended, src, raw, [], trajectory_suffix=f"-long{j + 1}"
                )
            )
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        checked = list(pool.map(lambda t: inkling_formal.validated(t, args.lean), tasks))
    output.mkdir(parents=True)
    dump(output / "sources.json", sources)
    for s in sources.values():
        prefix = Path(s["repository"].split("/")[1]) / s["commit"]
        for f in s["artifacts"]:
            dst = output / "source-cache" / prefix / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.source_cache / prefix / f, dst)
    shutil.copyfile(args.parent / "manifest.json", output / "visual-parent-manifest.json")
    shutil.copyfile(args.visual / "manifest.json", output / "visual-expansion-manifest.json")
    dump(output / "formal-verification.json", [receipt for _, receipt in checked])
    shutil.copyfile(args.parent / "validation.parquet", output / "validation-v1.parquet")
    if (
        sha256_file(output / "validation-v1.parquet")
        != parents[0]["files"]["validation.parquet"]["sha256"]
    ):
        raise ValueError("retained validation changed")
    totals = {}
    groups = {}
    all_ids = set()
    for split in ("train", "validation"):
        name = split + ".parquet"
        tables = [pq.read_table(r / name) for r in (args.parent, args.visual)]
        formal = [
            r
            for r, _ in checked
            if sources[r["extra_info"]["group_id"].removeprefix("paper/")]["split"] == split
        ]
        for i, row in enumerate(formal):
            row["extra_info"]["index"] = i
        joined = pa.concat_tables([*tables, pa.Table.from_pylist(formal, schema=tables[0].schema)])
        origins = joined["data_source"].to_pylist()
        info = joined["extra_info"].to_pylist()
        ids = {r["task_id"] for r in info}
        if len(ids) != len(info) or ids & all_ids:
            raise ValueError("tasks duplicated across components or splits")
        all_ids.update(ids)
        groups[split] = {r["group_id"] for r in info}
        paper_counts = Counter(r["extra_info"]["group_id"] for r in formal)
        totals[split] = dict(
            rows=len(joined),
            sources=dict(Counter(origins)),
            groups=len(groups[split]),
            paper_counts=dict(paper_counts),
            visual_parent_rows=len(tables[0]),
            visual_expansion_rows=len(tables[1]),
        )
        pq.write_table(joined, output / name, compression="zstd")
    if groups["train"] & groups["validation"]:
        raise ValueError("group leakage across splits")
    code = [
        inkling_formal,
        inkling_formal_cases,
        inkling_formal_period_cases,
        inkling_formal_extra_cases,
        lean_reward,
    ]
    files = {
        str(f.relative_to(output)): {"sha256": sha256_file(f), "bytes": f.stat().st_size}
        for f in sorted(output.rglob("*"))
        if f.is_file()
    }
    for split in totals:
        files[split + ".parquet"]["rows"] = totals[split]["rows"]
    manifest = dict(
        dataset=NAME,
        version=2,
        splits=totals,
        inputs=dict(
            visual_v1_manifest_sha256=PARENT,
            visual_v2_manifest_sha256=EXPANSION,
            formal_sources_sha256=sha256_file(args.sources),
        ),
        files=files,
        training_seed_visual=parents[1]["seed"],
        formal_splits="All variants of each source work share a split.",
        formal_verifier="Lean 4.36.0 / executable kernel build and transitive axiom audit for bounded action menus",
        formal_score="Terminal success is binary. A training decision earns reward only when the audited continuation closes the full goal.",
        navigation_score="Full routes are replayed; exact shortest-route completion and partial progress are reported separately.",
        fidelity="Provenance and source-to-exercise adaptations are reviewed separately from kernel acceptance.",
        formal_toolchain=checked[0][1]["reference_verdict"]["lean_version"],
        build_inputs={Path(m.__file__).name: sha256_file(m.__file__) for m in code}
        | {Path(__file__).name: sha256_file(__file__)},
    )
    dump(output / "manifest.json", manifest)
    print(
        json.dumps(
            dict(path=str(output), manifest=sha256_file(output / "manifest.json"), splits=totals)
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "visual", "sources", "source-cache", "output", "lean"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    build(parser.parse_args())
