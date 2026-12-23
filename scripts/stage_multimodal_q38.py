#!/usr/bin/env python3
"""Stage local multimodal datasets (Docmatix, COCO2017, ImageNet-1k) into Qwen3.8 Inkling-2 format on OSS.

Reads strictly from local mounts (/mnt/oss-dataset-hub-zw, /mnt/oss/jeston) and writes packed,
aspect-preserving WebP-encoded Parquet shards to `/mnt/oss/evergreen/arch/datasets/inkling2-mm-q38-v1/`.
Requires verifying an active ossfs mount before writing.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import math
import os
import random
import re
import time
import zipfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

IMAGE_PATCH_CELL = 40  # Inkling-2 patch_size=20 * spatial_merge_size=2
QWEN38_TOKENIZER_DIR = "/mnt/oss/models/Qwen3.8-27B"
EOS_ID = 248044       # <|endoftext|>
IM_START_ID = 248045  # <|im_start|>
IM_END_ID = 248046    # <|im_end|>
VISION_START_ID = 248053
VISION_END_ID = 248054
IMAGE_PAD_ID = 248056

DOCMATIX_DIR = "/mnt/oss-dataset-hub-zw/datasets/HuggingFaceM4/Docmatix/data"
COCO_DIR = "/mnt/oss-dataset-hub-zw/datasets/PAI/COCO2017"
IMAGENET_DIR = "/mnt/oss/jeston/datasets/imagenet-1k/data"

SCHEMA = pa.schema(
    [
        ("sample_id", pa.string()),
        ("source", pa.string()),
        ("input_ids", pa.list_(pa.int32())),
        ("loss_mask", pa.list_(pa.uint8())),
        ("image_bytes", pa.list_(pa.binary())),
        ("image_grid_hw", pa.list_(pa.list_(pa.int32()))),
        ("meta_json", pa.string()),
    ]
)

COCO_TEMPLATES = [
    ("Describe this image accurately.\n", ""),
    ("What is shown in this photograph?\n", ""),
    ("Caption:\n", ""),
    ("Provide a concise visual description of the scene.\n", ""),
]

IMAGENET_TEMPLATES = [
    ("Identify the main object or organism in this image.\n", "This image shows {label}."),
    ("What category best describes this image?\n", "Category: {label}."),
    ("Classify the primary subject shown in the picture.\n", "{label}"),
    ("Image label: ", "{label}"),
]

_WORKER_TOK = None


def verify_oss_mount_lightweight(target_path: str | Path) -> str:
    """Ensure target_path resolves onto an active ossfs mount (handling stacked container mounts)."""
    resolved = str(Path(target_path).resolve())
    best_mount, best_fs = "", ""
    with open("/proc/mounts", encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 3:
                continue
            mnt, fstype = parts[1], parts[2]
            if (resolved == mnt or resolved.startswith(mnt.rstrip("/") + "/")) and len(mnt) >= len(best_mount):
                best_mount, best_fs = mnt, fstype
    if "ossfs" not in best_fs:
        raise RuntimeError(
            f"Refusing to write OSS artifact to {resolved}: mount={best_mount!r} fstype={best_fs!r} (expected ossfs*)"
        )
    return f"{best_mount}:{best_fs}"


def _init_worker(tok_dir: str) -> None:
    global _WORKER_TOK
    from transformers import AutoTokenizer

    _WORKER_TOK = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)


def _resize_and_encode_image(raw_bytes: bytes, max_side: int) -> tuple[bytes, list[int]]:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGB")
        elif img.mode == "RGBA":
            bg = Image.new("RGB", img.size, (180, 180, 180))
            bg.paste(img, mask=img.split()[3])
            img = bg
        w, h = img.size
        longest = max(w, h)
        shortest = min(w, h)
        scale = 1.0
        if longest > max_side:
            scale = max_side / float(longest)
        if shortest * scale < IMAGE_PATCH_CELL:
            scale = max(scale, IMAGE_PATCH_CELL / float(max(1, shortest)))
        new_w = max(IMAGE_PATCH_CELL, min(max_side, int(round(w * scale))))
        new_h = max(IMAGE_PATCH_CELL, min(max_side, int(round(h * scale))))
        if (new_w, new_h) != (w, h):
            img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        img.save(buf, format="WEBP", quality=88, method=2)
        grid_h = math.ceil(new_h / IMAGE_PATCH_CELL)
        grid_w = math.ceil(new_w / IMAGE_PATCH_CELL)
        return buf.getvalue(), [int(grid_h), int(grid_w)]


def _encode_tokens(text: str) -> list[int]:
    return [int(t) for t in _WORKER_TOK.encode(text, add_special_tokens=False)]


def _build_vision_span(grid_hw: list[int]) -> tuple[list[int], list[int]]:
    n_tok = int(grid_hw[0]) * int(grid_hw[1])
    ids = [VISION_START_ID] + [IMAGE_PAD_ID] * n_tok + [VISION_END_ID]
    mask = [0] * len(ids)
    return ids, mask


def _write_parquet_rows(path: Path, rows: list[dict]) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    table = pa.Table.from_pylist(rows, schema=SCHEMA)
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {
        "path": path.name,
        "rows": len(rows),
        "bytes": path.stat().st_size,
        "tokens": sum(len(r["input_ids"]) for r in rows),
        "supervised_tokens": sum(sum(r["loss_mask"]) for r in rows),
        "images": sum(len(r["image_bytes"]) for r in rows),
        "sha256": h.hexdigest(),
    }


def _process_docmatix_shard(args: tuple[str, int, int, int]) -> list[dict]:
    shard_path, shard_idx, max_docs, max_seq = args
    pf = pq.ParquetFile(shard_path)
    rows_out: list[dict] = []
    # Keep 1-2 page examples so visual tokens stay rich without crowding out Q&A
    table = pf.read()
    docs = table.to_pylist()
    for doc_i, doc in enumerate(docs):
        if max_docs and len(rows_out) >= max_docs:
            break
        imgs = doc.get("images") or []
        turns = doc.get("texts") or []
        if not imgs or not turns or len(imgs) > 2:
            continue
        encoded_imgs: list[bytes] = []
        grids: list[list[int]] = []
        input_ids: list[int] = []
        loss_mask: list[int] = []
        try:
            for im_entry in imgs:
                raw = im_entry.get("bytes")
                if not raw:
                    raise ValueError("empty image bytes")
                wb, gh = _resize_and_encode_image(raw, max_side=560)
                encoded_imgs.append(wb)
                grids.append(gh)
                v_ids, v_msk = _build_vision_span(gh)
                input_ids.extend(v_ids)
                loss_mask.extend(v_msk)
        except Exception:
            continue
        input_ids.extend(_encode_tokens("\n"))
        loss_mask.extend([0] * (len(input_ids) - len(loss_mask)))
        kept_turns = 0
        for turn in turns:
            u = (turn.get("user") or "").strip()
            a = (turn.get("assistant") or "").strip()
            if not u or not a:
                continue
            u_toks = _encode_tokens(f"Question: {u}\nAnswer: ")
            a_toks = _encode_tokens(f"{a}\n")
            if len(input_ids) + len(u_toks) + len(a_toks) + 1 > max_seq:
                break
            input_ids.extend(u_toks)
            loss_mask.extend([0] * len(u_toks))
            input_ids.extend(a_toks)
            loss_mask.extend([1] * len(a_toks))
            kept_turns += 1
        if kept_turns == 0 or sum(loss_mask) < 4:
            continue
        input_ids.append(EOS_ID)
        loss_mask.append(1)
        rows_out.append(
            {
                "sample_id": f"docmatix:{shard_idx}:{doc_i}",
                "source": "docmatix",
                "input_ids": input_ids,
                "loss_mask": loss_mask,
                "image_bytes": encoded_imgs,
                "image_grid_hw": grids,
                "meta_json": json.dumps({"qa": turns[:kept_turns], "shard": os.path.basename(shard_path)}, ensure_ascii=False),
            }
        )
    return rows_out


def _process_coco_batch(args: tuple[str, list[dict], int]) -> list[dict]:
    zip_path, items, max_side = args
    rows_out: list[dict] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for item in items:
            try:
                raw = zf.read(item["member"])
                wb, gh = _resize_and_encode_image(raw, max_side=max_side)
            except Exception:
                continue
            v_ids, v_msk = _build_vision_span(gh)
            captions = [c.strip() for c in item["captions"] if c and c.strip()]
            if not captions:
                continue
            rng = random.Random(item["id"])
            prompt, _ = COCO_TEMPLATES[item["id"] % len(COCO_TEMPLATES)]
            primary = rng.choice(captions)
            p_toks = _encode_tokens(prompt)
            a_toks = _encode_tokens(primary)
            input_ids = v_ids + p_toks + a_toks + [EOS_ID]
            loss_mask = v_msk + [0] * len(p_toks) + [1] * len(a_toks) + [1]
            rows_out.append(
                {
                    "sample_id": f"coco:{item['split']}:{item['id']}",
                    "source": "coco2017",
                    "input_ids": input_ids,
                    "loss_mask": loss_mask,
                    "image_bytes": [wb],
                    "image_grid_hw": [gh],
                    "meta_json": json.dumps({"image_id": item["id"], "captions": captions}, ensure_ascii=False),
                }
            )
    return rows_out


def _process_imagenet_shard(args: tuple[str, int, list[str], int, int, str]) -> list[dict]:
    shard_path, shard_idx, label_names, max_rows, max_side, split = args
    pf = pq.ParquetFile(shard_path)
    rows_out: list[dict] = []
    docs = pf.read().to_pylist()
    for i, row in enumerate(docs):
        if max_rows and len(rows_out) >= max_rows:
            break
        im_dict = row.get("image") or {}
        raw = im_dict.get("bytes")
        lbl_idx = int(row.get("label", -1))
        if not raw or not (0 <= lbl_idx < len(label_names)):
            continue
        try:
            wb, gh = _resize_and_encode_image(raw, max_side=max_side)
        except Exception:
            continue
        raw_name = label_names[lbl_idx]
        clean_name = raw_name.split(",")[0].strip()
        full_name = raw_name
        tmpl_p, tmpl_a = IMAGENET_TEMPLATES[(shard_idx * 10007 + i) % len(IMAGENET_TEMPLATES)]
        ans_text = tmpl_a.format(label=clean_name if ((i + shard_idx) % 2 == 0) else full_name)
        v_ids, v_msk = _build_vision_span(gh)
        p_toks = _encode_tokens(tmpl_p)
        a_toks = _encode_tokens(ans_text)
        input_ids = v_ids + p_toks + a_toks + [EOS_ID]
        loss_mask = v_msk + [0] * len(p_toks) + [1] * len(a_toks) + [1]
        rows_out.append(
            {
                "sample_id": f"imagenet:{split}:{shard_idx}:{i}",
                "source": "imagenet1k",
                "input_ids": input_ids,
                "loss_mask": loss_mask,
                "image_bytes": [wb],
                "image_grid_hw": [gh],
                "meta_json": json.dumps(
                    {"label_idx": lbl_idx, "clean_name": clean_name, "label_name": full_name},
                    ensure_ascii=False,
                ),
            }
        )
    return rows_out


def _flush_train_buffer(
    buf: list[dict], out_dir: Path, shard_counter: list[int], manifests: list[dict], force: bool = False, shard_rows: int = 5000
) -> None:
    while len(buf) >= shard_rows or (force and buf):
        chunk = buf[:shard_rows] if len(buf) >= shard_rows else buf[:]
        del buf[: len(chunk)]
        idx = shard_counter[0]
        shard_counter[0] += 1
        info = _write_parquet_rows(out_dir / f"shard-{idx:05d}.parquet", chunk)
        manifests.append(info)
        print(
            f"[stage] wrote train/{info['path']}: rows={info['rows']} toks={info['tokens']} mb={info['bytes']/1e6:.1f}",
            flush=True,
        )


def _validate_rows(rows: list[dict]) -> None:
    for r in rows:
        vis_count = sum(1 for t in r["input_ids"] if t == IMAGE_PAD_ID)
        grid_count = sum(int(hw[0]) * int(hw[1]) for hw in r["image_grid_hw"])
        if vis_count != grid_count:
            raise AssertionError(f"Vision token mismatch in {r['sample_id']}: {vis_count} != {grid_count}")
        if len(r["input_ids"]) != len(r["loss_mask"]):
            raise AssertionError(f"Length mismatch in {r['sample_id']}")


def _run_staged_task(item: tuple[str, object]) -> list[dict]:
    kind, payload = item
    if kind == "doc":
        return _process_docmatix_shard(payload)
    if kind == "coco":
        return _process_coco_batch(payload)
    if kind == "inet":
        return _process_imagenet_shard(payload)
    raise ValueError(f"Unknown task kind: {kind}")


def _val_file_summary(path: Path) -> dict | None:
    if not path.is_file() or path.stat().st_size == 0:
        return None
    pf = pq.ParquetFile(path)
    if pf.metadata.num_rows == 0:
        return None
    table = pf.read(columns=["input_ids", "loss_mask", "image_grid_hw"])
    rows = table.num_rows
    toks = sum(len(x) for x in table["input_ids"].to_pylist())
    sup = sum(sum(x) for x in table["loss_mask"].to_pylist())
    imgs = sum(len(x) for x in table["image_grid_hw"].to_pylist())
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {
        "path": path.name,
        "rows": rows,
        "bytes": path.stat().st_size,
        "tokens": toks,
        "supervised_tokens": sup,
        "images": imgs,
        "sha256": h.hexdigest(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage multimodal Docmatix + COCO2017 + ImageNet-1k to OSS.")
    ap.add_argument("--output", default="/mnt/oss/evergreen/arch/datasets/inkling2-mm-q38-v1")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--docmatix-shards", type=int, default=320, help="Number of Docmatix train shards to sample.")
    ap.add_argument("--imagenet-shards", type=int, default=80, help="Number of ImageNet train shards to sample.")
    ap.add_argument("--shard-rows", type=int, default=5000)
    ap.add_argument("--max-seq", type=int, default=1792)
    ap.add_argument("--skip-val-if-exists", action="store_true", help="Reuse non-empty val parquet files if present.")
    ap.add_argument("--smoke", action="store_true", help="Write tiny smoke subset to /tmp or --output.")
    args = ap.parse_args()

    out_root = Path(args.output)
    mount_info = verify_oss_mount_lightweight(out_root)
    print(json.dumps({"event": "start", "output": str(out_root), "oss_mount": mount_info, "smoke": args.smoke}), flush=True)

    t0 = time.perf_counter()
    doc_all = sorted(glob.glob(f"{DOCMATIX_DIR}/*.parquet"))
    doc_train_shards = doc_all[:-5]
    doc_val_shards = doc_all[-5:]

    inet_train_shards = sorted(glob.glob(f"{IMAGENET_DIR}/train-*.parquet"))
    inet_val_shards = sorted(glob.glob(f"{IMAGENET_DIR}/validation-*.parquet"))
    inet_meta = json.loads(pq.ParquetFile(inet_val_shards[0]).schema_arrow.metadata[b"huggingface"])
    label_names = list(inet_meta["info"]["features"]["label"]["names"])

    with zipfile.ZipFile(f"{COCO_DIR}/annotations_trainval2017.zip", "r") as zf:
        coco_tr_json = json.loads(zf.read("annotations/captions_train2017.json"))
        coco_va_json = json.loads(zf.read("annotations/captions_val2017.json"))

    def _build_coco_items(cap_json: dict, prefix: str, split: str) -> list[dict]:
        by_id: dict[int, list[str]] = {}
        for ann in cap_json["annotations"]:
            by_id.setdefault(int(ann["image_id"]), []).append(ann["caption"])
        items = []
        for im in cap_json["images"]:
            iid = int(im["id"])
            caps = by_id.get(iid, [])
            if caps:
                items.append({"id": iid, "member": f"{prefix}/{im['file_name']}", "captions": caps, "split": split})
        return items

    coco_tr_items = _build_coco_items(coco_tr_json, "train2017", "train")
    coco_va_items = _build_coco_items(coco_va_json, "val2017", "val")

    if args.smoke:
        doc_train_shards = doc_train_shards[:1]
        doc_val_shards = doc_val_shards[:1]
        inet_train_shards = inet_train_shards[:1]
        inet_val_shards = inet_val_shards[:2]
        coco_tr_items = coco_tr_items[:16]
        coco_va_items = coco_va_items[:16]

    train_dir = out_root / "train"
    val_dir = out_root / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    val_manifests: dict[str, dict] = {}
    train_manifests: list[dict] = []
    shard_counter = [0]
    train_buf: list[dict] = []
    rng = random.Random(20261212)

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(QWEN38_TOKENIZER_DIR,)) as ex:
        # 1. Held-out Validation Splits (strictly disjoint sources/shards)
        doc_val_info = _val_file_summary(val_dir / "docmatix_val.parquet") if args.skip_val_if_exists else None
        coco_val_info = _val_file_summary(val_dir / "coco_val.parquet") if args.skip_val_if_exists else None
        inet_val_info = _val_file_summary(val_dir / "imagenet_val.parquet") if args.skip_val_if_exists else None
        if doc_val_info is not None and coco_val_info is not None and inet_val_info is not None:
            val_manifests = {
                "docmatix_val": doc_val_info,
                "coco_val": coco_val_info,
                "imagenet_val": inet_val_info,
            }
            print(json.dumps({"event": "val_reused", "val": val_manifests}), flush=True)
        else:
            doc_val_rows: list[dict] = []
            for batch in ex.map(_process_docmatix_shard, [(p, i, 20 if args.smoke else 120, args.max_seq) for i, p in enumerate(doc_val_shards)]):
                doc_val_rows.extend(batch)
            doc_val_rows = doc_val_rows[: (12 if args.smoke else 500)]
            _validate_rows(doc_val_rows)
            val_manifests["docmatix_val"] = _write_parquet_rows(val_dir / "docmatix_val.parquet", doc_val_rows)

            coco_va_sel = sorted(coco_va_items, key=lambda x: x["id"])[: (12 if args.smoke else 1000)]
            coco_va_rows: list[dict] = []
            chunks = [coco_va_sel[i : i + 64] for i in range(0, len(coco_va_sel), 64)]
            for batch in ex.map(_process_coco_batch, [(f"{COCO_DIR}/val2017.zip", c, 400) for c in chunks]):
                coco_va_rows.extend(batch)
            _validate_rows(coco_va_rows)
            val_manifests["coco_val"] = _write_parquet_rows(val_dir / "coco_val.parquet", coco_va_rows)

            inet_va_all: list[dict] = []
            for batch in ex.map(
                _process_imagenet_shard,
                [(p, i, label_names, 20 if args.smoke else 0, 400, "val") for i, p in enumerate(inet_val_shards)],
            ):
                inet_va_all.extend(batch)
            by_cls: dict[int, dict] = {}
            for r in inet_va_all:
                meta = json.loads(r["meta_json"])
                by_cls.setdefault(int(meta["label_idx"]), r)
            inet_val_sel = [by_cls[k] for k in sorted(by_cls)][: (16 if args.smoke else 1000)]
            _validate_rows(inet_val_sel)
            val_manifests["imagenet_val"] = _write_parquet_rows(val_dir / "imagenet_val.parquet", inet_val_sel)
            print(json.dumps({"event": "val_complete", "val": val_manifests}), flush=True)

        # 2. Train Splits — interleaved round-robin task schedule with bounded in-flight futures
        if not args.smoke:
            step_doc = max(1, len(doc_train_shards) // args.docmatix_shards)
            doc_train_sel = doc_train_shards[::step_doc][: args.docmatix_shards]
            step_inet = max(1, len(inet_train_shards) // args.imagenet_shards)
            inet_train_sel = inet_train_shards[::step_inet][: args.imagenet_shards]
        else:
            doc_train_sel = doc_train_shards
            inet_train_sel = inet_train_shards

        coco_chunks = [coco_tr_items[i : i + 1024] for i in range(0, len(coco_tr_items), 1024)]
        doc_tasks = [("doc", (p, i, 12 if args.smoke else 0, args.max_seq)) for i, p in enumerate(doc_train_sel)]
        coco_tasks = [("coco", (f"{COCO_DIR}/train2017.zip", c, 400)) for c in coco_chunks]
        inet_tasks = [("inet", (p, i, label_names, 12 if args.smoke else 0, 400, "train")) for i, p in enumerate(inet_train_sel)]

        scheduled_tasks: list[tuple[str, object]] = []
        di = ci = ii = 0
        while di < len(doc_tasks) or ci < len(coco_tasks) or ii < len(inet_tasks):
            for _ in range(4):
                if di < len(doc_tasks):
                    scheduled_tasks.append(doc_tasks[di])
                    di += 1
            if ci < len(coco_tasks):
                scheduled_tasks.append(coco_tasks[ci])
                ci += 1
            if ii < len(inet_tasks):
                scheduled_tasks.append(inet_tasks[ii])
                ii += 1

        max_in_flight = max(args.workers * 2, 16)
        task_iter = iter(scheduled_tasks)
        in_flight = set()
        for _ in range(max_in_flight):
            try:
                in_flight.add(ex.submit(_run_staged_task, next(task_iter)))
            except StopIteration:
                break

        while in_flight:
            done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in done:
                batch = fut.result()
                _validate_rows(batch)
                train_buf.extend(batch)
                try:
                    in_flight.add(ex.submit(_run_staged_task, next(task_iter)))
                except StopIteration:
                    pass
            if len(train_buf) >= args.shard_rows * 2:
                rng.shuffle(train_buf)
                _flush_train_buffer(train_buf, train_dir, shard_counter, train_manifests, force=False, shard_rows=args.shard_rows)

        rng.shuffle(train_buf)
        _flush_train_buffer(train_buf, train_dir, shard_counter, train_manifests, force=True, shard_rows=args.shard_rows)

    manifest = {
        "format": "inkling2-mm-q38-v1",
        "tokenizer": QWEN38_TOKENIZER_DIR,
        "patch_cell_px": IMAGE_PATCH_CELL,
        "special_tokens": {
            "eos": EOS_ID,
            "vision_start": VISION_START_ID,
            "vision_end": VISION_END_ID,
            "image_pad": IMAGE_PAD_ID,
        },
        "smoke": args.smoke,
        "elapsed_seconds": time.perf_counter() - t0,
        "train_shards": train_manifests,
        "train_totals": {
            "shards": len(train_manifests),
            "rows": sum(s["rows"] for s in train_manifests),
            "tokens": sum(s["tokens"] for s in train_manifests),
            "supervised_tokens": sum(s["supervised_tokens"] for s in train_manifests),
            "images": sum(s["images"] for s in train_manifests),
            "bytes": sum(s["bytes"] for s in train_manifests),
        },
        "val": val_manifests,
    }
    manifest_path = out_root / "MANIFEST.json"
    tmp_m = manifest_path.with_name(f".MANIFEST.json.tmp.{os.getpid()}")
    tmp_m.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp_m.replace(manifest_path)
    print(json.dumps({"event": "complete", "totals": manifest["train_totals"], "elapsed_sec": manifest["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
