#!/usr/bin/env python3
"""
quant_explorer.py

Compare a full-precision ("base") safetensors checkpoint against an already-
quantized counterpart hosted on the Hugging Face Hub, and report:
  - how many tensors were quantized / kept at original dtype / downcast
  - the blacklist/whitelist glob patterns that reproduce that layer selection,
    in the format used by the Star Ultimate Model Converter's models.json
  - the pattern covering tensors that got downcast (grouped by casting path)
  - a self-verification pass confirming the derived patterns actually
    reproduce the quantized file exactly
"""

import argparse
import fnmatch
import json
import math
import struct
import sys

import requests
from huggingface_hub import hf_hub_url

# ----------------------------------------------------------------------------
# Safetensors header reading
# ----------------------------------------------------------------------------

def read_safetensors_header(repo_id, filename, revision="main", token=None, initial_header_size=1024 * 1024):
    url = hf_hub_url(repo_id=repo_id, filename=filename, revision=revision)

    headers = {"Range": f"bytes=0-{initial_header_size - 1}"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    r = requests.get(url, headers=headers, timeout=30)
    r.raise_for_status()
    data = r.content

    header_size = struct.unpack("<Q", data[:8])[0]

    if 8 + header_size > len(data):
        headers["Range"] = f"bytes=0-{7 + header_size}"
        r = requests.get(url, headers=headers, timeout=30)
        r.raise_for_status()
        data = r.content

    header = json.loads(data[8:8 + header_size])
    metadata = header.pop("__metadata__", {})

    quantization = None
    if "_quantization_metadata" in metadata:
        try:
            quantization = json.loads(metadata["_quantization_metadata"])
        except Exception:
            quantization = metadata["_quantization_metadata"]

    layer_metadata = quantization.get("layers", {}) if isinstance(quantization, dict) else {}

    tensors = {}
    for name, info in header.items():
        shape = info["shape"]
        dtype = info["dtype"]
        offsets = info["data_offsets"]
        numel = math.prod(shape) if shape else 1
        nbytes = offsets[1] - offsets[0]

        logical_layer = name
        for suffix in (".weight_scale_inv", ".weight_scale", ".weight", ".zero_point",
                       ".scales", ".scale", ".bias"):
            if logical_layer.endswith(suffix):
                logical_layer = logical_layer[: -len(suffix)]
                break

        tensors[name] = {
            "dtype": dtype,
            "shape": shape,
            "numel": numel,
            "nbytes": nbytes,
            "data_offsets": offsets,
            "logical_layer": logical_layer,
            "quantization": layer_metadata.get(logical_layer),
        }

    return {"metadata": metadata, "quantization": quantization, "tensors": tensors}


# ----------------------------------------------------------------------------
# dtype / metadata classification
# ----------------------------------------------------------------------------

FLOATING_DTYPES = {"F64", "F32", "F16", "BF16"}

KNOWN_TARGET_FORMATS = sorted(
    ["nvfp4", "fp8", "mxfp8", "int8", "int8_convrot", "int4_convrot", "fp16", "fp32"],
    key=len, reverse=True,
)

FORMAT_NAME_MAP = {
    "float8_e4m3fn": "fp8",
    "float8_e5m2": "fp8",
    "mxfp8": "mxfp8",
    "nvfp4": "nvfp4",
}

def human_size(n):
    units = ["B", "KB", "MB", "GB"]
    f = float(n)
    for u in units:
        if f < 1024 or u == units[-1]:
            if u == "B":
                return f"{int(f)}{u}"
            return f"{f:.0f}{u}"
        f /= 1024

def classify(key, base_tensors, quant_tensors):
    if key not in quant_tensors:
        return "MISSING_IN_QUANT", None, None

    bdt = base_tensors[key]["dtype"]
    qinfo = quant_tensors[key]
    qdt = qinfo["dtype"]

    shape = base_tensors[key].get("shape", [])
    is_weight = len(shape) >= 2 and ".weight" in key

    if qinfo.get("quantization") and is_weight:
        return "QUANTIZED", bdt, qdt

    if qdt == bdt:
        if bdt == "BF16":
            return "AMBIGUOUS_BF16", bdt, qdt
        return "KEPT", bdt, qdt

    if bdt in FLOATING_DTYPES and qdt in FLOATING_DTYPES:
        return "DOWNCAST", bdt, qdt

    if bdt in FLOATING_DTYPES and qdt not in FLOATING_DTYPES:
        if is_weight:
            return "QUANTIZED", bdt, qdt
        return "OTHER", bdt, qdt

    return "OTHER", bdt, qdt


def detect_format_name(quant_header, filename):
    formats = {
        t["quantization"]["format"]
        for t in quant_header["tensors"].values()
        if t.get("quantization") and "format" in t["quantization"]
    }
    if len(formats) == 1:
        fmt = next(iter(formats))
        return FORMAT_NAME_MAP.get(fmt, fmt)
    if len(formats) > 1:
        return "+".join(sorted(FORMAT_NAME_MAP.get(f, f) for f in formats))

    stem = filename.rsplit("/", 1)[-1]
    for suffix in (".safetensors", ".json"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    for fmt in KNOWN_TARGET_FORMATS:
        if fmt in stem:
            return fmt
    return stem


# ----------------------------------------------------------------------------
# Pattern generalization / minimization
# ----------------------------------------------------------------------------

def generalize(key):
    parts = key.split(".")
    parts = ["*" if p.isdigit() else p for p in parts]
    return ".".join(parts)


def key_matches(key, patterns):
    for pattern in patterns:
        if "*" in pattern:
            if fnmatch.fnmatch(key, pattern):
                return True
        elif pattern in key:
            return True
    return False


def candidate_patterns(keys):
    candidates = set()
    for k in keys:
        t = generalize(k)
        candidates.add(t)
        parts = t.split(".")
        for i in range(1, len(parts)):
            candidates.add("*." + ".".join(parts[i:]))
            candidates.add(".".join(parts[:i]) + ".*")
        leaf = k.split(".")[-1]
        candidates.add(leaf)
    return candidates


def _complexity(pattern):
    return (pattern.count("."), len(pattern))


def build_patterns(bucket_keys, other_keys):
    remaining = set(bucket_keys)
    other_keys = set(other_keys)
    candidates = candidate_patterns(bucket_keys)
    chosen = []

    while remaining:
        best_pattern, best_cover, best_score = None, set(), None
        for c in sorted(candidates, key=_complexity):
            m = {k for k in remaining if key_matches(k, [c])}
            if not m:
                continue
            leak = {k for k in other_keys if key_matches(k, [c])}
            if leak:
                continue
            score = (len(m), -_complexity(c)[0], -_complexity(c)[1])
            if best_score is None or score > best_score:
                best_pattern, best_cover, best_score = c, m, score
        if best_pattern is None:
            k = sorted(remaining)[0]
            chosen.append(k)
            remaining.discard(k)
            continue
        chosen.append(best_pattern)
        remaining -= best_cover

    return chosen


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-repo", required=True, help="Hugging Face repo id for the base checkpoint")
    ap.add_argument("--base-file", required=True, help="Base (full-precision) checkpoint: path within --base-repo")
    ap.add_argument("--quant-repo", default=None, help="Hugging Face repo id for the quantized checkpoint")
    ap.add_argument("--quant-file", required=True, help="Quantized checkpoint: path within --quant-repo")
    ap.add_argument("--revision", default="main", help="Hub revision/branch (default: main)")
    ap.add_argument("--token", default=None, help="Hugging Face access token")
    args = ap.parse_args()

    quant_repo = args.quant_repo or args.base_repo

    print(f"Reading from Hub:    {args.base_repo}/{args.base_file} (revision={args.revision})")
    base_header = read_safetensors_header(args.base_repo, args.base_file, revision=args.revision, token=args.token)
    base_tensors = base_header["tensors"]
    print(f"Base checkpoint:      {len(base_tensors)} tensors")

    print(f"Reading from Hub:    {quant_repo}/{args.quant_file} (revision={args.revision})")
    quant_header = read_safetensors_header(quant_repo, args.quant_file, revision=args.revision, token=args.token)
    quant_tensors = quant_header["tensors"]
    print(f"Quantized checkpoint: {len(quant_tensors)} tensors")

    format_name = detect_format_name(quant_header, args.quant_file)

    classification = {}
    for key in base_tensors:
        status, bdt, qdt = classify(key, base_tensors, quant_tensors)
        base_bytes = base_tensors[key]["nbytes"]
        if key in quant_tensors:
            quant_bytes = quant_tensors[key]["nbytes"]
        else:
            quant_bytes = 0
        classification[key] = {
            "status": status,
            "base_dtype": bdt,
            "quant_dtype": qdt,
            "base_bytes": base_bytes,
            "quant_bytes": quant_bytes,
            "saved": base_bytes - quant_bytes,
        }

    buckets = {"KEPT": [], "QUANTIZED": [], "DOWNCAST": [], "AMBIGUOUS_BF16": [], "MISSING_IN_QUANT": [], "OTHER": []}
    for key, info in classification.items():
        buckets[info["status"]].append(key)

    print(f"\n--- Classification summary for {format_name} quantization ---")
    for status in ["QUANTIZED", "KEPT", "DOWNCAST", "AMBIGUOUS_BF16", "MISSING_IN_QUANT", "OTHER"]:
        keys = buckets[status]
        before = sum(classification[k]["base_bytes"] for k in keys)
        after = sum(classification[k]["quant_bytes"] for k in keys)
        if before:
            print(
                f"  {status:18s}"
                f"{len(keys):5d}"
                f" ({human_size(before)} => {human_size(after)})"
            )
        else:
            print(f"  {status:18s}{len(keys):5d}")

    if buckets["OTHER"]:
        print("\n[!] Tensors with an unexpected dtype transition (review manually):")
        for k in buckets["OTHER"][:20]:
            info = classification[k]
            print(f"    {k}: {info['base_dtype']} -> {info['quant_dtype']}")

    if buckets["MISSING_IN_QUANT"]:
        print("\n[!] Tensors present in the base model but absent from the quantized file (review manually):")
        for k in buckets["MISSING_IN_QUANT"][:20]:
            print(f"    {k}")

    blacklist_keys = buckets["KEPT"]
    whitelist_keys = buckets["QUANTIZED"]
    all_keys = set(base_tensors)

    blacklist_patterns = build_patterns(blacklist_keys, all_keys - set(blacklist_keys))
    whitelist_unsafe_others = all_keys - set(whitelist_keys) - set(blacklist_keys)
    whitelist_patterns = build_patterns(whitelist_keys, whitelist_unsafe_others)
    
    blacklist_patterns.sort()
    whitelist_patterns.sort()

    print("\n--- Derived patterns ---")
    print(f"blacklist ({len(blacklist_patterns)} patterns, covers {len(blacklist_keys)} tensors kept at original dtype):")
    for p in blacklist_patterns:
        covered = [k for k in blacklist_keys if key_matches(k, [p])]
        before = sum(classification[k]["base_bytes"] for k in covered)
        print(f"    {p!r:<35} ({human_size(before)})")
        
    print(f"whitelist ({len(whitelist_patterns)} patterns, covers {len(whitelist_keys)} tensors quantized):")
    for p in whitelist_patterns:
        covered = [k for k in whitelist_keys if key_matches(k, [p])]
        before = sum(classification[k]["base_bytes"] for k in covered)
        after = sum(classification[k]["quant_bytes"] for k in covered)
        print(f"    {p!r:<35} ({human_size(before)} => {human_size(after)})")

    # Process and group DOWNCAST bucket
    if buckets["DOWNCAST"]:
        downcast_groups = {}
        for key in buckets["DOWNCAST"]:
            info = classification[key]
            transition = (
                f"{info['base_dtype'].lower()} "
                f"to {info['quant_dtype'].lower()}"
            )
            if transition not in downcast_groups:
                downcast_groups[transition] = []
            downcast_groups[transition].append(key)

        downcast_results = {}
        for transition, keys in downcast_groups.items():
            patterns = build_patterns(keys, all_keys - set(keys))
            patterns.sort()
            downcast_results[transition] = (keys, patterns)

        for transition, (keys, patterns) in sorted(downcast_results.items()):
            print(f"downcasted ({len(patterns)} patterns, covers {len(keys)} tensors cast from {transition}):")
            for p in patterns:
                covered = [k for k in keys if key_matches(k, [p])]
                before = sum(classification[k]["base_bytes"] for k in covered)
                after = sum(classification[k]["quant_bytes"] for k in covered)
                print(f"    {p!r:<35} ({human_size(before)} => {human_size(after)})")

    print("\n--- Self-verification against the quantized reference ---")
    mismatches = []
    for key in base_tensors:
        info = classification[key]
        status = info["status"]
        bdt = info["base_dtype"]
        qdt = info["quant_dtype"]
        if status in ("AMBIGUOUS_BF16", "MISSING_IN_QUANT", "OTHER"):
            continue

        if key_matches(key, blacklist_patterns):
            predicted = "KEPT"
        else:
            shape = base_tensors[key].get("shape", [])
            is_weight = len(shape) >= 2 and ".weight" in key
            
            if is_weight and key_matches(key, whitelist_patterns):
                predicted = "QUANTIZED"
            else:
                predicted = "DOWNCAST"

        if predicted != status:
            mismatches.append((key, status, predicted))

    if mismatches:
        print(f"[X] {len(mismatches)} mismatches between predicted and actual classification:")
        for key, actual, predicted in mismatches[:30]:
            print(f"    {key}: actual={actual} predicted={predicted}")
        if len(mismatches) > 30:
            print(f"    ... and {len(mismatches) - 30} more")
        sys.exit(1)
    else:
        print("[OK] Derived blacklist/whitelist patterns perfectly reproduce the quantized reference file.")


if __name__ == "__main__":
    main()