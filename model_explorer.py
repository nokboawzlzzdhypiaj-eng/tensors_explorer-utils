#!/usr/bin/env python3
"""
model_explorer.py

Print the tensor hierarchy of a safetensors checkpoint.

Supports either:
  --base-repo / --base-file    (HuggingFace Hub)
or
  --local-file                 (local safetensors)

Only the safetensors header is read. Tensor data is never downloaded/read.
"""

import argparse
import json
import math
import os
import re
import struct
from collections import defaultdict

import requests
from huggingface_hub import hf_hub_url


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def human_size(n):
    units = ["B", "KB", "MB", "GB", "TB"]
    f = float(n)
    for u in units:
        if f < 1024 or u == units[-1]:
            if u == "B":
                return f"{int(f):>5}  {u}"
            return f"{f:5.1f} {u}"
        f /= 1024

def human_params(n):
    if n < 1_000:
        return str(n)
    elif n < 1_000_000:
        return f"{n / 1_000:.1f} K"
    elif n < 1_000_000_000:
        return f"{n / 1_000_000:.1f} M"
    else:
        return f"{n / 1_000_000_000:.2f} B"

# -----------------------------------------------------------------------------
# Header parsing & Quantization patching
# -----------------------------------------------------------------------------

def _parse_safetensors_header(header):
    """
    Parses the header and explicitly re-labels datatypes (e.g. U8 -> NVFP4)
    using the embedded quantization metadata or fallback signature heuristics.
    """
    metadata = header.pop("__metadata__", {})
    quant_layers = {}

    # Extract official quantization metadata if available
    if "_quantization_metadata" in metadata:
        try:
            q_meta = json.loads(metadata["_quantization_metadata"])
        except Exception:
            q_meta = metadata["_quantization_metadata"]
            
        if isinstance(q_meta, dict):
            quant_layers = q_meta.get("layers", {})

    tensors = {}
    
    for name, info in header.items():
        dtype = info.get("dtype", "UNKNOWN")
        offsets = info.get("data_offsets", [0, 0])
        nbytes = offsets[1] - offsets[0]

        # Determine the logical layer (e.g. "blocks.0.attn.gate.weight" -> "blocks.0.attn.gate")
        logical_layer = name
        for suffix in (".weight_scale_inv", ".weight_scale_2", ".weight_scale", 
                       ".weight", ".zero_point", ".scales", ".scale", ".bias", ".comfy_quant"):
            if logical_layer.endswith(suffix):
                logical_layer = logical_layer[: -len(suffix)]
                break

        # Check for quantization rules to patch the main weight tensor's dtype
        if name.endswith(".weight"):
            qinfo = quant_layers.get(logical_layer)
            
            if qinfo:
                # 1. Use the official embedded metadata format
                fmt = qinfo.get("format", "").upper()
                if fmt:
                    dtype = fmt
                    if qinfo.get("convrot"):
                        dtype += "_CONVROT"
            else:
                # 2. Fallback heuristic for raw NVFP4 or INT8 Convrot packings missing metadata
                if dtype == "U8" and f"{logical_layer}.weight_scale_2" in header:
                    dtype = "NVFP4"
                elif dtype in ["I8", "U8"] and f"{logical_layer}.comfy_quant" in header:
                    dtype = "INT8_CONVROT"

        tensors[name] = {
            "dtype": dtype,
            "shape": info.get("shape", []),
            "nbytes": nbytes,
        }

    return tensors


def read_local_header(filename):
    with open(filename, "rb") as f:
        header_size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_size))
    return _parse_safetensors_header(header)


def read_hub_header(repo_id, filename, revision="main", token=None,
                    initial_header_size=1024 * 1024):

    url = hf_hub_url(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
    )

    headers = {"Range": f"bytes=0-{initial_header_size-1}"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    r = requests.get(url, headers=headers, timeout=30)
    r.raise_for_status()

    data = r.content
    header_size = struct.unpack("<Q", data[:8])[0]

    if len(data) < header_size + 8:
        headers["Range"] = f"bytes=0-{header_size+7}"
        r = requests.get(url, headers=headers, timeout=30)
        r.raise_for_status()
        data = r.content

    header = json.loads(data[8:8 + header_size])
    return _parse_safetensors_header(header)


# -----------------------------------------------------------------------------
# Tree compression
# -----------------------------------------------------------------------------

def compress_numeric_levels(paths):
    groups = defaultdict(list)

    for path in paths:
        template = re.sub(r"\b\d+\b", "{}", path)
        numbers = tuple(int(x) for x in re.findall(r"\b\d+\b", path))
        groups[template].append((numbers, path))

    result = {}

    for template, occur in groups.items():
        nums = [x[0] for x in occur]
        rebuilt = template

        if nums:
            cols = list(zip(*nums))
            for values in cols:
                values = sorted(set(values))

                if len(values) == 1:
                    txt = str(values[0])
                elif values == list(range(values[0], values[-1] + 1)):
                    txt = f"[{values[0]}-{values[-1]}]"
                else:
                    txt = "[" + ",".join(map(str, values)) + "]"

                rebuilt = rebuilt.replace("{}", txt, 1)

        result[rebuilt] = [x[1] for x in occur]

    return result


# -----------------------------------------------------------------------------
# Tree building & Printing
# -----------------------------------------------------------------------------

def build_tree(tensors):
    compressed = compress_numeric_levels(sorted(tensors.keys()))

    root = {
        "children": {},
        "size": 0,
        "dtypes": set(),
    }

    for path, originals in compressed.items():
        size = 0
        dtypes = set()
        
        # Grab the shape from the first matching tensor in this pattern
        shape = tensors[originals[0]].get("shape", [])

        for key in originals:
            size += tensors[key]["nbytes"]
            dtypes.add(tensors[key]["dtype"])

        node = root
        node["size"] += size
        node["dtypes"].update(dtypes)

        for part in path.split("."):
            node = node["children"].setdefault(
                part,
                {
                    "children": {},
                    "size": 0,
                    "dtypes": set(),
                },
            )

            node["size"] += size
            node["dtypes"].update(dtypes)
            
        # Store shape strictly on the leaf node
        node["shape"] = shape

    return root


def _sorted_items(node):
    """Largest children first; name as a tiebreaker for stable, readable order."""
    return sorted(node["children"].items(), key=lambda kv: (-kv[1]["size"], kv[0]))


def _format_meta(child, is_leaf, total_size):
    """Branch nodes show aggregated size + % of total; leaves also show dtype(s)."""
    pct = (child["size"] / total_size * 100) if total_size else 0.0
    if is_leaf:
        dtypes_str = ", ".join(sorted(child["dtypes"]))
        return f"({human_size(child['size'])}, {pct:4.1f}% | {dtypes_str})"
    return f"({human_size(child['size'])}, {pct:4.1f}%)"


def get_max_widths(node, total_size, prefix="", max_name=0, max_meta=0):
    """Single pass to find the column widths needed to align every row,
    leaf or branch, against the same two columns (name, metadata)."""
    items = _sorted_items(node)
    for i, (name, child) in enumerate(items):
        last = i == len(items) - 1
        branch = "└── " if last else "├── "
        is_leaf = len(child["children"]) == 0

        name_width = len(prefix) + len(branch) + len(name)
        max_name = max(max_name, name_width)
        max_meta = max(max_meta, len(_format_meta(child, is_leaf, total_size)))

        next_prefix = prefix + ("    " if last else "│   ")
        max_name, max_meta = get_max_widths(child, total_size, next_prefix, max_name, max_meta)

    return max_name, max_meta


def print_tree(node, total_size, max_name_width, max_meta_width, prefix=""):
    items = _sorted_items(node)
    for i, (name, child) in enumerate(items):
        last = i == len(items) - 1
        branch = "└── " if last else "├── "
        is_leaf = len(child["children"]) == 0

        name_str = f"{prefix}{branch}{name}"
        meta_str = _format_meta(child, is_leaf, total_size)

        pad_to_meta = (max_name_width - len(name_str)) + 1
        line = f"{name_str}{' ' * pad_to_meta}{meta_str}"

        if is_leaf and "shape" in child:
            shape_str = f"[{', '.join(map(str, child['shape']))}]"
            pad_to_shape = (max_meta_width - len(meta_str)) + 2
            line += f"{' ' * pad_to_shape}{shape_str}"

        print(line)
        print_tree(child, total_size, max_name_width, max_meta_width, prefix + ("    " if last else "│   "))


def print_summary(tensors, total_size):
    """One-line-per-dtype breakdown, largest first, plus the grand total."""
    dtype_sizes = defaultdict(int)
    for info in tensors.values():
        dtype_sizes[info["dtype"]] += info["nbytes"]

    
    print(f"Dtype breakdown {human_size(total_size)} total size:")
    for dtype, size in sorted(dtype_sizes.items(), key=lambda kv: -kv[1]):
        pct = (size / total_size * 100) if total_size else 0.0
        print(f"  {dtype:<20} {human_size(size):>8}  ({pct:4.1f}%)")
    print()


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Explore the tensor hierarchy of a safetensors checkpoint."
    )
    parser.add_argument("--filename", required=True, help="Local safetensors file OR file inside --repo")
    parser.add_argument("--repo", help="HuggingFace repository (if provided, reads from Hub instead of local disk)")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--token", default=None)

    args = parser.parse_args()

    if not args.repo:
        print(f"Reading local file: {args.filename}")
        tensors = read_local_header(args.filename)
    else:
        print(
            f"Reading from Hub: "
            f"{args.repo}/{args.filename} "
            f"(revision={args.revision})"
        )

        tensors = read_hub_header(
            args.repo,
            args.filename,
            revision=args.revision,
            token=args.token,
        )

    total_params = sum(math.prod(info.get("shape", [])) for info in tensors.values() if info.get("shape"))
    print(f"Total parameters: {human_params(total_params)} ({len(tensors)} tensors)\n")

    tree = build_tree(tensors)
    total_size = tree["size"]
    print_summary(tensors, total_size)
    print("Tensor hierarchy")

    # Pass 1: Find the max width required for aligning names and metadata
    max_name_width, max_meta_width = get_max_widths(tree, total_size)

    # Pass 2: Print the tree with column alignment
    print_tree(tree, total_size, max_name_width, max_meta_width)


if __name__ == "__main__":
    main()