#!/usr/bin/env python3
"""
safetensors_merger.py

Download split safetensors files from a HuggingFace repository 
and merge them into a single, unified .safetensors file.

This script recalculates header offsets and streams the raw byte 
data to disk to prevent out-of-memory (OOM) errors.
"""

import argparse
import json
import os
import re
import struct
from huggingface_hub import list_repo_files, hf_hub_download

# -----------------------------------------------------------------------------
# File Handling & Header Parsing
# -----------------------------------------------------------------------------

def read_local_header(filename):
    """Reads the 8-byte size and the JSON header from a local safetensors file."""
    with open(filename, "rb") as f:
        header_size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_size))
    return header_size, header

def download_split_files(repo_id, directory, revision, token):
    """Finds and downloads all split safetensors files from the repo."""
    print(f"Fetching file list for {repo_id}...")
    all_files = list_repo_files(repo_id=repo_id, revision=revision, token=token)
    
    # If directory is '.', treat it as the root directory
    dir_prefix = "" if directory in [".", "/", ""] else f"{directory.rstrip('/')}/"
    
    # Regex to match files like "model-00001-of-00004.safetensors"
    pattern = re.compile(rf"^{re.escape(dir_prefix)}.*-\d{{5}}-of-\d{{5}}\.safetensors$")
    
    split_files = [f for f in all_files if pattern.match(f)]
    split_files.sort()
    
    if not split_files:
        raise ValueError(f"No split safetensors files found in {repo_id} at directory '{directory}'")
    
    print(f"Found {len(split_files)} split files. Starting download...")
    
    local_paths = []
    for i, file in enumerate(split_files):
        print(f"  [{i+1}/{len(split_files)}] Downloading {file}...")
        local_path = hf_hub_download(
            repo_id=repo_id,
            filename=file,
            revision=revision,
            token=token
        )
        local_paths.append(local_path)
        
    return local_paths

# -----------------------------------------------------------------------------
# Core Merging Logic
# -----------------------------------------------------------------------------

def merge_safetensors(local_paths, output_file):
    """Recalculates offsets and streams data into a single file."""
    print("\nMerging metadata and calculating new tensor offsets...")
    
    unified_header = {}
    unified_metadata = {}
    current_data_offset = 0
    
    # Keep track of how much data belongs to each file to stream later
    file_mappings = []

    for path in local_paths:
        orig_header_size, header = read_local_header(path)
        
        # Extract and merge global metadata
        if "__metadata__" in header:
            unified_metadata.update(header.pop("__metadata__"))
            
        file_shift = current_data_offset
        max_end_for_file = 0
        
        # Shift data_offsets for the unified file
        for tensor_name, info in header.items():
            start, end = info["data_offsets"]
            new_start = start + file_shift
            new_end = end + file_shift
            
            info["data_offsets"] = [new_start, new_end]
            unified_header[tensor_name] = info
            
            if end > max_end_for_file:
                max_end_for_file = end
                
        file_mappings.append({
            "path": path,
            "orig_header_size": orig_header_size,
            "data_length": max_end_for_file
        })
        
        current_data_offset += max_end_for_file

    if unified_metadata:
        unified_header["__metadata__"] = unified_metadata

    # Convert unified header to JSON bytes
    header_json = json.dumps(unified_header).encode("utf-8")
    
    # Safetensors standard: pad header with spaces so length is a multiple of 8
    padding = 8 - (len(header_json) % 8)
    if padding == 8:
        padding = 0
    header_json += b" " * padding
    header_size = len(header_json)

    print(f"Writing unified file to '{output_file}'...")
    
    with open(output_file, "wb") as out_f:
        # 1. Write new 8-byte header size
        out_f.write(struct.pack("<Q", header_size))
        
        # 2. Write padded JSON header
        out_f.write(header_json)
        
        # 3. Stream raw tensor data from chunks
        for i, mapping in enumerate(file_mappings):
            print(f"  -> Appending data from chunk {i+1}/{len(file_mappings)}...")
            with open(mapping["path"], "rb") as in_f:
                # Seek past the original 8-byte length indicator and the original JSON header
                in_f.seek(8 + mapping["orig_header_size"])
                
                bytes_left = mapping["data_length"]
                chunk_size = 1024 * 1024 * 16  # 16 MB chunks
                
                while bytes_left > 0:
                    read_size = min(chunk_size, bytes_left)
                    data = in_f.read(read_size)
                    if not data:
                        break
                    out_f.write(data)
                    bytes_left -= len(data)

    print("\nMerge complete! Unified file created successfully.")

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Download and merge split safetensors files from HuggingFace."
    )

    parser.add_argument("--repo", required=True, help="HuggingFace repository (e.g., 'mistralai/Mistral-7B-v0.1')")
    parser.add_argument("--dir", default=".", help="Directory inside the repo where files are located. Use '.' for root.")
    parser.add_argument("--out", default="model.safetensors", help="Output filename for the merged safetensors.")
    parser.add_argument("--revision", default="main", help="Branch or commit revision.")
    parser.add_argument("--token", default=None, help="HuggingFace API token (for gated/private models).")

    args = parser.parse_args()

    # Step 1: Discover and Download
    local_paths = download_split_files(
        repo_id=args.repo,
        directory=args.dir,
        revision=args.revision,
        token=args.token
    )

    # Step 2: Merge 
    merge_safetensors(local_paths, args.out)

if __name__ == "__main__":
    main()