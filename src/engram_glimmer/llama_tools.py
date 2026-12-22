"""Thin wrappers around llama.cpp command-line tools."""

from __future__ import annotations

import json
import subprocess


def tokenize_file(llama_tokenize: str, model: str, path: str) -> list[int]:
    """Token ids of a text file, as plain text: no BOS, no special-token parsing, no escapes."""
    out = subprocess.run(
        [llama_tokenize, "-m", model, "-f", path, "--ids", "--no-bos", "--no-parse-special", "--no-escape",
         "--log-disable"],
        check=True, capture_output=True, text=True,
    ).stdout
    return json.loads(out[out.index("[") : out.rindex("]") + 1])
