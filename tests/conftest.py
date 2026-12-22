import os

import pytest

MODELS = os.environ.get("ENGRAM_GLIMMER_MODELS", os.path.expanduser("~/models"))
DONOR_SHARD1 = os.path.join(
    MODELS, "DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf"
)
ENGRAM_FILE = os.path.join(
    MODELS, "DeepSeek-V4.1-Flash-1214-GGUF/engram/DeepSeek-V4.1-Flash-1214-engram-IQ4_NL.gguf_file"
)
DONOR_TOKENIZER = os.path.join(MODELS, "DeepSeek-V4.1-Flash-1214/tokenizer.json")


def _need(path):
    if not os.path.exists(path):
        pytest.skip(f"missing {path}")
    return path


@pytest.fixture(scope="session")
def donor_shard1():
    return _need(DONOR_SHARD1)


@pytest.fixture(scope="session")
def engram_file():
    return _need(ENGRAM_FILE)


@pytest.fixture(scope="session")
def donor_tokenizer_json():
    return _need(DONOR_TOKENIZER)

DONOR_VOCAB_GGUF = os.path.join(MODELS, "DeepSeek-V4.1-Flash-1214-GGUF/vocab-only/DeepSeek-V4.1-Flash-1214-vocab.gguf")


@pytest.fixture(scope="session")
def donor_tokenizer(donor_tokenizer_json):
    from engram_glimmer.bridge import DonorTokenizer

    return DonorTokenizer(donor_tokenizer_json, _need(DONOR_VOCAB_GGUF))
