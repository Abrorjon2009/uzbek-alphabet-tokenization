"""Loading and preparing text samples.

Books (in-domain): tahrirchi/uz-books-v2, split "lat".
News (out-of-domain): tahrirchi/uz-crawl, split "news".

Both are streamed, so only the requested amount of text is downloaded.
"""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Iterable, Iterator

MAX_LINE_CHARS = 2000  # SentencePiece has a per-line length limit


def _chunk_lines(text: str) -> Iterator[str]:
    """Split a document into lines no longer than MAX_LINE_CHARS."""
    for line in text.split("\n"):
        line = re.sub(r"\s+", " ", line).strip()
        while len(line) > MAX_LINE_CHARS:
            cut = line.rfind(" ", 0, MAX_LINE_CHARS)
            cut = cut if cut > 0 else MAX_LINE_CHARS
            yield line[:cut]
            line = line[cut:].strip()
        if len(line) >= 20:
            yield line


def _take_chars(docs: Iterable[str], budget: int) -> list[str]:
    out, used = [], 0
    for doc in docs:
        for line in _chunk_lines(doc):
            out.append(line)
            used += len(line)
            if used >= budget:
                return out
    return out


def stream_hf(name: str, split: str, skip_docs: int = 0) -> Iterator[str]:
    from datasets import load_dataset

    ds = load_dataset(name, split=split, streaming=True)
    for i, row in enumerate(ds):
        if i < skip_docs:
            continue
        yield row["text"]


def load_samples(
    train_chars: int = 60_000_000,
    test_chars: int = 3_000_000,
    ood_chars: int = 3_000_000,
    local_file: str | None = None,
    seed: int = 0,
) -> dict[str, list[str]]:
    """Return {"train", "test", "ood"} lists of lines.

    Train and test come from different books (no book appears in both).
    With ``local_file`` (one document per blank-line-separated block) the
    pipeline runs offline, which is used for the smoke test.
    """
    if local_file:
        blocks = Path(local_file).read_text(encoding="utf-8").split("\n\n")
        random.Random(seed).shuffle(blocks)
        n = len(blocks)
        return {
            "train": _take_chars(blocks[: int(n * 0.8)], train_chars),
            "test": _take_chars(blocks[int(n * 0.8): int(n * 0.9)], test_chars),
            "ood": _take_chars(blocks[int(n * 0.9):], ood_chars),
        }

    books = stream_hf("tahrirchi/uz-books-v2", "lat")
    train = _take_chars(books, train_chars)
    # continue the same stream: the next books are unseen during training
    test = _take_chars(books, test_chars)
    ood = _take_chars(stream_hf("tahrirchi/uz-crawl", "news"), ood_chars)
    return {"train": train, "test": test, "ood": ood}


def count_words(lines: list[str]) -> int:
    return sum(len(line.split()) for line in lines)
