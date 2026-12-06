"""Train BPE tokenizers and count tokens.

Three tokenizer families are supported:

* ``spm``         - SentencePiece BPE with default settings. Its default
                    ``split_by_unicode_script=True`` treats ʻ (Unicode script
                    "Common") as a boundary, so Oʻ is cut into "O" + "ʻ".
                    This is the setup that reproduces the original analysis.
* ``spm_noscript``- SentencePiece BPE with ``split_by_unicode_script=False``.
* ``bytelevel``   - GPT-style byte-level BPE (Hugging Face ``tokenizers``),
                    the family used by GPT-4o, Llama 3 and Qwen.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

FAMILIES = ("spm", "spm_noscript", "bytelevel")


@dataclass
class Trained:
    family: str
    vocab_size: int
    obj: object

    def count_tokens(self, lines: list[str]) -> int:
        if self.family.startswith("spm"):
            return sum(len(ids) for ids in self.obj.encode(lines))
        return sum(len(e.ids) for e in self.obj.encode_batch(lines))

    def pieces(self, text: str) -> list[str]:
        if self.family.startswith("spm"):
            return self.obj.encode(text, out_type=str)
        enc = self.obj.encode(text)
        # show readable text for each byte-level token
        return [text[s:e] for s, e in enc.offsets]


def train(lines: list[str], family: str, vocab_size: int, workdir: str | None = None) -> Trained:
    workdir = workdir or tempfile.mkdtemp(prefix="uzalpha_")
    if family.startswith("spm"):
        import sentencepiece as spm

        corpus = Path(workdir) / "corpus.txt"
        corpus.write_text("\n".join(lines), encoding="utf-8")
        prefix = str(Path(workdir) / f"{family}_{vocab_size}")
        spm.SentencePieceTrainer.train(
            input=str(corpus),
            model_prefix=prefix,
            vocab_size=vocab_size,
            model_type="bpe",
            character_coverage=0.9999,
            split_by_unicode_script=(family == "spm"),
            hard_vocab_limit=False,
            input_sentence_size=2_000_000,
            shuffle_input_sentence=True,
            num_threads=os.cpu_count() or 2,
            minloglevel=2,
        )
        return Trained(family, vocab_size, spm.SentencePieceProcessor(model_file=prefix + ".model"))

    if family == "bytelevel":
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tok.train_from_iterator(lines, trainer=trainer)
        return Trained(family, vocab_size, tok)

    raise ValueError(f"unknown family: {family!r}")
