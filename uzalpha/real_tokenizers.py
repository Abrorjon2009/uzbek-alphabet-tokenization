"""How production LLM tokenizers handle the four ways people type Oʻ.

Each tokenizer is loaded inside try/except: if one is unavailable (gated,
offline, renamed), it is skipped and the rest still run.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Callable

from .normalize import APOSTROPHE_VARIANTS, to_condition, with_variant

# name -> loader returning (encode_fn, pieces_fn)
HF_MODELS = {
    "Llama 3.1": "NousResearch/Meta-Llama-3.1-8B",
    "Qwen 2.5": "Qwen/Qwen2.5-7B",
    "Gemma 2": "unsloth/gemma-2-2b",
    "mT5": "google/mt5-small",
    "BLOOM": "bigscience/bloom-560m",
}
TIKTOKEN_ENCODINGS = {
    "GPT-4o": "o200k_base",
    "GPT-4": "cl100k_base",
}


@lru_cache(maxsize=1)
def _load_all() -> dict[str, tuple[Callable[[str], list[int]], Callable[[str], list[str]]]]:
    loaded = {}
    try:
        import tiktoken

        for name, enc_name in TIKTOKEN_ENCODINGS.items():
            try:
                enc = tiktoken.get_encoding(enc_name)

                def pieces(t, enc=enc):
                    return [enc.decode_single_token_bytes(i).decode("utf-8", "replace") for i in enc.encode(t)]

                loaded[name] = (enc.encode, pieces)
            except Exception as e:  # noqa: BLE001
                print(f"skip {name}: {e}")
    except ImportError:
        print("tiktoken not installed: skipping GPT tokenizers")

    try:
        from transformers import AutoTokenizer

        for name, repo in HF_MODELS.items():
            try:
                tok = AutoTokenizer.from_pretrained(repo)

                def encode(t, tok=tok):
                    return tok.encode(t, add_special_tokens=False)

                def pieces(t, tok=tok):
                    ids = tok.encode(t, add_special_tokens=False)
                    return [tok.decode([i]) for i in ids]

                loaded[name] = (encode, pieces)
            except Exception as e:  # noqa: BLE001
                print(f"skip {name}: {e}")
    except ImportError:
        print("transformers not installed: skipping Hugging Face tokenizers")
    return loaded


def spelling_table(word: str = "Oʻzbekiston"):
    """Token pieces for one word written five ways, for every tokenizer."""
    import pandas as pd

    forms = {v: with_variant(word, v) for v in APOSTROPHE_VARIANTS}
    forms["new_alphabet"] = to_condition(word, "new")
    rows = []
    for tok_name, (encode, pieces) in _load_all().items():
        for form_name, form in forms.items():
            p = pieces(form)
            rows.append({"tokenizer": tok_name, "spelling": form_name, "text": form,
                         "n_tokens": len(p), "pieces": " | ".join(p)})
    return pd.DataFrame(rows)


def corpus_table(lines: list[str]):
    """Tokens per word on the same text in each spelling, for every tokenizer."""
    import pandas as pd

    n_words = sum(len(l.split()) for l in lines)
    texts = {v: [with_variant(l, v) for l in lines] for v in APOSTROPHE_VARIANTS}
    texts["new_alphabet"] = [to_condition(l, "new") for l in lines]
    rows = []
    for tok_name, (encode, _) in _load_all().items():
        for form_name, ls in texts.items():
            n_tok = sum(len(encode(l)) for l in ls)
            rows.append({"tokenizer": tok_name, "spelling": form_name,
                         "tokens": n_tok, "fertility": n_tok / n_words})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    base = df[df.spelling == "turned_comma"].set_index("tokenizer")["tokens"]
    df["vs_correct_pct"] = 100 * (df["tokens"] / df["tokenizer"].map(base) - 1)
    return df
