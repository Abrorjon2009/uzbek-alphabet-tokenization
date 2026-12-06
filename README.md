# Does the new Uzbek alphabet make language models cheaper?

On 21 October 2026, Uzbekistan adopted a revised Latin alphabet that takes effect on 22 April 2027. Four letters change: **Oʻ → Ö, Gʻ → Ğ, Sh → Ş, Ch → Ç**. This repository measures how that change affects tokenization, which is the first step of every language model.

> **Credit.** This project starts as a replication of an analysis by **Kilichbek** ([@kilich_bek_blog](https://t.me/equilibrium424/673)). He trained BPE tokenizers on Uzbek books in the old and new alphabets and found that the new alphabet needs about **14% fewer tokens**, almost entirely because of Ö and Ğ. I reproduce his setup from his description and extend it with the questions below. Any mistakes in the replication are mine.

## Questions

1. **Replication.** Does the ~14% saving hold when the experiment is rerun independently?
2. **Is it the alphabet or the tokenizer?** The original result comes from SentencePiece's default `split_by_unicode_script=True`. The mark ʻ (U+02BB) belongs to the Unicode script *Common*, so SentencePiece never merges it with the Latin letter before it, and `Oʻzbekiston` becomes `O | ʻ | zbekiston`. Does the saving survive with script splitting turned off, and with GPT-style byte-level BPE?
3. **What do people actually type?** The official character is ʻ (U+02BB), but standard keyboards have no key for it, so most people type `'`, `‘` or `` ` ``. How much does the choice of character change token counts in production tokenizers (GPT-4o, GPT-4, Llama 3.1, Qwen 2.5, Gemma 2, mT5, BLOOM)?

## Setup

| | |
|---|---|
| Training text | [tahrirchi/uz-books-v2](https://huggingface.co/datasets/tahrirchi/uz-books-v2), split `lat` (60M characters in the full preset) |
| In-domain test | held-out books from the same dataset (3M characters, no overlap with training books) |
| Out-of-domain test | [tahrirchi/uz-crawl](https://huggingface.co/datasets/tahrirchi/uz-crawl), split `news` (3M characters) |
| Vocabulary sizes | 1,024 to 131,072 (SentencePiece); 4,096 to 65,536 (other families) |
| Metric | fertility = tokens per word; saving = % fewer tokens than the old alphabet |

**Text conditions** (the same text, converted by `uzalpha/normalize.py`):

| Condition | Oʻ/Gʻ written as | Sh/Ch written as |
|---|---|---|
| `old` | O + ʻ (U+02BB, official) | Sh, Ch |
| `old_apostrophe` | O + ' (U+0027, what most people type) | Sh, Ch |
| `og_only` | Ö, Ğ | Sh, Ch |
| `new` | Ö, Ğ | Ş, Ç |

Before conversion, every apostrophe-like mark after O/G in the corpus is normalized to ʻ, because the source data mixes several characters.

**Tokenizer families**: `spm` (SentencePiece BPE, default settings, the replication), `spm_noscript` (SentencePiece with `split_by_unicode_script=False`), and `bytelevel` (Hugging Face byte-level BPE, the family behind GPT-4o, Llama 3 and Qwen).

## Results

*To be filled in after the full run.* See `results/summary.json` and `figures/`.

## How to run

In Google Colab, open `notebooks/run_in_colab.ipynb`, or:

```bash
pip install -r requirements.txt
python -m pytest -q tests            # checks the alphabet conversion
python run_experiment.py --preset quick   # about 15 minutes
python run_experiment.py --preset full    # 1 to 3 hours on CPU
```

Outputs: `results/sweep.csv` (every tokenizer, condition and vocabulary size), `results/real_spellings.csv` and `results/real_corpus.csv` (production tokenizers), `results/summary.json`, and figures in `figures/`.

## Limitations

- Tokenizers are trained on tens of millions of characters, not web-scale data. Absolute fertility values will differ from production tokenizers; the comparison between alphabets is the point.
- Converting `sh → ş` and `ch → ç` by simple replacement also changes foreign words such as English names. This affects all conditions in the same text and is small.
- Fewer tokens means cheaper and faster processing. It does not by itself mean a model understands Uzbek better; that needs training and evaluating real models.
- The books corpus is OCR output and contains noise.

## License

Code: MIT. Data belongs to its owners: uz-books-v2 (MIT) and uz-crawl, both by [Tahrirchi](https://huggingface.co/tahrirchi).

## Author

Abrorjon Qodiraliyev, Namangan Presidential School, Uzbekistan.
