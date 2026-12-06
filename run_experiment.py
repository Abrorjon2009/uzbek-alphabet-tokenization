"""Run the full experiment and write results/ and figures/.

Examples
--------
Full run (Colab, about 1 to 2 hours on CPU):
    python run_experiment.py --preset full

Quick run (about 10 minutes):
    python run_experiment.py --preset quick

Offline smoke test on a local file:
    python run_experiment.py --preset smoke --local-file sample.txt --skip-real
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from uzalpha import plots
from uzalpha.data import count_words, load_samples
from uzalpha.normalize import CONDITIONS, to_condition
from uzalpha.tokenizers_exp import train

PRESETS = {
    # family -> vocab sizes
    "full": {
        "spm": [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072],
        "spm_noscript": [4096, 16384, 65536],
        "bytelevel": [4096, 16384, 65536],
    },
    "quick": {
        "spm": [1024, 4096, 16384],
        "spm_noscript": [4096, 16384],
        "bytelevel": [4096, 16384],
    },
    "smoke": {
        "spm": [300, 600],
        "spm_noscript": [300],
        "bytelevel": [400],
    },
}
CHARS = {
    "full": (60_000_000, 3_000_000, 3_000_000),
    "quick": (15_000_000, 1_000_000, 1_000_000),
    "smoke": (10**9, 10**9, 10**9),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=PRESETS, default="quick")
    ap.add_argument("--local-file", default=None)
    ap.add_argument("--skip-real", action="store_true", help="skip production LLM tokenizers")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    train_c, test_c, ood_c = CHARS[args.preset]
    data = load_samples(train_c, test_c, ood_c, local_file=args.local_file)
    print({k: len(v) for k, v in data.items()}, "lines loaded")

    # same text in each condition
    texts = {
        split: {c: [to_condition(l, c) for l in lines] for c in CONDITIONS}
        for split, lines in data.items()
    }
    words = {split: count_words(texts[split]["old"]) for split in ("test", "ood")}

    rows = []
    for family, sizes in PRESETS[args.preset].items():
        conditions = CONDITIONS if family == "spm" else ("old", "old_apostrophe", "new")
        for size in sizes:
            for cond in conditions:
                tok = train(texts["train"][cond], family, size)
                for split in ("test", "ood"):
                    n = tok.count_tokens(texts[split][cond])
                    rows.append({"family": family, "vocab_size": size, "condition": cond,
                                 "split": split, "tokens": n, "words": words[split],
                                 "fertility": n / words[split]})
                print(f"{family:12s} {size:>7d} {cond:8s} done  ({time.time() - t0:.0f}s)")
                if family == "spm" and size == max(sizes):
                    ex = "Oʻzbekiston Respublikasi toʻgʻrisida qonun"
                    (out / "results" / f"pieces_{cond}.txt").write_text(
                        " | ".join(tok.pieces(to_condition(ex, cond))), encoding="utf-8")

    df = pd.DataFrame(rows)
    df.to_csv(out / "results" / "sweep.csv", index=False)

    for family in df.family.unique():
        for split in ("test", "ood"):
            plots.plot_fertility(df, family, split, out / "figures" / f"fertility_{family}_{split}.png")
    plots.plot_savings(df, out / "figures" / "savings.png")

    summary = {}
    for (family, split), d in df.groupby(["family", "split"]):
        piv = d.pivot_table(index="vocab_size", columns="condition", values="tokens")
        s = {}
        for cond in ("old_apostrophe", "og_only", "new"):
            if cond in piv:
                s[cond] = {int(v): round(100 * (1 - piv.loc[v, cond] / piv.loc[v, "old"]), 2) for v in piv.index}
        summary[f"{family}/{split}"] = s

    if not args.skip_real:
        from uzalpha import real_tokenizers as rt

        sp = rt.spelling_table()
        sp.to_csv(out / "results" / "real_spellings.csv", index=False)
        rc = rt.corpus_table(data["test"][:3000])
        rc.to_csv(out / "results" / "real_corpus.csv", index=False)
        plots.plot_real(rc, out / "figures" / "real_tokenizers.png")
        if not rc.empty:
            summary["real_tokenizers_pct_vs_correct"] = (
                rc.pivot_table(index="tokenizer", columns="spelling", values="vs_correct_pct").round(2).to_dict()
            )

    (out / "results" / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
