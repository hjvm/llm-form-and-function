"""Is b = 0.82 the COCA determiner bias? Extract singular a/the + noun pairs from a random sample of COCA
passages (spoken, fiction, newspaper; the three genres in data/COCA) with the paper's extractor, and compute
the paper's bias (per-noun dominant share summed over nouns / tokens) per genre and pooled, plus how it
changes with sample size S (bias falls as S grows). Run from the repo root; data/COCA is not in git."""
import sys, glob, random; sys.path.insert(0, "src")
import numpy as np, pandas as pd
import spacy
PER_GENRE = int(sys.argv[1]) if len(sys.argv) > 1 else 150
random.seed(0)
nlp = spacy.load("en_core_web_sm", disable=["ner"])
def extract(lines):  # same rule as determiner.sites (paper's site extractor): a/an/the + singular common noun, <=1 word between
    out = []
    for doc in nlp.pipe(lines, batch_size=50):
        for ch in doc.noun_chunks:
            d = ch[0]
            if d.pos_ == "DET" and d.lower_ in ("a", "an", "the") and 0 <= ch.root.i - d.i - 1 <= 1 \
                    and ch.root.pos_ == "NOUN" and "Sing" in ch.root.morph.get("Number"):
                out.append(("a" if d.lower_ in ("a", "an") else "the") + " " + ch.root.lemma_.lower())
    return out
def bias(pairs):
    d = pd.Series(pairs).str.split(" ", n=1, expand=True); c = pd.crosstab(d[1], d[0])
    return c.max(axis=1).sum() / c.values.sum(), int(c.values.sum()), len(c)
rows, allp = [], []
for g in ["spoken_kde", "fiction_awq", "newspaper_lsp"]:
    lines = [l for f in sorted(glob.glob(f"data/COCA/text_{g}/*.txt")) for l in open(f, errors="ignore") if len(l) > 200]
    samp = [l[:20000] for l in random.sample(lines, PER_GENRE)]  # ponytail: cap passage length so spaCy stays fast
    p = extract(samp); allp += p
    b, S, N = bias(p); rows.append(dict(genre=g, passages=PER_GENRE, S=S, N=N, bias=b)); print(rows[-1], flush=True)
b, S, N = bias(allp); rows.append(dict(genre="pooled", passages=3 * PER_GENRE, S=S, N=N, bias=b))
rng = np.random.default_rng(0)
for s in [1000, 2000, 5000, 10000, 20000, 50000, 100000]:  # bias at child-sized samples (random subsets of the pooled pairs)
    if s < len(allp):
        bs = [bias(list(rng.choice(allp, s, replace=False)))[0] for _ in range(20)]
        rows.append(dict(genre=f"pooled, random S={s} (mean of 20)", passages=3 * PER_GENRE, S=s, N=np.nan, bias=float(np.mean(bs))))
r = pd.DataFrame(rows); print(r.round(4).to_string()); r.to_csv("results/fixed_bias/coca_bias.csv", index=False)
