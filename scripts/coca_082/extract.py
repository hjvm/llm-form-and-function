"""Extract D×N pairs from a random sample of whole COCA passages, keeping genre, year file and passage id, under two
rules: 'paper' (the paper's site extractor: a/an/the + singular common NOUN lemma, <=1 intervener) and 'nb2024'
(the 2024 extract_det-n_pairs.ipynb COCA cell: extract_pairs([doc]) with default max_skip=-1, NOUN or PROPN,
singular, last noun of the chunk, lower-cased surface form). Run from the repo root; data/COCA is not in git."""
import sys, glob, random, re
import pandas as pd, spacy
PER_GENRE = int(sys.argv[1]); random.seed(1)
nlp = spacy.load("en_core_web_sm", disable=["ner"]); nlp.max_length = 3_000_000
ID = re.compile(r"##(\d+)")
def paper(ch):
    d = ch[0]
    if d.pos_ == "DET" and d.lower_ in ("a", "an", "the") and 0 <= ch.root.i - d.i - 1 <= 1 \
            and ch.root.pos_ == "NOUN" and "Sing" in ch.root.morph.get("Number"):
        return ("a" if d.lower_ in ("a", "an") else "the"), ch.root.lemma_.lower()
def nb2024(ch):  # transcription of the notebook's extract_pairs, max_skip=-1
    if len(ch.text.split()) < 2: return None
    det, noun, found_d, found_n = None, None, False, False
    for t in ch:
        if not found_d:
            if t.pos_ == "DET" and t.lemma_ in ("a", "an", "the"):
                det, found_d = ("a" if t.lemma_ == "an" else t.lemma_), True
            continue
        if t.pos_ in ("NOUN", "PROPN"):
            if "Sing" in t.morph.get("Number"): noun, found_n = t.text.lower(), True
            else: found_n = False
    return (det, noun) if found_d and found_n else None
rows = []
for g in ["spoken_kde", "fiction_awq", "newspaper_lsp"]:
    P = [(f.split("/")[-1][:-4], l) for f in sorted(glob.glob(f"data/COCA/text_{g}/*.txt")) for l in open(f, errors="ignore") if ID.match(l)]
    samp = random.sample(P, PER_GENRE)
    for (fname, l), doc in zip(samp, nlp.pipe((l for _, l in samp), batch_size=8)):
        pid = ID.match(l).group(1)
        for ch in doc.noun_chunks:
            for rule, fn in (("paper", paper), ("nb2024", nb2024)):
                r = fn(ch)
                if r and r[1]: rows.append((g, fname, pid, rule, *r))
    print(g, len(rows), flush=True)
pd.DataFrame(rows, columns=["genre", "file", "passage", "rule", "det", "noun"]).to_csv(f"results/coca_082/pairs_{PER_GENRE}.csv.gz", index=False)
