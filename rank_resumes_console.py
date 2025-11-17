import argparse
import os
import re
import tempfile
from pathlib import Path
from typing import List, Dict

from tqdm import tqdm
import pandas as pd
import numpy as np

import docx
from pdfminer.high_level import extract_text as pdf_extract_text

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_RESUMES_FOLDER = "resumes"
DEFAULT_OUT_XLSX = "ranked_resumes.xlsx"
TFIDF_MAX_FEATURES = 5000
TFIDF_NGRAM = (1, 2)
DEFAULT_SKILL_WEIGHT = 0.20
DEFAULT_TOP_K = 10
SNIPPET_CHARS = 300

TOKEN_RE = re.compile(r"\b[a-zA-Z]+\b")

JOB_DESCRIPTION = """
Java Backend Developer Intern
We are looking for a passionate and motivated final-year BE student to join us as a Java Backend Developer Intern. 
In this role, you will work on backend development using Java, Spring Boot, REST APIs, MySQL/PostgreSQL, and Git while helping build scalable and reliable systems. 
You will assist in writing efficient code, integrating APIs, optimizing performance, and troubleshooting backend issues. 
The role also involves working with OOP concepts, basic data structures, debugging, and version control. 
This internship offers hands-on experience with real-world backend projects and is ideal for candidates eager to strengthen their technical skills and learn industry-standard development practices.
Role: Intern – Full Time
"""

def ensure_nltk():
    for r in ["punkt", "stopwords", "wordnet", "omw-1.4"]:
        try:
            nltk.data.find(r)
        except LookupError:
            nltk.download(r, quiet=True)

ensure_nltk()
STOPWORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

def extract_text_from_pdf(path: Path) -> str:
    try:
        return pdf_extract_text(str(path)) or ""
    except:
        return ""

def extract_text_from_docx(path: Path) -> str:
    try:
        doc = docx.Document(str(path))
        return "\n".join([p.text for p in doc.paragraphs if p.text])
    except:
        return ""

def extract_text_from_txt(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except:
        return ""

def extract_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return extract_text_from_pdf(path)
    elif ext in [".docx", ".doc"]:
        return extract_text_from_docx(path)
    elif ext == ".txt":
        return extract_text_from_txt(path)
    return extract_text_from_txt(path)

def preprocess_text(text: str) -> str:
    tokens = TOKEN_RE.findall(text.lower())
    return " ".join(LEMMATIZER.lemmatize(t) for t in tokens if t not in STOPWORDS and len(t) > 1)

def derive_skills_from_jd(job_text: str, top_n: int = 40) -> List[str]:
    pre = preprocess_text(job_text)
    vect = TfidfVectorizer(ngram_range=(1, 2), max_features=500)
    X = vect.fit_transform([pre])
    feats = np.array(vect.get_feature_names_out())
    return [t for t in feats if len(t) > 1][:top_n]

def match_skills(skills: List[str], text: str) -> List[str]:
    text_low = " " + preprocess_text(text) + " "
    out = []
    for s in skills:
        s2 = " " + " ".join(TOKEN_RE.findall(s.lower())) + " "
        if s2.strip() and s2.strip() in text_low:
            out.append(s)
    return sorted(set(out))

def load_resumes(folder: Path) -> List[Dict]:
    resumes = []
    for p in sorted(folder.iterdir()):
        if p.is_file():
            raw = extract_text(p)
            resumes.append({
                "path": p.name,
                "fullpath": str(p.resolve()),
                "raw": raw,
                "pre": preprocess_text(raw),
            })
    return resumes

def compute_scores(job_text: str, resumes: List[Dict], skill_weight: float) -> List[Dict]:
    jd_pre = preprocess_text(job_text)
    corpus = [jd_pre] + [r["pre"] for r in resumes]

    vect = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM,
        min_df=1,
        max_df=0.85,
    )
    X = vect.fit_transform(corpus)
    jd_vec = X[0]
    res_vecs = X[1:]
    cosine_scores = cosine_similarity(jd_vec, res_vecs).flatten()

    skills = derive_skills_from_jd(job_text)

    ranked = []
    for i, r in enumerate(resumes):
        cosine_score = float(cosine_scores[i])
        matched = match_skills(skills, r["raw"])
        skill_ratio = len(matched) / len(skills) if skills else 0
        w = float(skill_weight)
        final_score = (1 - w) * cosine_score + w * skill_ratio

        out = r.copy()
        out.update({
            "cosine_score": cosine_score,
            "skill_ratio": skill_ratio,
            "matched_skills": matched,
            "score": float(final_score),
        })
        ranked.append(out)

    ranked = sorted(ranked, key=lambda x: (x["score"], x["cosine_score"]), reverse=True)
    for idx, r in enumerate(ranked, start=1):
        r["rank"] = idx
    return ranked

def snippet(text: str, chars=SNIPPET_CHARS):
    t = text.strip().replace("\r", " ").replace("\n", " ")
    return (t[:chars] + "...") if len(t) > chars else t

def main():
    ap = argparse.ArgumentParser(description="Console TF-IDF resume ranking")
    ap.add_argument("--resumes", default=DEFAULT_RESUMES_FOLDER)
    ap.add_argument("--out", default=DEFAULT_OUT_XLSX)
    ap.add_argument("--skill-weight", type=float, default=DEFAULT_SKILL_WEIGHT)
    ap.add_argument("--top", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--jd-file")
    args = ap.parse_args()

    jd_text = JOB_DESCRIPTION
    if args.jd_file and Path(args.jd_file).exists():
        jd_text = Path(args.jd_file).read_text(encoding="utf-8", errors="ignore")

    resumes = load_resumes(Path(args.resumes))
    if not resumes:
        print("No resumes found.")
        return

    ranked = compute_scores(jd_text, resumes, skill_weight=args.skill_weight)

    rows = []
    for r in ranked:
        rows.append({
            "rank": r["rank"],
            "filename": r["path"],
            "fullpath": r["fullpath"],
            "score": r["score"],
            "cosine_score": r["cosine_score"],
            "skill_ratio": r["skill_ratio"],
            "matched_skills": ";".join(r["matched_skills"]),
            "snippet": snippet(r["raw"], 400),
        })

    df = pd.DataFrame(rows).sort_values("rank")

    with pd.ExcelWriter(args.out, engine="xlsxwriter") as w:
        df.to_excel(w, index=False, sheet_name="ranked")
        ws = w.sheets["ranked"]
        for i, col in enumerate(df.columns):
            width = max(df[col].astype(str).map(len).max(), len(col)) + 2
            ws.set_column(i, i, min(width, 60))

    print(f"Saved: {args.out}\n")
    for r in ranked[:args.top]:
        print(f"{r['rank']:2d}. {r['path']}  score={r['score']:.4f}")
        if r["matched_skills"]:
            print("     skills:", ", ".join(r["matched_skills"]))
        print("     snippet:", snippet(r["raw"], 220))
        print()

if __name__ == "__main__":
    main()
