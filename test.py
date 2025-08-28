import pdfplumber
import spacy
import os
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd


nlp = spacy.load("en_core_web_sm")
RESUME_DIR = "resumes"  
SKILL_KEYWORDS = [
    "manual testing", "automation testing", "selenium", "qtp", "jira", "testrail",
    "python", "java", "sql", "test case design", "bug tracking", "regression testing",
    "api testing", "postman", "agile", "scrum", "quality assurance", "test planning",
    "unit testing", "load testing", "functional testing", "test automation"
]  
WEIGHTS = {
    "jd_similarity": 0.5,  
    "skills": 0.35,
    "experience": 0.05, 
    "education": 0.1
}


JOB_DESCRIPTION = """
Job Title: Junior QA Engineer (Fresher)
Responsibilities:
- Perform manual testing of web and mobile applications.
- Write and execute test cases using tools like TestRail or Jira.
- Conduct regression, functional, and API testing.
- Collaborate with developers in an Agile environment.
- Learn automation testing using Selenium or similar tools.
Requirements:
- B.E./B.Tech in Computer Science or related field.
- Knowledge of manual testing, test case design, and bug tracking.
- Familiarity with Python, Java, or SQL is a plus.
- Understanding of Agile/Scrum methodologies.
- Strong problem-solving and communication skills.
"""

def extract_text_from_pdf(pdf_path):
    try:
        with pdfplumber.open(pdf_path) as pdf:
            text = ""
            for page in pdf.pages:
                text += page.extract_text() or ""
        return text
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
        return ""


def extract_features(text):
    doc = nlp(text.lower())
    

    skills_found = [skill for skill in SKILL_KEYWORDS if skill in text.lower()]
    skill_score = len(skills_found) / len(SKILL_KEYWORDS) if SKILL_KEYWORDS else 0
    
    experience_years = 0
    experience_pattern = r"(\d+)\s*(?:year|yrs|yr)\s*(?:of\s*)?(?:experience)?"
    matches = re.findall(experience_pattern, text, re.IGNORECASE)
    if matches:
        experience_years = max([int(y) for y in matches])
    
    education_score = 0
    education_keywords = ["bachelor", "b.e.", "b.tech", "master", "m.tech", "phd"]
    for keyword in education_keywords:
        if keyword in text.lower():
            education_score += 1
            if keyword in ["master", "m.tech", "phd"]:
                education_score += 1 
    
    return {
        "skills": skills_found,
        "skill_score": skill_score,
        "experience_years": experience_years,
        "education_score": education_score / len(education_keywords) if education_keywords else 0
    }

def compute_tfidf_and_similarity(documents, jd_text):
    vectorizer = TfidfVectorizer(vocabulary=SKILL_KEYWORDS)
    all_texts = [jd_text.lower()] + [doc.lower() for doc in documents]
    tfidf_matrix = vectorizer.fit_transform(all_texts)
    jd_vector = tfidf_matrix[0]
    resume_vectors = tfidf_matrix[1:]
    similarities = cosine_similarity(jd_vector, resume_vectors).flatten()
    return similarities, resume_vectors.toarray(), vectorizer.get_feature_names_out()


def knn_ranking(resume_vectors, jd_vector, similarities):
    labels = [1 if sim > 0.5 else 0 for sim in similarities] 
    knn = KNeighborsClassifier(n_neighbors=5)
    try:
        knn.fit(resume_vectors, labels)
        scores = knn.predict_proba(resume_vectors)[:, 1]  
        return scores / scores.max() if scores.max() > 0 else scores  
    except ValueError as e:
        print(f"KNN failed: {e}. Falling back to cosine similarity.")
        return similarities


def rank_resumes(resume_dir, job_description, use_knn=False):
    resumes = []
    documents = []
    
    
    for filename in os.listdir(resume_dir):
        if filename.endswith(".pdf"):
            pdf_path = os.path.join(resume_dir, filename)
            text = extract_text_from_pdf(pdf_path)
            if text:
                features = extract_features(text)
                resumes.append({
                    "filename": filename,
                    "text": text,
                    "features": features
                })
                documents.append(text)
                print(f"Resume: {filename}, Extracted Skills: {', '.join(features['skills'])}")
    
    if not resumes:
        print("No valid resumes found.")
        return
    

    similarities, tfidf_matrix, feature_names = compute_tfidf_and_similarity(documents, job_description)
    
  
    ml_scores = knn_ranking(tfidf_matrix, tfidf_matrix[0], similarities) if use_knn else similarities
    

    feature_matrix = []
    for i, resume in enumerate(resumes):
        tfidf_scores = tfidf_matrix[i].mean() if tfidf_matrix[i].sum() > 0 else 0
        features = [
            ml_scores[i], 
            resume["features"]["skill_score"] + tfidf_scores,
            resume["features"]["experience_years"],
            resume["features"]["education_score"]
        ]
        feature_matrix.append(features)
    
 
    scaler = StandardScaler()
    feature_matrix = scaler.fit_transform(feature_matrix)
    
    scores = []
    for features in feature_matrix:
        score = (
            features[0] * WEIGHTS["jd_similarity"] +
            features[1] * WEIGHTS["skills"] +
            features[2] * WEIGHTS["experience"] +
            features[3] * WEIGHTS["education"]
        )
        scores.append(score)
    
    ranked_resumes = [
        (resume["filename"], score, resume["features"]["skills"], ml_scores[i], "Relevant" if ml_scores[i] > 0.5 else "Not Relevant")
        for i, (resume, score) in enumerate(zip(resumes, scores))
    ]
    ranked_resumes.sort(key=lambda x: x[1], reverse=True)
    
    print("\nRanked Resumes:")
    print(f"{'Rank':<5} {'Filename':<30} {'Score':<10} {'JD Similarity':<12} {'Class':<12} {'Skills':<50}")
    print("-" * 122)
    for i, (filename, score, skills, similarity, label) in enumerate(ranked_resumes, 1):
        print(f"{i:<5} {filename:<30} {score:.4f} {similarity:.4f} {label:<12} {', '.join(skills)}")
    
    df = pd.DataFrame([
        {"Rank": i, "Filename": filename, "Score": score, "JD Similarity": similarity, "Class": label, "Skills": ", ".join(skills)}
        for i, (filename, score, skills, similarity, label) in enumerate(ranked_resumes, 1)
    ])
    df.to_csv("resume_rankings.csv", index=False)
    print("\nResults saved to resume_rankings.csv")

if __name__ == "__main__":
    rank_resumes(RESUME_DIR, JOB_DESCRIPTION, use_knn=False)