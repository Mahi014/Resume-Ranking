# Resume Ranking

This project implements an **AI-based resume ranking system** using TF-IDF, cosine similarity, and skill-matching. It analyzes resumes, compares them with the job description, and ranks them based on overall relevance.

## Initial Setup

- **Language:** Python  
- **Libraries Used:** `nltk`, `scikit-learn`, `pdfminer.six`, `python-docx`, `pandas`, `numpy`, `tqdm`

## How It Works

- Extracts text from **PDF**, **DOCX**, or **TXT** resumes  
- Preprocesses text using tokenization, stopword removal, and lemmatization  
- Converts job description + resumes into **TF-IDF vectors**  
- Computes **cosine similarity scores**  
- Automatically derives top skills from the job description  
- Matches skills within each resume  
- Combines similarity score + skill match score to compute the final rank  
- Generates an **Excel file** with scores, matched skills, and text snippets
