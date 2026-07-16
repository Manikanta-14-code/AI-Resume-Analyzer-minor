import streamlit as st
import pdfplumber
from docx import Document
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Resume Analyzer", page_icon="📄")

st.title("📄 AI Resume Analyzer")

resume = st.file_uploader("Upload Resume", type=["pdf", "docx"])
job_description = st.text_area("Paste Job Description")

def read_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            if page.extract_text():
                text += page.extract_text()
    return text

def read_docx(file):
    doc = Document(file)
    text = ""
    for para in doc.paragraphs:
        text += para.text
    return text

if st.button("Analyze Resume"):
    if resume is None:
        st.warning("Upload your resume first.")
    elif job_description == "":
        st.warning("Paste a job description.")
    else:
        if resume.name.endswith(".pdf"):
            resume_text = read_pdf(resume)
        else:
            resume_text = read_docx(resume)

        text = [resume_text, job_description]

        cv = CountVectorizer()
        matrix = cv.fit_transform(text)

        score = cosine_similarity(matrix)[0][1] * 100

        st.success(f"Resume Match Score: {score:.2f}%")

        if score > 80:
            st.balloons()
            st.success("Excellent Resume!")
        elif score > 60:
            st.info("Good Resume. Improve a few skills.")
        else:
            st.error("Resume needs improvement.")
        