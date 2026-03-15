import streamlit as st
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from transformers import pipeline
from pypdf import PdfReader
from PIL import Image
import pytesseract

st.title("RAG Chatbot (Text, PDF, Image Support)")

uploaded_files = st.file_uploader(
    "Upload TXT, PDF, or Image files",
    accept_multiple_files=True
)

all_text = ""

# -------- Extract text --------
if uploaded_files:
    for file in uploaded_files:

        if file.type == "text/plain":
            all_text += file.read().decode("utf-8")

        elif file.type == "application/pdf":
            pdf = PdfReader(file)
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    all_text += text

        elif "image" in file.type:
            image = Image.open(file)
            text = pytesseract.image_to_string(image)
            all_text += text


# -------- Build RAG --------
if all_text != "":

    splitter = CharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )

    docs = splitter.create_documents([all_text])

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.from_documents(docs, embeddings)

    qa_model = pipeline(
        "question-answering",
        model="distilbert-base-cased-distilled-squad"
    )

    st.success("Documents processed. You can now ask questions.")

    query = st.text_input("Ask a Question")

    if query:

        results = db.similarity_search(query, k=3)
        context = " ".join([doc.page_content for doc in results])

        result = qa_model(
            question=query,
            context=context
        )

        answer = result["answer"]

        st.subheader("Answer")
        st.write(answer)