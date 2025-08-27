# 📄 PDF Chatbot with LangChain + Streamlit

A simple chatbot that allows you to upload a PDF and ask questions about it.  
It uses **LangChain**, **OpenAI GPT**, and **FAISS** for vector search.

---

## 🚀 Features
- Upload any PDF
- Extracts and chunks text
- Embeds text using OpenAI embeddings
- Stores in FAISS vector DB
- Ask questions and get answers powered by GPT

---


# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate   # On Windows use: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
