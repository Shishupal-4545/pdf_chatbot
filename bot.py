import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain_community.chat_models import ChatOpenAI
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Streamlit App UI
st.set_page_config(page_title="PDF Chatbot", layout="wide")
st.header("📄 My First PDF Chatbot")

with st.sidebar:
    st.title("📂 Your Documents")
    file = st.file_uploader("Upload a PDF file and start asking questions", type="pdf")

# Extract text from uploaded PDF
if file is not None:
    pdf_reader = PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        if page.extract_text():
            text += page.extract_text()

    if text.strip() == "":
        st.error("❌ Could not extract text from this PDF. (Maybe it's scanned as images?)")
    else:
        # Break text into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            separators=["\n"],
            chunk_size=1000,
            chunk_overlap=150,
            length_function=len
        )
        chunks = text_splitter.split_text(text)

        # Generate embeddings
        embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)

        # Create FAISS vector store
        vector_store = FAISS.from_texts(chunks, embeddings)

        # Get user question
        user_question = st.text_input("💡 Ask a question about the PDF")

        # Answer the question
        if user_question:
            with st.spinner("🔍 Searching for answer..."):
                match = vector_store.similarity_search(user_question)

                # Define the LLM
                llm = ChatOpenAI(
                    openai_api_key=OPENAI_API_KEY,
                    temperature=0,
                    max_tokens=1000,
                    model_name="gpt-3.5-turbo"
                )

                # Load QA chain
                chain = load_qa_chain(llm, chain_type="stuff")
                response = chain.run(input_documents=match, question=user_question)

                # Show answer
                st.success("✅ Answer:")
                st.write(response)
