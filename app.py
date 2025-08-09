import streamlit as st
import os
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader
from dotenv import load_dotenv
import time

load_dotenv()

os.environ['HF_TOKEN'] = os.getenv("HF_TOKEN")

groq_api_key = os.getenv("GROQ_API_KEY")

llm = ChatGroq(groq_api_key=groq_api_key, model='llama-3.1-8b-instant')

prompt = ChatPromptTemplate.from_template(
    """
    Answer the questions based on the provided context only.
    Please provide the most accurate response based on the question.
    Generate a brief summary on the query.
    <context>
    {context}
    </context>
    Question:{input}
    """
)

def create_vector_embeddings():
    if "vectors" not in st.session_state:
        st.session_state.embeddings = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')
        st.session_state.loader = PyPDFDirectoryLoader("research_papers")
        try:
            st.session_state.docs = st.session_state.loader.load()
            if not st.session_state.docs:
                st.error("No PDF documents found in the 'research_papers' directory. Please add files and try again.")
                return
            
            st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            st.session_state.final_documents = st.session_state.text_splitter.split_documents(st.session_state.docs[:50])
            st.session_state.vectors = FAISS.from_documents(st.session_state.final_documents, st.session_state.embeddings)
            st.success("Vector Database is ready!")
        except Exception as e:
            st.error(f"An error occurred while loading documents: {e}")

st.title("Document-based Q&A with Groq")
st.markdown("Upload your PDFs to the `research_papers` directory and click the button below to create the document embeddings. You can then ask questions about the content.")

if st.button("Create Document Embeddings"):
    create_vector_embeddings()

user_prompt = st.text_input("Enter your query about the research papers")

if user_prompt:
    if "vectors" in st.session_state:
        document_chain = create_stuff_documents_chain(llm, prompt)
        retriever = st.session_state.vectors.as_retriever()
        retrieval_chain = create_retrieval_chain(retriever, document_chain)

        start = time.process_time()
        response = retrieval_chain.invoke({"input": user_prompt})
        end = time.process_time()
        
        st.write(f"Response time: {end - start:.2f} seconds")
        st.write("---")
        
        st.subheader("Answer")
        st.write(response['answer'])

        with st.expander("See Document Context"):
            for i, doc in enumerate(response.get('context', [])):
                st.write(f"**Source Document {i+1}**")
                st.write(doc.page_content)
                st.write("-------------------------")
    else:
        st.error("Please create the document embeddings first by clicking the button above.")