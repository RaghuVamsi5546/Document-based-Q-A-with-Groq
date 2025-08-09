# 📄 Document-based Q&A with Groq

This is a Streamlit application that allows you to perform a question-and-answer session on your own PDF documents. It leverages **Groq** for fast and efficient language model processing, **LangChain** for handling document loading and retrieval, and **Hugging Face** for creating document embeddings.

## ✨ Features

- **PDF Ingestion:** Load PDF files from a specified directory (`research_papers`).
- **Vector Embeddings:** Create and store document embeddings using `HuggingFaceEmbeddings` and `FAISS` for efficient semantic search.
- **Fast Q&A:** Utilize the Groq API with the `llama-3.1-8b-instant` model for rapid and accurate answers based on the document context.
- **Contextual Answers:** The application ensures that the answers are derived solely from the content of your uploaded PDFs.

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- A Groq API key
- A Hugging Face token

### Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd <repository-directory>
    ```

2.  **Set up environment variables:**
    Create a `.env` file in the root directory and add your API keys:
    ```ini
    GROQ_API_KEY="your_groq_api_key"
    HF_TOKEN="your_huggingface_token"
    ```

### Usage

1.  **Add your PDFs:**
    Place your research papers or other PDF documents into a folder named `research_papers` in the project's root directory.

2.  **Run the application:**
    ```bash
    streamlit run app.py
    ```
    
3.  **Use the UI:**
    - The application will open in your browser.
    - Click the **"Create Document Embeddings"** button to process your PDFs and create a searchable vector database.
    - Once the embeddings are ready, enter your query in the text box and press Enter.
    - The answer, along with the source context from the documents, will be displayed.

## ⚙️ How It Works

The application follows these steps:

1.  **Document Loading:** `PyPDFDirectoryLoader` loads all PDF files from the `research_papers` directory.
2.  **Text Splitting:** The documents are split into smaller, manageable chunks using `RecursiveCharacterTextSplitter`.
3.  **Vectorization:** `HuggingFaceEmbeddings` converts the text chunks into numerical vectors. These vectors are then stored in a `FAISS` vector store.
4.  **Retrieval:** When a user submits a query, the system retrieves the most relevant document chunks from the `FAISS` vector store.
5.  **Generation:** The retrieved chunks are combined with the user's query and a prompt, then sent to the **Groq `llama-3.1-8b-instant`** model to generate a concise and accurate answer.