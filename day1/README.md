# 🧠 Deep Learning RAG Assistant

A Retrieval-Augmented Generation (RAG) application that allows users to ask questions about their deep learning documents and receive context-aware, accurate answers using **Groq LLM, Sentence Transformers, and Qdrant Vector Database**.

The application retrieves relevant document chunks using semantic similarity search and provides them as context to an LLM, which generates answers grounded in the retrieved information.

---

## 🚀 Project Overview

Traditional LLMs may generate incorrect or unsupported information when answering questions about specific documents.

This project solves that problem using Retrieval-Augmented Generation (RAG).

The system:
1. Converts user questions into vector embeddings.
2. Searches relevant document chunks from Qdrant.
3. Retrieves the top 5 semantically similar chunks.
4. Combines retrieved chunks into contextual information.
5. Sends the context and question to Groq LLM.
6. Generates a grounded answer with source references.

---

## ✨ Features

- **Semantic Search:** Retrieves relevant document chunks using Sentence Transformers.
- **Vector Database:** Stores and searches document embeddings using Qdrant.
- **LLM Integration:** Uses Groq API for fast response generation.
- **Source References:** Displays document names, page numbers, chunk IDs, and similarity scores.
- **Context-Aware Responses:** Generates answers based on retrieved document content.
- **Hallucination Reduction:** Instructs the LLM not to invent unsupported information.
- **Interactive CLI:** Allows users to ask multiple questions continuously.
- **Error Handling:** Handles missing configuration, database issues, and runtime errors.

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Groq API | LLM inference |
| OpenAI Python SDK | Groq API integration |
| Sentence Transformers | Text embedding generation |
| all-MiniLM-L6-v2 | Embedding model |
| Qdrant | Vector database |
| Python Dotenv | Environment variable management |

---

## 🏗️ System Architecture

```text
             USER QUESTION
                   |
                   v
          QUERY EMBEDDING
                   |
                   v
       Sentence Transformer Model
          all-MiniLM-L6-v2
                   |
                   v
          QUERY VECTOR
                   |
                   v
          QDRANT DATABASE
                   |
                   v
       SIMILARITY SEARCH (Top 5)
                   |
                   v
          RETRIEVED CHUNKS
                   |
                   v
          CONTEXT ASSEMBLY
                   |
                   v
             GROQ LLM
                   |
                   v
          ANSWER GENERATION
                   |
                   v
        ANSWER + SOURCE REFERENCES
```

---

## 📁 Project Structure

```text
RAG-Pipeline/
│
├── .env
│
├── day1/
│   │
│   ├── vector_database/
│   │   └── qdrant_data/
│   │
│   ├── document_ingestion/
│   │
│   ├── embeddings/
│   │
│   └── retrieval/
│       └── rag_pipeline.py
│
└── README.md
```

*Note: Adjust the folder and script names according to your actual repository structure.*

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/USERNAME/REPOSITORY.git
```

```bash
cd REPOSITORY
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install openai qdrant-client sentence-transformers python-dotenv
```

### 4. Configure Environment Variables

Create a `.env` file in the project root directory.

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_groq_model_name
```

Get your Groq API key from:

https://console.groq.com/keys

Never upload your `.env` file or expose your API key on GitHub.

### 5. Prepare the Vector Database

Before running the application, ensure that:

- Qdrant database has been created.
- The collection `deep_learning_documents` exists.
- Document chunks have been embedded and stored.
- Each vector has the corresponding document payload.

The expected collection name is:

```python
COLLECTION_NAME = "deep_learning_documents"
```

The database path is configured in the Python script.

### 6. Run the Application

Navigate to the directory containing your RAG script and execute:

```bash
python rag_pipeline.py
```

---

## 💻 Usage

After successful initialization, the terminal displays:

```text
============================================================
       DEEP LEARNING RAG ASSISTANT
============================================================

LLM Provider: Groq
LLM Model: your_groq_model_name
Embedding Model: all-MiniLM-L6-v2
Vector Database: Qdrant

Your RAG assistant is ready!
```

Enter your question:

```text
Ask a question (type exit to stop):
Explain convolutional neural networks.
```

The application retrieves relevant document chunks and generates an answer using Groq.

It also displays source references:

```text
============================================================
SOURCE REFERENCES
============================================================

[S1]

Document: Deep_Learning_Notes.pdf
Page: 12
Chunk ID: chunk_001
Similarity: 0.8234
```

To terminate the application:

```text
exit
```

---

## 🔍 Core Components

### 1. Embedding Generation

Uses `all-MiniLM-L6-v2` to convert user questions into numerical vector representations.

### 2. Semantic Retrieval

Uses Qdrant's `query_points()` method to retrieve the top 5 relevant document chunks.

### 3. Context Assembly

Combines retrieved chunks with metadata, including source names, page numbers, and chunk IDs.

### 4. Answer Generation

Uses Groq's OpenAI-compatible API to generate answers using the retrieved document context.

### 5. Source Tracking

Maintains references such as `[S1]`, `[S2]`, allowing users to identify the retrieved information behind generated answers.

---

## 🔐 Security

- Store API keys in environment variables.
- Add `.env` to `.gitignore`.
- Never commit private credentials.
- Treat retrieved document content as untrusted input.
- Validate document payloads before using them.

Recommended `.gitignore`:

```gitignore
.env
venv/
__pycache__/
*.pyc
```

---

## 🔮 Future Enhancements

- [ ] Flask-based web application.
- [ ] Streamlit or React-based user interface.
- [ ] PDF document upload functionality.
- [ ] Multiple document collection support.
- [ ] Conversation history and memory.
- [ ] Hybrid search (Vector + Keyword).
- [ ] Reranking for improved retrieval accuracy.
- [ ] Streaming LLM responses.
- [ ] Downloadable answers and source reports.
- [ ] Evaluation using RAGAS.

---

## 🎯 Learning Objectives

This project demonstrates practical implementation of:

- Retrieval-Augmented Generation (RAG).
- Vector embeddings and semantic search.
- Vector database integration.
- LLM API integration.
- Context engineering.
- Document retrieval and metadata management.
- Grounded answer generation.

---

## 👨‍💻 Author

**Shubham Bodake**

AI & Machine Learning Engineering Student

Interested in Artificial Intelligence, Machine Learning, Generative AI, and RAG Systems.

---

## ⭐ Support

If you find this project useful, consider giving this repository a ⭐ on GitHub!

**Built with Python, Groq, Sentence Transformers, and Qdrant.**