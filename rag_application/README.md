# Knowly – AI Document Intelligence

**Knowly** is a multimodal Retrieval-Augmented Generation (RAG) application that allows users to upload documents and interact with their content using AI.

It extracts, processes, indexes, and retrieves information from documents to generate context-aware answers.

## Features

- Multiformat document uploading.
- PDF, DOCX, PPTX, XLSX, CSV, TXT, Markdown and image support.
- Document parsing and text extraction.
- Image and visual-content understanding.
- Multimodal embeddings.
- Semantic document retrieval.
- AI-powered question answering.
- Source-aware responses.
- Document management through a web interface.

## Technology Stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Embedding Model | NVIDIA Llama Nemotron Embed VL 1B v2 |
| Vector Database | Qdrant |
| AI Generation | Groq |
| Image Understanding | Google Gemini |
| Server | Uvicorn |

## Project Structure

```text
rag_application/
├── backend/
│   ├── main.py
│   ├── models/
│   ├── services/
│   └── utils/
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
├── data/
│   ├── uploads/
│   ├── extracted_images/
│   ├── extracted_tables/
│   └── qdrant_storage/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/shadowSRB/Rag-Pipeline.git
cd Rag-Pipeline/rag_application
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file using `.env.example` as a reference.

Add your own API credentials and configuration values. Never upload your actual `.env` file to GitHub.

### 5. Start the backend

From the `rag_application` directory:

```bash
uvicorn backend.main:app --reload
```

Backend:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 6. Start the frontend

Open `frontend/index.html` using VS Code Live Server.

## Configuration

The application requires appropriate API credentials for its configured AI services.

Refer to `.env.example` for the required environment variable names.

## Project Status

Knowly is under active development. Features and architecture may evolve as development progresses.

## Repository

[GitHub – Rag-Pipeline](https://github.com/shadowSRB/Rag-Pipeline)