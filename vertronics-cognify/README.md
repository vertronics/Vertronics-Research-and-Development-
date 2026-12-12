# VERTRONICS COGNIFY

### Research Edition

**An intelligent, document-based question-answering system powered by hybrid Retrieval-Augmented Generation (RAG).**

Cognify enables users to ask questions about indexed PDF documents and receive context-grounded responses using semantic retrieval and locally generated language-model outputs.

Developed by **VERTRONICS ELECTRONICS**.

---

## 1. Overview

Vertronics Cognify is a hybrid AI research assistant designed to retrieve relevant information from technical documents and generate answers using their extracted content.

The system combines cloud-based semantic embeddings, local vector storage, similarity-based document retrieval, and local language-model inference.

Its primary objective is to provide a practical document-based research tool while keeping language-model generation on the user's local machine.

## 2. Key Features

- PDF document extraction.
- Recursive text splitting for document processing.
- Semantic embeddings using Google Gemini.
- Persistent local vector storage with ChromaDB.
- Similarity and Maximum Marginal Relevance (MMR) retrieval.
- Relevance filtering.
- Local response generation using Ollama and Llama 3.2.
- Source references containing document names and page numbers.
- Gradio-based web interface.
- Automated testing with pytest.
- Duplicate-aware document ingestion.

## 3. System Architecture

Cognify implements the following processing pipeline:

```text
             PDF DOCUMENTS
                    |
                    v
              PDF EXTRACTION
                  PyPDF
                    |
                    v
              TEXT SPLITTING
       RecursiveCharacterTextSplitter
                    |
                    v
             GEMINI EMBEDDINGS
          gemini-embedding-001
                    |
                    v
              CHROMADB
          Persistent Vector Store
                    |
                    v
             DOCUMENT RETRIEVAL
           Similarity / MMR
                    |
                    v
            CONTEXT CONSTRUCTION
                    |
                    v
             LOCAL LLM INFERENCE
               Ollama
             Llama 3.2 1B
                    |
                    v
             GENERATED ANSWER
                    |
                    v
           SOURCE REFERENCES + UI
                  Gradio
```

### Architecture Components

| Component | Technology | Responsibility |
|---|---|---|
| PDF extraction | PyPDF | Extract document text |
| Text processing | LangChain Text Splitters | Divide documents into manageable chunks |
| Embeddings | Google Gemini | Generate semantic vector representations |
| Vector database | ChromaDB | Store and retrieve document vectors |
| Retrieval | LangChain | Similarity and MMR-based retrieval |
| Language model | Ollama / Llama 3.2 1B | Generate responses locally |
| Interface | Gradio | Provide the interactive application |
| Testing | pytest | Validate application components |

## 4. Technology Stack

- Python 3.13
- LangChain
- LangChain Chroma
- ChromaDB
- Google GenAI
- PyPDF
- Ollama
- Llama 3.2 1B
- Gradio
- pytest

## 5. Project Structure

```text
vertronics-cognify/
│
├── assets/
│   ├── cognify.css
│   └── Official Symbol. Orange.jpeg
│
├── data/
│   ├── input/
│   └── processed/
│
├── src/
│   ├── __init__.py
│   ├── document_loader.py
│   ├── text_splitter.py
│   ├── embeddings.py
│   ├── vector_database.py
│   ├── retriever.py
│   ├── llm.py
│   ├── qa_chain.py
│   └── ingest_documents.py
│
├── tests/
│   ├── test_document_loader.py
│   ├── test_embeddings.py
│   ├── test_llm.py
│   ├── test_qa_chain.py
│   ├── test_retriever.py
│   ├── test_text_splitter.py
│   └── test_vector_database.py
│
├── vector_store/
├── logs/
│
├── app.py
├── config.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

Generated databases, logs, local environment files and Python caches are runtime artefacts and should not be committed to the public repository.

## 6. Installation

### Prerequisites

Ensure that the following are installed:

- Python 3.13 or compatible version.
- Ollama.
- Git.
- A Google Gemini API key.
- Sufficient memory and processing resources for local model inference.

### Clone the Repository

```bash
git clone https://github.com/vertronic/Vertronics-Research-and-Development-.git
```

Navigate to the Cognify directory:

```bash
cd Vertronics-Research-and-Development-/vertronics-cognify
```

### Create a Virtual Environment

Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 7. Configuration

Create a local `.env` file using the supplied example:

Windows:

```powershell
Copy-Item .env.example .env
```

Linux/macOS:

```bash
cp .env.example .env
```

Configure the following environment variables:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_EMBEDDING_MODEL=gemini-embedding-001

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2:1b
```

Replace the placeholder with your own Gemini API key.

**Security:** Never commit `.env` or expose API credentials in source code, screenshots, logs or public repositories.

## 8. Local Language Model Setup

Install Ollama and download the configured model:

```bash
ollama pull llama3.2:1b
```

Ensure that the Ollama service is running before launching Cognify.

The language model performs response generation locally.

## 9. Document Ingestion

Place supported PDF documents in:

```text
data/input/
```

Run the ingestion module:

```bash
python -m src.ingest_documents
```

The ingestion process:

1. Locates PDF documents.
2. Extracts document text.
3. Splits extracted text into chunks.
4. Checks existing ChromaDB records.
5. Identifies duplicate chunks.
6. Generates embeddings for new chunks.
7. Stores new document vectors in ChromaDB.

The ingestion process preserves existing database records and skips matching chunks.

## 10. Launch the Application

From the project root:

```bash
python app.py
```

Open the local application:

```text
http://127.0.0.1:7860
```

Enter a question about the indexed documents and submit it through the Cognify interface.

The application retrieves relevant document content and generates a response using the configured local language model.

## 11. Testing

Run the automated test suite:

```bash
python -m pytest -q
```

The development test baseline currently stands at:

**92 tests passed.**

This result represents the verified development test run, not a guarantee of identical results on every machine or configuration.

## 12. Privacy and Security Considerations

Cognify uses a hybrid processing architecture.

- PDF extraction and text splitting occur locally.
- ChromaDB stores document vectors locally.
- Ollama performs language-model generation locally.
- Gemini provides cloud-based embedding generation.

Consequently, document text submitted for embedding and user queries submitted for query embedding are transmitted to Google's Gemini API.

Cognify should therefore not be described as a completely offline system.

Additional considerations:

- The current local Gradio application does not implement user authentication.
- The application binds to `127.0.0.1` by default.
- API credentials must remain outside version control.
- Retrieved source references identify the documents and pages used as context; they do not independently verify every generated statement.
- Users should review generated answers against the original documents, particularly for technical or high-impact decisions.

## 13. Current Limitations

The Research Edition has the following limitations:

- PDF is the currently implemented document ingestion format.
- Documents must be indexed before they can be queried.
- Document ingestion is performed through a command-line module rather than an upload interface.
- Gemini embedding generation requires internet connectivity and an API key.
- Response-generation speed depends on local hardware.
- The current application is intended for local research use, not an authenticated multi-user deployment.
- Retrieval relevance thresholds require further empirical calibration across different document collections.

## 14. Development and Validation

Cognify is developed and tested as a modular Python application.

Its components are separated into document processing, embeddings, vector storage, retrieval, language-model generation and QA orchestration.

Automated tests are maintained under `tests/`.

The development workflow prioritizes:

- Modular architecture.
- Reproducible configuration.
- Controlled document ingestion.
- Local persistence.
- Automated testing.
- Secure handling of credentials.

## 15. Project Information

**Product:** VERTRONICS COGNIFY  
**Edition:** Research Edition  
**Developer:** VERTRONICS ELECTRONICS  
**Website:** https://www.vertronicstech.com/  
**Repository:** https://github.com/vertronic/Vertronics-Research-and-Development-

**CONNECT. MAKE IT.**

---

*Vertronics Cognify is a document-based research application developed as part of VERTRONICS' research and development initiatives.*