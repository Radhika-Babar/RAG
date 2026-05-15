# Local RAG Pipeline

A fully functional, lightweight, local Retrieval-Augmented Generation (RAG) pipeline built with Python and Hugging Face libraries.

## Architecture Data Flow
1. **Data Store (`data_store.py`)**: Loads dummy paragraphs about "The History, Rules, and Mechanics of Fictional Anti-Gravity Propulsion Devices" and computes dense vector embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
2. **Retriever (`retriever.py`)**: Takes a user query, embeds it using the same model, and computes cosine similarity against all document embeddings using `numpy`. It returns the top-K matching chunks.
3. **Generator (`generator.py`)**: Constructs a prompt using the retrieved context and the user query. Passes the prompt to a lightweight local LLM (`HuggingFaceTB/SmolLM2-135M-Instruct`) via a Hugging Face pipeline to generate the final response.
4. **Orchestrator (`main.py`)**: Ties the modules together and provides an interactive CLI loop.

## Setup Instructions

1. **Create a virtual environment**:
   ```bash
   python -m venv .venv
   ```
2. **Activate the virtual environment**:
   - Windows: `.venv\Scripts\activate`
   - Linux/Mac: `source .venv/bin/activate`
3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Execution & Verification
To test the pipeline automatically, run:
```bash
python verify_rag.py
```
This script will execute the query "How do negative mass engines destabilize?", retrieve the relevant context chunks from the dummy data, and generate an answer using the local LLM.

To interact with the pipeline yourself, run:
```bash
python main.py
```
