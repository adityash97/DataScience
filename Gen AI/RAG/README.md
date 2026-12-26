# Mistral RAG Demo

This command-line demo retrieves relevant passages from a small sample knowledge base and uses Mistral to answer questions from that context. The sample documents cover RAG, embeddings, vector databases, LangChain, chunking, Python, and related topics.

## Tech Stack

- Python and python-dotenv
- LangChain with Mistral AI embeddings and chat
- Chroma for persistent vector storage

## How It Works

1. Load eight sample documents defined in `embeddings.py`.
2. Each sample document remains one text unit; this demo does not split documents into smaller chunks.
3. Embed the documents with Mistral and store them in the persistent Chroma collection at `embedding_store`.
4. Retrieve up to two results with maximal marginal relevance, searching up to eight candidates.
5. Send the retrieved text and question to Mistral, which answers using the provided context.

## Setup

From this directory, create and activate a virtual environment, then install the dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create a `.env.local` file in this directory (the virtual environment is named `.env`):

```env
MISTRAL_API_KEY=your_mistral_api_key
```

## Run

On the first run, build the vector store and then start the question-answering script:

```sh
python embeddings.py
python main.py
```

If an `embedding_store` from before stable document IDs were added exists, delete that folder once before rerunning `python embeddings.py`. Later runs reuse the source-based IDs instead of adding duplicate documents.

## Sample Questions

- What is retrieval-augmented generation?
- Why is chunking useful in a RAG system?
- What do vector databases store and help retrieve?

## Demo

![Demo](screenshot.png)

## Limitations

The demo uses only eight sample documents, so answers are limited to that small dataset. It does not load or index external files.
