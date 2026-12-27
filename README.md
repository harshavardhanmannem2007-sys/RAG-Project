# Local RAG

A fully local Retrieval-Augmented Generation (RAG) system. It reads your PDF documents, stores them in a vector database, and answers questions using only the retrieved context. Nothing leaves your machine: no cloud APIs, no API keys.

## Demo

Demo video: add your link here

## How it works

1. **Parse**: PyPDF extracts text from the PDFs and splits it into chunks.
2. **Embed**: Sentence Transformers turns each chunk into a vector.
3. **Store**: The vectors are saved in a local Chroma database.
4. **Retrieve**: Your question is embedded and the closest chunks are fetched from Chroma.
5. **Generate**: The chunks plus your question go to Gemma 4 running on Ollama, which answers using only that context. If the answer is not in the context, it says it doesn't know.

## Tech stack

- Python 3.10 or newer
- Ollama with Gemma 4, model name gemma4:latest (local LLM)
- Sentence Transformers (embeddings)
- ChromaDB (vector store)
- PyPDF (PDF parsing)

## Requirements

1. Install Python 3.10 or newer.
2. Install Ollama from ollama.com, then pull the model:

```
ollama pull gemma4:latest
```

3. Install the Python packages:

```
pip install sentence-transformers pypdf chromadb ollama
```

## Setup

1. Clone the repo:

```
git clone https://github.com/harshavardhanmannem2007-sys/rag-project.git
cd rag-project
```

2. Create a folder named `pdfs` and put your PDF files inside it. The PDFs are not included in this repo.
3. Run the pipeline. One script does everything: parsing, chunking, embeddings, storing in Chroma, retrieval and generation.

```
python parse.py
```

The `chroma` folder is created automatically. It is ignored by git, so every user builds their own.

## Usage

1. Make sure Ollama is running.
2. Open `parse.py` and change the question text to your own.
3. Run it:

```
python parse.py
```

The answer is printed in the terminal along with the source PDF it came from.

## Project structure

- `parse.py`: the whole pipeline, from reading PDFs to generating the answer
- `pdfs/`: your source PDFs (not in git)
- `chroma/`: the vector database (not in git)

## Notes

- Make sure the same question text is used for both retrieval and generation.
- Do not commit copyrighted PDFs.