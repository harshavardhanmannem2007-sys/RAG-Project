
# step 1: parsing
import os
from pypdf import PdfReader

documents = {}

for filename in os.listdir('pdfs'):
    if filename.endswith('.pdf'):
        path = os.path.join('pdfs', filename)
        reader = PdfReader(path)

        text = ""
        for page in reader.pages:
            text += page.extract_text()

        documents[filename] = text

for filename, text in documents.items():
    # print filename, length, preview
    print(filename, len(text))
    print(text[:200])



#step 2: chunking

def chunk_text(text, chunk_size=1000, overlap=200):
    # slide a window across the text with some overlap
    chunks_out = []
    start = 0
    while start < len(text):
        piece = text[start:start + chunk_size]
        piece = piece.strip()
        if piece:
            chunks_out.append(piece)
        # move the window forward, keeping overlap characters
        start += chunk_size - overlap
    return chunks_out


# build the list of chunk records from all documents
chunks = []
for filename, text in documents.items():
    # skip empty documents
    if not text:
        continue
    for piece in chunk_text(text):
        chunks.append({
            "source": filename,
            "text": piece,
        })

# quick sanity check on the results
print(f"total chunks: {len(chunks)}")
if chunks:
    first = chunks[0]
    print(f"first chunk source: {first['source']}")
    print(f"first chunk preview: {first['text'][:300]}")




#Add this below your existing code in parse.py
# step 3: embeddings
# this downloads the model the first time you run it
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

# pull out the raw text from each chunk
texts = [c['text'] for c in chunks]

# encode all chunks into vectors
embeddings = model.encode(texts, show_progress_bar=True)

# sanity check the output
print(embeddings.shape)
print(len(embeddings[0]))




# step 4: store in chromadb
import chromadb

client = chromadb.PersistentClient(path="chroma")
collection = client.get_or_create_collection("docs")

ids = [f"chunk_{i}" for i in range(len(chunks))]
documents = [c["text"] for c in chunks]
metadatas = [{"source": c["source"]} for c in chunks]

# use upsert instead of add to avoid duplicate-id errors on reruns
collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=embeddings.tolist(),
    metadatas=metadatas,
)

# step 5: retrieve
question = "What is the variance of a random variable"  # easy to edit

q_emb = model.encode([question]).tolist()

results = collection.query(
    query_embeddings=q_emb,
    n_results=3,
)

for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
    print("source:", meta["source"])
    print(doc[:300])
    print("---")



# step 6: generation
import ollama

# step 6: build context from retrieved documents
context = '\n\n'.join(results['documents'][0])

# step 6: build the prompt
prompt = (
    'Answer the question using only the context below. '
    'If the answer is not in the context, say you do not know.\n\n'
    'Context:\n' + context +
    '\n\nQuestion: ' + question
)

# step 6: call the local ollama model
response = ollama.chat(
    model='gemma4:latest',
    messages=[{'role': 'user', 'content': prompt}]
)

# step 6: print the generated answer
print(response['message']['content'])

# step 6: print the sources used
sources = {m['source'] for m in results['metadatas'][0]}
print('Sources:', sources)



