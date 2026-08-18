
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

print("model loaded")

chunks = [
    "JWT consists of Header, Payload and Signature.",
    "JWT is stateless.",
    "Docker is used to create containers.",
]
import pickle

with open("chunks.pkl", "wb") as f:
    pickle.dump(chunks, f)
embeddings = model.encode(chunks)

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index = faiss.IndexFlatL2(384)
index.add(np.array(embeddings).astype("float32"))
faiss.write_index(index, "faiss_index.bin")
print(index.ntotal)