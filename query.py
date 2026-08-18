import faiss
import pickle 
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')
index = faiss.read_index("faiss_index.bin")

with open("chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

    question = "How does JWT work?"

question_embedding = model.encode([question])    

distances, indices = index.search(
question_embedding.astype("float32"),
k=2
)

for idx in indices[0]:
    print(chunks[idx])