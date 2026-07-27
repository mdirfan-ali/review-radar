import chromadb, glob, os
from sentence_transformers import SentenceTransformer

_embed = SentenceTransformer("all-MiniLM-L6-v2")
_client = chromadb.Client()
_col = _client.create_collection("policies")

for path in glob.glob("knowledge/*.md"):
    text = open(path).read()
    _col.add(ids=[os.path.basename(path)],
             embeddings=[_embed.encode(text).tolist()],
             documents=[text])

def retrieve_policy(query: str, k: int = 1) -> str:
    q = _embed.encode(query).tolist()
    res = _col.query(query_embeddings=[q], n_results=k)
    return res["documents"][0][0]

# knowledge/*.md -> Read File -> SentenceTransformer -> Embedding Vector -> Chroma Collection -> Store
# User Query -> SentenceTransformer -> Query Vector -> Chroma Similarity Search -> Best Matching Policy -> Return Policy Text