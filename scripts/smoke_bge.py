import numpy as np
from sentence_transformers import SentenceTransformer

m = SentenceTransformer("BAAI/bge-small-en-v1.5")
print("dim:", m.get_sentence_embedding_dimension())      # expect 384

a = m.encode("My favorite color is blue.", normalize_embeddings=True)
b = m.encode("What is my favorite color?", normalize_embeddings=True)
c = m.encode("Plan a 3-day trip to Pokhara.", normalize_embeddings=True)
print("norm:", np.linalg.norm(a).round(3))               # ~1.0
print("related  :", float(a @ b))                         # should be clearly higher
print("unrelated:", float(a @ c))