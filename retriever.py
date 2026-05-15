import numpy as np

def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)

class Retriever:
    def __init__(self, data_store):
        self.data_store = data_store

    def retrieve(self, query, top_k=2):
        print(f"Retrieving context for query: '{query}'")
        query_emb = self.data_store.get_query_embedding(query)
        
        similarities = []
        for i, doc_emb in enumerate(self.data_store.embeddings):
            sim = cosine_similarity(query_emb, doc_emb)
            similarities.append((sim, self.data_store.documents[i]))
            
        # Sort by similarity descending
        similarities.sort(key=lambda x: x[0], reverse=True)
        
        # Get top K
        top_results = similarities[:top_k]
        
        return top_results
