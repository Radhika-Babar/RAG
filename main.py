from data_store import DataStore
from retriever import Retriever
from generator import Generator

class RAGPipeline:
    def __init__(self):
        print("Initializing RAG Pipeline...")
        self.data_store = DataStore()
        self.retriever = Retriever(self.data_store)
        self.generator = Generator()
        print("Pipeline ready!\n")

    def query(self, text, top_k=2):
        print("-" * 50)
        retrieved_docs = self.retriever.retrieve(text, top_k=top_k)
        
        print("\n--- Retrieved Context ---")
        for i, (sim, doc) in enumerate(retrieved_docs):
            print(f"[{i+1}] (Score: {sim:.4f}) {doc}")
            
        print("\n--- Generation ---")
        answer = self.generator.generate(text, retrieved_docs)
        print(f"Answer: {answer}")
        print("-" * 50)
        return answer

if __name__ == "__main__":
    pipeline = RAGPipeline()
    while True:
        try:
            user_input = input("\nEnter your query (or 'quit' to exit): ")
            if user_input.lower() in ['quit', 'exit', 'q']:
                break
            if user_input.strip():
                pipeline.query(user_input)
        except KeyboardInterrupt:
            break
