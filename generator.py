import torch
from transformers import pipeline

class Generator:
    def __init__(self, model_name="HuggingFaceTB/SmolLM2-135M-Instruct"):
        print(f"Loading generation model: {model_name}...")
        
        # Check if CUDA is available, otherwise use CPU
        device = 0 if torch.cuda.is_available() else -1
        
        self.pipe = pipeline(
            "text-generation",
            model=model_name,
            device=device,
            torch_dtype=torch.float32 # Use float32 for CPU compatibility
        )
        print("Generation model loaded.")

    def generate(self, query, retrieved_docs):
        # Construct the context
        context = "\n".join([f"- {doc}" for sim, doc in retrieved_docs])
        
        # Prompt template
        system_prompt = "You are a helpful AI assistant. Answer the user's question based strictly on the provided context."
        user_prompt = f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        print("Generating answer...")
        
        # Note: SmolLM2 uses standard chat templates
        output = self.pipe(
            messages,
            max_new_tokens=150,
            temperature=0.3,
            do_sample=True,
            return_full_text=False
        )
        
        response = output[0]['generated_text']
        return response.strip()
