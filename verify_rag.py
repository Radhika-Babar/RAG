import sys
from main import RAGPipeline

def run_verification():
    print("Starting Verification Flow...\n")
    pipeline = RAGPipeline()
    
    test_query = "How do negative mass engines destabilize?"
    print(f"\n[Test Query]: {test_query}\n")
    
    pipeline.query(test_query, top_k=2)
    
    print("\nVerification completed successfully.")

if __name__ == "__main__":
    run_verification()
