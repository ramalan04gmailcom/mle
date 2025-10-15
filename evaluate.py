"""
Evaluation script for Mini-RAG system.
Run with: python evaluate.py
"""

import os
import json
import csv
from dotenv import load_dotenv
from rag_system import MiniRAG

# Load environment variables from .env file
load_dotenv()

def load_evaluation_data():
    """Load the 6 Q/A pairs for evaluation."""
    return [
        {
            "question": "What are the main benefits of solar energy?",
            "gold_answer": "Solar energy is renewable, environmentally friendly, and reduces electricity costs.",
            "expected_sources": ["doc_solar_energy"],
            "should_abstain": False
        },
        {
            "question": "How does photosynthesis work?",
            "gold_answer": "Photosynthesis converts sunlight, water, and CO2 into glucose and oxygen using chlorophyll.",
            "expected_sources": ["doc_photosynthesis"],
            "should_abstain": False
        },
        {
            "question": "What is the capital of France?",
            "gold_answer": "[No Answer - Out of Scope]",
            "expected_sources": [],
            "should_abstain": True
        },
        {
            "question": "How do electric cars impact the environment?",
            "gold_answer": "Electric cars reduce carbon emissions and air pollution compared to traditional vehicles.",
            "expected_sources": ["doc_electric_vehicles"],
            "should_abstain": False
        },
        {
            "question": "What are common renewable energy sources?",
            "gold_answer": "Common renewable sources include solar, wind, hydroelectric, and geothermal power.",
            "expected_sources": ["doc_solar_energy", "doc_wind_energy", "doc_hydroelectric_power", "doc_geothermal_energy"],
            "should_abstain": False
        },
        {
            "question": "How efficient are modern solar panels?",
            "gold_answer": "Modern solar panels typically achieve 15-20% efficiency in converting sunlight to electricity.",
            "expected_sources": ["doc_solar_energy"],
            "should_abstain": False
        }
    ]

def evaluate_retrieval(rag_system, eval_data):
    """Evaluate retrieval performance using Hit@k."""
    hit_at_3_scores = []
    
    for item in eval_data:
        result = rag_system.query(item["question"])
        retrieved_sources = [chunk["metadata"]["doc_id"] for chunk in result["retrieved_chunks"]]
        
        # Check if any expected source is in top 3 retrieved
        hit = any(source in retrieved_sources for source in item["expected_sources"])
        hit_at_3_scores.append(hit)
        
        print(f"Q: {item['question']}")
        print(f"Expected sources: {item['expected_sources']}")
        print(f"Retrieved sources: {retrieved_sources}")
        print(f"Hit@3: {hit}")
        print(f"Abstained: {result['abstained']}")
        print("-" * 50)
    
    hit_at_3 = sum(hit_at_3_scores) / len(hit_at_3_scores)
    return hit_at_3, hit_at_3_scores

def evaluate_generation(rag_system, eval_data):
    """Evaluate generation quality using a simple rubric."""
    scores = []
    
    for item in eval_data:
        result = rag_system.query(item["question"])
        
        # Simple scoring based on response quality
        factual_accuracy = 2 if "cannot answer" in result["response"].lower() and item["should_abstain"] else 1
        source_citation = 2 if "[" in result["response"] and "]" in result["response"] else 1
        abstention = 2 if result["abstained"] == item["should_abstain"] else 0
        
        overall_score = (factual_accuracy + source_citation + abstention) / 3
        scores.append(overall_score)
        
        print(f"Q: {item['question']}")
        print(f"Response: {result['response']}")
        print(f"Score: {overall_score:.2f}")
        print("-" * 50)
    
    return sum(scores) / len(scores), scores

def main():
    """Main evaluation function."""
    print("Starting Mini-RAG Evaluation")
    print("=" * 50)
    
    # Check for API configuration (Azure or standard OpenAI)
    azure_api_key = os.getenv("AZURE_OPENAI_API_KEY")
    azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    azure_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
    azure_version = os.getenv("AZURE_OPENAI_API_VERSION")
    
    openai_api_key = os.getenv("OPENAI_API_KEY")
    
    if azure_api_key and azure_endpoint and azure_deployment:
        # Use Azure OpenAI
        print("Using Azure OpenAI configuration")
        rag_system = MiniRAG(
            openai_api_key=azure_api_key,
            azure_endpoint=azure_endpoint,
            azure_deployment_name=azure_deployment,
            azure_api_version=azure_version
        )
    elif openai_api_key:
        # Use standard OpenAI
        print("Using standard OpenAI configuration")
        rag_system = MiniRAG(openai_api_key)
    else:
        print("Error: No valid API configuration found")
        print("Please set either:")
        print("  - Azure OpenAI: AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_DEPLOYMENT_NAME")
        print("  - Standard OpenAI: OPENAI_API_KEY")
        return
    
    # Initialize RAG system
    print("Loading documents and creating embeddings...")
    rag_system.load_documents("data")
    
    # Load evaluation data
    eval_data = load_evaluation_data()
    
    print(f"Loaded {len(rag_system.chunks)} chunks from {len(set(m['doc_id'] for m in rag_system.chunk_metadata))} documents")
    print()
    
    # Evaluate retrieval
    print("Evaluating Retrieval Performance...")
    hit_at_3, hit_scores = evaluate_retrieval(rag_system, eval_data)
    print(f"Hit@3 Score: {hit_at_3:.3f} ({sum(hit_scores)}/{len(hit_scores)})")
    print()
    
    # Evaluate generation
    print("Evaluating Generation Quality...")
    avg_score, gen_scores = evaluate_generation(rag_system, eval_data)
    print(f"Average Generation Score: {avg_score:.3f}/2.0")
    print()
    
    # Summary
    print("EVALUATION SUMMARY")
    print("=" * 50)
    print(f"Retrieval Hit@3: {hit_at_3:.1%}")
    print(f"Generation Score: {avg_score:.2f}/2.0")
    print(f"Overall Performance: {'Good' if hit_at_3 > 0.8 and avg_score > 1.5 else 'Needs Improvement'}")
    
    # Save results in CSV format
    # Create detailed results for each question
    detailed_results = []
    for i, item in enumerate(eval_data):
        detailed_results.append({
            "question_id": i + 1,
            "question": item["question"],
            "expected_sources": ", ".join(item["expected_sources"]),
            "retrieval_hit": hit_scores[i],
            "generation_score": gen_scores[i],
            "should_abstain": item["should_abstain"]
        })
    
    # Save detailed results to CSV
    with open("evaluation_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["question_id", "question", "expected_sources", "retrieval_hit", "generation_score", "should_abstain"])
        writer.writeheader()
        writer.writerows(detailed_results)
    
    # Save summary results to CSV
    summary_results = [{
        "metric": "Hit@3 Score",
        "value": f"{hit_at_3:.3f}",
        "percentage": f"{hit_at_3:.1%}",
        "count": f"{sum(hit_scores)}/{len(hit_scores)}"
    }, {
        "metric": "Average Generation Score", 
        "value": f"{avg_score:.3f}",
        "percentage": f"{avg_score/2.0:.1%}",
        "count": f"{avg_score:.2f}/2.0"
    }, {
        "metric": "Overall Performance",
        "value": "Good" if hit_at_3 > 0.8 and avg_score > 1.5 else "Needs Improvement",
        "percentage": "",
        "count": ""
    }]
    
    with open("evaluation_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "value", "percentage", "count"])
        writer.writeheader()
        writer.writerows(summary_results)
    
    print(f"Results saved to evaluation_results.csv and evaluation_summary.csv")

if __name__ == "__main__":
    main()

