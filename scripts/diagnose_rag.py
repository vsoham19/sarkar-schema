import sys
import json
import logging
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.rag_pipeline import RAGPipeline
from scripts.retrieve import hybrid_search
from scripts.rerank import rerank_results

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("diagnose_rag")

def run_diagnostics():
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

    logger.info("Initializing stateful RAG pipeline...")
    pipeline = RAGPipeline()
    
    # 2. Get the LangChain chain
    logger.info("Loading LangChain chain wrapper...")
    chain = pipeline.get_rag_chain()
    
    # 3. Test queries representing different situations
    test_queries = [
        "What are the benefits of PM-Kisan?",
        "Who is eligible for Stand Up India scheme?",
        "Explain how much financial aid is provided under SVMCM Scholarship."
    ]
    
    print("\n" + "="*80)
    print("                      LANGCHAIN RAG DIAGNOSTICS LOG                     ")
    print("="*80)
    
    for idx, query in enumerate(test_queries, 1):
        print(f"\n[{idx}] Testing Query: '{query}'")
        
        # A. Retrieve context
        logger.info(f"Retrieving context documents for '{query}'...")
        initial_candidates = hybrid_search(
            query, 
            pipeline.collection, 
            pipeline.embed_model, 
            top_k=10
        )
        
        reranked = rerank_results(
            query,
            initial_candidates,
            pipeline.rerank_model,
            top_k=3,
            deduplicate=True
        )
        
        context_text = "\n\n".join([c["content"] for c in reranked])
        print(f"-> Retrieved {len(reranked)} document snippets.")
        
        # B. Run LangChain chain
        logger.info("Executing LangChain chain generation...")
        from langchain_core.callbacks import ConsoleCallbackHandler
        response = chain.invoke(
            {"context": context_text, "question": query},
            config={"callbacks": [ConsoleCallbackHandler()]}
        )
        
        print("\n--- Model Response ---")
        print(response)
        
        # C. Run self-evaluation / grounding check via LLM
        # We define a LangChain self-evaluation prompt with escaped braces {{ and }}
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser
        
        eval_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an AI fact-checking assistant. Your goal is to evaluate if a given Answer is completely supported by the provided Context without any hallucinations.\n"
                       "Output format must be a clean JSON object:\n"
                       "{{\n"
                       '  "is_grounded": true/false,\n'
                       '  "unsupported_claims": ["claim 1", ...],\n'
                       '  "evaluation_score": float\n'
                       "}}\n"
                       "Provide ONLY the JSON response, no formatting wrappers."),
            ("user", "Context:\n{context}\n\nAnswer:\n{answer}")
        ])
        
        eval_chain = eval_prompt | pipeline.langchain_llm | StrOutputParser()
        logger.info("Executing LangChain self-grounding evaluation...")
        eval_response = eval_chain.invoke(
            {"context": context_text, "answer": response},
            config={"callbacks": [ConsoleCallbackHandler()]}
        )
        
        print("\n--- Grounding Check JSON ---")
        print(eval_response)
        print("-" * 80)
        
    print("\nDiagnostics run completed successfully.")

if __name__ == "__main__":
    run_diagnostics()
