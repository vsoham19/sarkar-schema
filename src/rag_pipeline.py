import json
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from sentence_transformers import SentenceTransformer, CrossEncoder
from typing import Any, List, Mapping, Optional
from langchain_core.language_models.llms import LLM

# Add project root to sys.path
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import settings
from scripts.retrieve import get_chroma_collection, hybrid_search
from scripts.rerank import rerank_results
from scripts.utils import setup_logging

logger = setup_logging()

class CustomGroqLLM(LLM):
    pipeline_inst: Any = None
    
    @property
    def _llm_type(self) -> str:
        return "custom_groq"
        
    def _call(self, prompt: str, stop: Optional[List[str]] = None, run_manager: Optional[Any] = None, **kwargs: Any) -> str:
        messages = [{"role": "user", "content": prompt}]
        return self.pipeline_inst.generate_chat_response(messages)

class RAGPipeline:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"RAGPipeline: Using device: {self.device}")
        
        # Load Chroma DB Collection
        _, self.collection = get_chroma_collection(logger)
        if self.collection is None:
            logger.error("ChromaDB collection could not be loaded. Please ensure ingest was run.")
        
        # Load Embedding & Reranker Models on CPU to conserve GPU VRAM for the generative LLM
        logger.info("Loading embedding model BGE-M3 on CPU...")
        self.embed_model = SentenceTransformer(settings.EMBEDDING_MODEL_NAME, device="cpu")
        
        logger.info("Loading reranker model BGE-Reranker-Large on CPU...")
        self.rerank_model = CrossEncoder(settings.RERANKER_MODEL_NAME, device="cpu")
        
        # Load Source URL and Required Documents Metadata
        self.slug_to_url, self.slug_to_docs = self.load_scheme_metadata()
        
        # Check if Groq API key is present
        self.use_groq = bool(settings.GROQ_API_KEY)
        self.groq_client = None
        
        if self.use_groq:
            logger.info("GROQ_API_KEY detected. Using Groq cloud API for text generation.")
            try:
                import groq
                self.groq_client = groq.Groq(api_key=settings.GROQ_API_KEY)
                self.groq_model = settings.GROQ_MODEL_NAME or "llama-3.3-70b-versatile"
                self.langchain_llm = CustomGroqLLM(pipeline_inst=self)
                logger.info(f"Groq API initialized with model: {self.groq_model}")
            except Exception as e:
                logger.error(f"Failed to initialize Groq client, falling back to local model: {e}")
                self.use_groq = False

        if not self.use_groq:
            # Load local Qwen LLM
            logger.info(f"Loading local LLM model {settings.LLM_MODEL_NAME}...")
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(settings.LLM_MODEL_NAME, trust_remote_code=True)
                # Use 4-bit quantization with bitsandbytes to optimize for VRAM and prevent CPU offloading
                from transformers import BitsAndBytesConfig
                quant_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4"
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    settings.LLM_MODEL_NAME,
                    device_map="auto",
                    quantization_config=quant_config,
                    trust_remote_code=True
                )
                self.llm = pipeline(
                    "text-generation",
                    model=self.model,
                    tokenizer=self.tokenizer,
                    max_new_tokens=384,
                    temperature=0.2,
                    top_p=0.9,
                    repetition_penalty=1.1,
                    do_sample=True
                )
                from langchain_huggingface import HuggingFacePipeline
                self.langchain_llm = HuggingFacePipeline(pipeline=self.llm)
                logger.info("Local Qwen LLM and LangChain wrapper loaded successfully.")
            except Exception as e:
                logger.error(f"Failed to load Qwen LLM: {e}")
                raise e

    def load_scheme_metadata(self):
        """Loads official scheme URLs and required documents from normalized schemes."""
        slug_to_url = {}
        slug_to_docs = {}
        if settings.ALL_SCHEMES_JSON.exists():
            try:
                with open(settings.ALL_SCHEMES_JSON, "r", encoding="utf-8") as f:
                    schemes = json.load(f)
                for scheme in schemes:
                    slug = scheme.get("slug")
                    if slug:
                        slug_to_url[slug] = scheme.get("source_url", "")
                        slug_to_docs[slug] = scheme.get("documents_required", "")
            except Exception as e:
                logger.error(f"Error loading scheme metadata: {e}")
        return slug_to_url, slug_to_docs

    def generate_chat_response(self, messages: list) -> str:
        """Generates text from either the Groq API or the local Qwen LLM."""
        if self.use_groq and self.groq_client:
            try:
                # Call Groq API
                completion = self.groq_client.chat.completions.create(
                    model=self.groq_model,
                    messages=messages,
                    temperature=0.1,
                    max_tokens=512
                )
                return completion.choices[0].message.content.strip()
            except Exception as e:
                logger.error(f"Error calling Groq API: {e}. Falling back to local model if loaded...")
                if not hasattr(self, "llm"):
                    return f"API Error: Failed to generate response via Groq Cloud API ({e})."
        
        # Local Qwen execution
        if hasattr(self, "llm") and self.llm:
            try:
                prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                outputs = self.llm(prompt)
                generated_text = outputs[0]["generated_text"]
                if generated_text.startswith(prompt):
                    generated_text = generated_text[len(prompt):]
                return generated_text.strip()
            except Exception as e:
                logger.error(f"Error calling local LLM: {e}")
                return "Error: Local model execution failed."
        else:
            return "Error: No text generation model is loaded."

    def query(self, user_query: str, filters: dict = None):
        """Runs the hybrid retriever, reranker, prompts Qwen/Groq, and returns answer + citations."""
        logger.info(f"RAGPipeline.query: received query='{user_query}' with filters={filters}")
        if self.collection is None:
            return {
                "answer": "Error: ChromaDB collection not initialized.",
                "citations": []
            }
            
        # 1. Retrieve candidates (top 20)
        candidates = hybrid_search(
            user_query,
            self.collection,
            self.embed_model,
            top_k=settings.TOP_K_RETRIEVAL,
            filters=filters
        )
        logger.info(f"RAGPipeline.query: hybrid_search returned {len(candidates)} candidates.")
        
        # 2. Rerank candidates (top 3)
        reranked = rerank_results(
            user_query,
            candidates,
            self.rerank_model,
            top_k=3
        )
        logger.info(f"RAGPipeline.query: rerank_results returned {len(reranked)} candidates.")
        
        if not reranked:
            return {
                "answer": "No relevant government schemes could be found matching your query profile.",
                "citations": []
            }
            
        # 3. Format Context and extract citations
        context_parts = []
        citations = []
        seen_citations = set()
        
        for doc in reranked:
            context_parts.append(doc["content"])
            meta = doc["metadata"]
            slug = meta.get("slug", "")
            scheme_name = meta.get("scheme_name", "")
            section = meta.get("section", "")
            
            # Lookup source URL
            source_url = self.slug_to_url.get(slug, f"https://www.myscheme.gov.in/schemes/{slug}")
            
            citation_key = (scheme_name, section)
            if citation_key not in seen_citations:
                seen_citations.add(citation_key)
                citations.append({
                    "scheme_name": scheme_name,
                    "section": section.replace("_", " ").title(),
                    "source_url": source_url
                })
                
        context = "\n\n---\n\n".join(context_parts)
        
        # 4. Formulate System and User Prompts
        system_prompt = (
            "You are a helpful and accurate government schemes advisor. "
            "Your task is to answer the user query based ONLY on the provided scheme document snippets. "
            "Explain eligibility requirements, benefits, and application steps clearly, accurately, and step-by-step. "
            "If the answer cannot be found in the provided document context, state politely that the information is not available in the scheme database. "
            "Do not make up facts, dates, or URL links."
        )
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context snippets:\n{context}\n\nUser Query: {user_query}"}
        ]
        
        answer = self.generate_chat_response(messages)
            
        return {
            "answer": answer,
            "citations": citations
        }

    def get_rag_chain(self):
        """Constructs and returns a LangChain expression chain."""
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser
        
        prompt_template = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful and accurate government schemes advisor. Answer the question based on the provided context context. If you cannot find the answer in the context, politely say that you do not have enough details to answer."),
            ("user", "Context:\n{context}\n\nQuestion: {question}")
        ])
        
        chain = prompt_template | self.langchain_llm | StrOutputParser()
        return chain
