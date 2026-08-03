import os
from pathlib import Path

# Base Directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
VECTOR_READY_DIR = DATA_DIR / "vector_ready"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
LOGS_DIR = PROJECT_ROOT / "logs"
CHROMA_DB_DIR = DATA_DIR / "chromadb"

# Ensure directories exist
for directory in [DATA_DIR, RAW_DIR, PROCESSED_DIR, VECTOR_READY_DIR, EMBEDDINGS_DIR, LOGS_DIR, CHROMA_DB_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# File Paths
CATALOG_JSON = DATA_DIR / "catalog.json"
ALL_SCHEMES_JSON = PROCESSED_DIR / "all_schemes.json"
DOCUMENTS_JSON = VECTOR_READY_DIR / "documents.json"
EMBEDDINGS_PARQUET = EMBEDDINGS_DIR / "embeddings.parquet"
DATASET_ANALYSIS_TXT = LOGS_DIR / "dataset_analysis.txt"
RETRIEVAL_REPORT_TXT = LOGS_DIR / "retrieval_report.txt"
INGESTION_LOG = LOGS_DIR / "ingestion.log"

# Models
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
RERANKER_MODEL_NAME = "BAAI/bge-reranker-large"
LLM_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

# Vector DB Settings
CHROMA_COLLECTION_NAME = "government-schemes-v1"

# Retrieval Settings
TOP_K_RETRIEVAL = 20
FINAL_TOP_K = 5
RRF_K = 60  # Reciprocal Rank Fusion constant

# MongoDB Settings
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "bharat_sahayak")

# Groq API Settings
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME", "llama-3.3-70b-versatile")


