import os
import json
from pathlib import Path
from utils import setup_logging, recursive_chunk_text

def format_faqs_to_markdown(faqs):
    """Converts a list of FAQ objects into a single markdown string."""
    if not faqs:
        return ""
    parts = []
    for faq in faqs:
        q = faq.get("question", "").strip()
        a = faq.get("answer", "").strip()
        if q and a:
            parts.append(f"### FAQ: {q}\nAnswer: {a}")
    return "\n\n".join(parts)

def main():
    logger = setup_logging()
    logger.info("Starting Document Creator & Ingestion Packager (Phases 4 & 5)")
    
    processed_dir = Path("data/processed")
    processed_file = processed_dir / "all_schemes.json"
    
    if not processed_file.exists():
        logger.error(f"Processed file {processed_file} does not exist. Please run build_dataset.py first.")
        return
        
    with open(processed_file, "r", encoding="utf-8") as f:
        schemes = json.load(f)
        
    vector_dir = Path("data/vector_ready")
    vector_dir.mkdir(parents=True, exist_ok=True)
    
    documents = []
    
    # Target chunking configurations
    max_chunk_size = 1000
    chunk_overlap = 200
    
    for scheme in schemes:
        slug = scheme.get("slug")
        scheme_name = scheme.get("scheme_name")
        level = scheme.get("level")
        categories = scheme.get("categories", [])
        states = scheme.get("states", [])
        
        # Mapping standard sections to scheme content
        sections = {
            "description": scheme.get("description", ""),
            "benefits": scheme.get("benefits", ""),
            "eligibility": scheme.get("eligibility", ""),
            "documents_required": scheme.get("documents_required", ""),
            "application_process": scheme.get("application_process", ""),
            "faqs": format_faqs_to_markdown(scheme.get("faqs", []))
        }
        
        for section, content in sections.items():
            if not content or not content.strip():
                continue
                
            # Perform recursive character chunking
            chunks = recursive_chunk_text(content, max_chunk_size=max_chunk_size, chunk_overlap=chunk_overlap)
            
            # Format chunks into documents
            for i, chunk in enumerate(chunks):
                if not chunk.strip():
                    continue
                    
                # Generate unique ID for this chunk
                doc_id = f"{slug}_{section}"
                if len(chunks) > 1:
                    doc_id = f"{slug}_{section}_{i}"
                    
                doc = {
                    "id": doc_id,
                    "content": chunk,
                    "scheme_name": scheme_name,
                    "section": section,
                    "metadata": {
                        "slug": slug,
                        "level": level,
                        "category": categories,
                        "states": states
                    }
                }
                documents.append(doc)
                
    # Save vector-ready documents
    output_path = vector_dir / "documents.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(documents, f, indent=2, ensure_ascii=False)
    logger.info(f"Successfully created {len(documents)} RAG documents/chunks.")
    logger.info(f"Saved vector-ready dataset to {output_path}")
    
    # Generate Validation Report
    logger.info("Generating Ingestion Validation Report...")
    generate_report(logger, schemes, documents, output_path)

def generate_report(logger, schemes, documents, documents_path):
    # Compute metrics for logs/report.txt
    
    # Count failed downloads based on differences between catalog.json and raw files
    catalog_path = Path("data/catalog.json")
    catalog_slugs = set()
    if catalog_path.exists():
        try:
            with open(catalog_path, "r", encoding="utf-8") as f:
                cat = json.load(f)
                catalog_slugs = {item["slug"] for item in cat if item.get("slug")}
        except Exception:
            pass
            
    raw_dir = Path("data/raw")
    raw_slugs = set()
    if raw_dir.exists():
        raw_slugs = {f.stem for f in raw_dir.glob("*.json")}
        
    failed_downloads = len(catalog_slugs - raw_slugs)
    duplicate_slugs_count = 0
    
    # Count duplicate slugs from builder checkpoint or logs if catalog exists
    # If catalog_slugs is less than length of catalog items, then duplicates exist.
    if catalog_path.exists():
        try:
            with open(catalog_path, "r", encoding="utf-8") as f:
                cat = json.load(f)
                duplicate_slugs_count = len(cat) - len(catalog_slugs)
        except Exception:
            pass
            
    # Calculate missing fields counts
    missing_fields = {
        "description": 0,
        "benefits": 0,
        "eligibility": 0,
        "documents_required": 0,
        "application_process": 0,
        "faqs": 0
    }
    
    for scheme in schemes:
        if not scheme.get("description"): missing_fields["description"] += 1
        if not scheme.get("benefits"): missing_fields["benefits"] += 1
        if not scheme.get("eligibility"): missing_fields["eligibility"] += 1
        if not scheme.get("documents_required"): missing_fields["documents_required"] += 1
        if not scheme.get("application_process"): missing_fields["application_process"] += 1
        if not scheme.get("faqs"): missing_fields["faqs"] += 1
        
    # Sizes
    processed_path = Path("data/processed/all_schemes.json")
    processed_size_mb = processed_path.stat().st_size / (1024 * 1024) if processed_path.exists() else 0
    vector_size_mb = documents_path.stat().st_size / (1024 * 1024) if documents_path.exists() else 0
    
    report_content = f"""==================================================
GOVERNMENT SCHEME INGESTION PIPELINE VALIDATION REPORT
==================================================
Total Schemes Downloaded:  {len(raw_slugs)}
Total Documents Created:   {len(documents)}
Failed Downloads:          {failed_downloads}
Duplicate Slugs:           {duplicate_slugs_count}

Dataset Sizes:
  - Processed Dataset:     {processed_size_mb:.2f} MB
  - Vector-Ready Dataset:  {vector_size_mb:.2f} MB

Missing Fields Summary (Schemes missing content):
  - Description:           {missing_fields['description']}
  - Benefits:              {missing_fields['benefits']}
  - Eligibility:           {missing_fields['eligibility']}
  - Documents Required:     {missing_fields['documents_required']}
  - Application Process:   {missing_fields['application_process']}
  - FAQs:                  {missing_fields['faqs']}
==================================================
"""
    
    # Write to report.txt
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)
    report_file = logs_dir / "report.txt"
    
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report_content)
        
    logger.info(f"Validation report saved to {report_file}")
    logger.info("\n" + report_content)

if __name__ == "__main__":
    main()
