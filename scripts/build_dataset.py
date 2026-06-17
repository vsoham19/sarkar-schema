import os
import json
from pathlib import Path
from utils import setup_logging

def clean_markdown(text):
    """Utility to clean up basic HTML entities or weird characters in markdown."""
    if not text:
        return ""
    # Replace common HTML entities that might appear in scraper outputs
    replacements = {
        "&amp;": "&",
        "&quot;": '"',
        "&apos;": "'",
        "&gt;": ">",
        "&lt;": "<",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'"
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text.strip()

def extract_source_url(details, slug):
    """Finds the scheme source URL from references or returns a fallback website URL."""
    scheme_content = details.get("data", {}).get("en", {}).get("schemeContent", {})
    references = scheme_content.get("references", [])
    
    # Try to find reference named 'Scheme URL' or containing 'official'
    for ref in references:
        title = ref.get("title", "").lower()
        if "scheme url" in title or "official website" in title or "portal" in title:
            return ref.get("url", "")
            
    # Try to find any reference url
    for ref in references:
        url = ref.get("url", "")
        if url:
            return url
            
    # Fallback to user portal path
    return f"https://www.myscheme.gov.in/schemes/{slug}"

def normalize_scheme(raw):
    """Converts raw JSON payload into the normalized schema."""
    slug = raw.get("slug")
    details = raw.get("details", {}) or {}
    documents = raw.get("documents", {}) or {}
    faqs = raw.get("faqs", {}) or {}
    
    data_obj = details.get("data", {}) or {}
    en = data_obj.get("en", {}) or {}
    
    basic_details = en.get("basicDetails", {}) or {}
    scheme_content = en.get("schemeContent", {}) or {}
    
    # Helper to safely clean string
    def safe_str(val):
        if val is None:
            return ""
        return str(val).strip()
    
    # 1. Scheme Name
    scheme_name = safe_str(basic_details.get("schemeName", ""))
    
    # 2. Level
    level_obj = basic_details.get("level", {}) or {}
    level = safe_str(level_obj.get("value", ""))
    if not level:
        level = safe_str(level_obj.get("label", "")).lower()
        
    # 3. Implementing Agency
    implementing_agency = safe_str(basic_details.get("implementingAgency", ""))
    
    # 4. Description
    description = safe_str(scheme_content.get("detailedDescription_md", ""))
    if not description:
        description = safe_str(scheme_content.get("briefDescription", ""))
    description = clean_markdown(description)
    
    # 5. Benefits
    benefits = clean_markdown(safe_str(scheme_content.get("benefits_md", "")))
    
    # 6. Eligibility
    elig_obj = en.get("eligibilityCriteria", {}) or {}
    eligibility = clean_markdown(safe_str(elig_obj.get("eligibilityDescription_md", "")))
    
    # 7. Documents Required
    documents_required = ""
    if documents.get("status") == "Success" and documents.get("data"):
        doc_data = documents.get("data", {}) or {}
        doc_en = doc_data.get("en", {}) or {}
        documents_required = safe_str(doc_en.get("documentsRequired_md", ""))
    documents_required = clean_markdown(documents_required)
    
    # 8. Application Process
    app_process_list = en.get("applicationProcess", []) or []
    app_process_parts = []
    for proc in app_process_list:
        if not proc:
            continue
        mode = safe_str(proc.get("mode", "Online/Offline"))
        proc_md = safe_str(proc.get("process_md", ""))
        if proc_md:
            app_process_parts.append(f"### Application Mode: {mode}\n\n{proc_md}")
    application_process = clean_markdown("\n\n".join(app_process_parts))
    
    # 9. FAQs
    faqs_normalized = []
    if faqs.get("status") == "Success" and faqs.get("data"):
        faq_data = faqs.get("data", {}) or {}
        faq_en = faq_data.get("en", {}) or {}
        faq_list = faq_en.get("faqs", []) or []
        for faq in faq_list:
            if not faq:
                continue
            q = safe_str(faq.get("question", ""))
            a = safe_str(faq.get("answer_md", ""))
            if not a and faq.get("answer"):
                ans_parts = []
                for p in faq.get("answer", []) or []:
                    if not p:
                        continue
                    for child in p.get("children", []) or []:
                        if not child:
                            continue
                        ans_parts.append(safe_str(child.get("text", "")))
                a = " ".join(ans_parts).strip()
            if q and a:
                faqs_normalized.append({
                    "question": clean_markdown(q),
                    "answer": clean_markdown(a)
                })
                
    # 10. Tags
    tags = basic_details.get("tags", []) or []
    
    # 11. Categories
    cat_list = basic_details.get("schemeCategory", []) or []
    categories = []
    for cat in cat_list:
        if cat and cat.get("label"):
            categories.append(safe_str(cat.get("label")))
            
    # 12. States
    states = basic_details.get("beneficiaryState", []) or []
    
    # 13. Source URL
    source_url = extract_source_url(details, slug)
    
    return {
      "scheme_name": scheme_name,
      "slug": slug,
      "level": level,
      "implementing_agency": implementing_agency,
      "description": description,
      "benefits": benefits,
      "eligibility": eligibility,
      "documents_required": documents_required,
      "application_process": application_process,
      "faqs": faqs_normalized,
      "tags": tags,
      "categories": categories,
      "states": states,
      "source_url": source_url
    }

def main():
    logger = setup_logging()
    logger.info("Starting Normalized Dataset Builder (Phase 3)")
    
    raw_dir = Path("data/raw")
    if not raw_dir.exists():
        logger.error("Raw directory data/raw does not exist. Please run fetch_scheme_details.py first.")
        return
        
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    raw_files = list(raw_dir.glob("*.json"))
    logger.info(f"Found {len(raw_files)} raw scheme files to process.")
    
    normalized_schemes = []
    missing_fields_report = {
        "description": 0,
        "benefits": 0,
        "eligibility": 0,
        "documents_required": 0,
        "application_process": 0,
        "faqs": 0
    }
    
    for file_path in raw_files:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                raw_data = json.load(f)
                
            norm = normalize_scheme(raw_data)
            normalized_schemes.append(norm)
            
            # Record missing fields for validation report
            for field in missing_fields_report.keys():
                val = norm.get(field)
                if not val:  # Empty string or empty list
                    missing_fields_report[field] += 1
                    
        except Exception as e:
            logger.error(f"Error processing raw file {file_path.name}: {e}")
            
    # Save processed dataset
    output_path = processed_dir / "all_schemes.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(normalized_schemes, f, indent=2, ensure_ascii=False)
        
    logger.info(f"Successfully processed {len(normalized_schemes)} schemes.")
    logger.info(f"Saved processed dataset to {output_path}")
    logger.info("Missing Fields Summary:")
    for field, count in missing_fields_report.items():
        logger.info(f"  - {field}: {count} schemes have empty/missing value")
        
    # Write checkpoint report to be used by create_documents.py for reports
    report_data = {
        "total_schemes_processed": len(normalized_schemes),
        "missing_fields": missing_fields_report
    }
    with open(processed_dir / "builder_checkpoint.json", "w") as f:
        json.dump(report_data, f)

if __name__ == "__main__":
    main()
