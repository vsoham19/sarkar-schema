import os
import json
from pathlib import Path
from tqdm import tqdm
from utils import setup_logging, fetch_url

def main():
    logger = setup_logging()
    logger.info("Starting Scheme Details Downloader (Phase 2)")
    
    catalog_path = Path("data/catalog.json")
    if not catalog_path.exists():
        logger.error("Catalog file data/catalog.json does not exist. Please run fetch_catalog.py first.")
        return
        
    with open(catalog_path, "r", encoding="utf-8") as f:
        catalog = json.load(f)
        
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    total_schemes = len(catalog)
    logger.info(f"Loaded {total_schemes} schemes from catalog to download details.")
    
    success_count = 0
    fail_count = 0
    skipped_count = 0
    
    # Iterate through catalog with tqdm progress bar
    for item in tqdm(catalog, desc="Downloading Scheme Details"):
        slug = item.get("slug")
        if not slug:
            continue
            
        file_path = raw_dir / f"{slug}.json"
        
        # Checkpoint support: check if already downloaded and not empty
        if file_path.exists() and file_path.stat().st_size > 100:
            skipped_count += 1
            continue
            
        # Fetch details
        details_url = f"https://api.myscheme.gov.in/schemes/v6/public/schemes?slug={slug}&lang=en"
        details_res = fetch_url(details_url)
        
        if not details_res or details_res.get("status") != "Success" or not details_res.get("data"):
            logger.error(f"Failed to download details for slug: {slug}")
            fail_count += 1
            continue
            
        data = details_res.get("data")
        scheme_id = data.get("_id")
        
        if not scheme_id:
            logger.error(f"Details for slug {slug} did not contain scheme ID (_id)")
            fail_count += 1
            continue
            
        # Fetch documents
        doc_url = f"https://api.myscheme.gov.in/schemes/v6/public/schemes/{scheme_id}/documents"
        doc_res = fetch_url(doc_url)
        if not doc_res:
            doc_res = {}
            
        # Fetch FAQs
        faq_url = f"https://api.myscheme.gov.in/schemes/v6/public/schemes/{scheme_id}/faqs"
        faq_res = fetch_url(faq_url)
        if not faq_res:
            faq_res = {}
            
        # Combine
        combined_payload = {
            "slug": slug,
            "details": details_res,
            "documents": doc_res,
            "faqs": faq_res
        }
        
        # Save to file
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(combined_payload, f, indent=2, ensure_ascii=False)
            success_count += 1
        except Exception as e:
            logger.error(f"Failed to write file for slug {slug}: {e}")
            fail_count += 1
            
    logger.info("Scheme Details Downloader completed.")
    logger.info(f"Total processed: {total_schemes}")
    logger.info(f"Successfully downloaded: {success_count}")
    logger.info(f"Failed downloads: {fail_count}")
    logger.info(f"Skipped (already exists): {skipped_count}")

if __name__ == "__main__":
    main()
