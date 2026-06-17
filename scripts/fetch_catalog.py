import os
import json
import pandas as pd
from pathlib import Path
from utils import setup_logging, fetch_url

def main():
    logger = setup_logging()
    logger.info("Starting Catalog Downloader (Phase 1)")
    
    # Ensure directories exist
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    catalog_items = []
    seen_slugs = set()
    duplicate_slugs = []
    
    base_url = "https://api.myscheme.gov.in/search/v6/schemes"
    
    # Initialize query to get total
    url = f"{base_url}?lang=en&q=%5B%5D&keyword=&sort=multiple_sort&from=0&size=100"
    logger.info(f"Fetching first batch to retrieve total scheme count...")
    res = fetch_url(url)
    
    if not res or res.get("status") != "Success" or not res.get("data"):
        logger.error("Failed to retrieve initial catalog page. Exiting.")
        return
        
    data = res["data"]
    total_schemes = data.get("summary", {}).get("total", 0)
    logger.info(f"Total government schemes available: {total_schemes}")
    
    # We will page from 0 to total_schemes in steps of 100
    for from_val in range(0, total_schemes, 100):
        logger.info(f"Fetching schemes from={from_val} size=100...")
        page_url = f"{base_url}?lang=en&q=%5B%5D&keyword=&sort=multiple_sort&from={from_val}&size=100"
        page_res = fetch_url(page_url)
        
        if not page_res or page_res.get("status") != "Success" or not page_res.get("data"):
            logger.warning(f"Failed to fetch batch from={from_val}. Skipping.")
            continue
            
        hits = page_res["data"].get("hits", {})
        items = hits.get("items", [])
        
        for item in items:
            fields = item.get("fields", {})
            slug = fields.get("slug", "").strip()
            
            if not slug:
                logger.warning(f"Item found with missing slug. Scheme Name: {fields.get('schemeName')}")
                continue
                
            # Duplicate detection
            if slug in seen_slugs:
                duplicate_slugs.append(slug)
                logger.warning(f"Duplicate slug detected in catalog: {slug}")
            else:
                seen_slugs.add(slug)
                
            scheme_data = {
                "scheme_name": fields.get("schemeName", "").strip(),
                "slug": slug,
                "brief_description": fields.get("briefDescription", "").strip(),
                "category": fields.get("schemeCategory", []),
                "state": fields.get("beneficiaryState", []),
                "tags": fields.get("tags", [])
            }
            catalog_items.append(scheme_data)
            
    logger.info(f"Successfully fetched {len(catalog_items)} unique scheme catalog items.")
    if duplicate_slugs:
        logger.warning(f"Total duplicate slugs found: {len(duplicate_slugs)}. Duplicates: {duplicate_slugs}")
        
    # Save as JSON
    json_path = data_dir / "catalog.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(catalog_items, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved catalog JSON to {json_path}")
    
    # Save as CSV
    csv_path = data_dir / "catalog.csv"
    # Format list fields for CSV format as comma-separated strings
    csv_items = []
    for item in catalog_items:
        csv_item = item.copy()
        csv_item["category"] = ", ".join(csv_item["category"])
        csv_item["state"] = ", ".join(csv_item["state"])
        csv_item["tags"] = ", ".join(csv_item["tags"])
        csv_items.append(csv_item)
        
    df = pd.DataFrame(csv_items)
    df.to_csv(csv_path, index=False, encoding="utf-8")
    logger.info(f"Saved catalog CSV to {csv_path}")

if __name__ == "__main__":
    main()
