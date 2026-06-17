import os
import time
import requests
import logging
from pathlib import Path

# API Configurations
HEADERS = {
    'x-api-key': 'tYTy5eEhlu9rFjyxuCr7ra7ACp4dv1RH8gWuHTDc',
    'Origin': 'https://www.myscheme.gov.in',
    'Referer': 'https://www.myscheme.gov.in/',
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}

def setup_logging():
    """Sets up unified logging to console and a file."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    logger = logging.getLogger("ingestion")
    logger.setLevel(logging.INFO)
    
    # Avoid adding handlers multiple times if logger is already configured
    if not logger.handlers:
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        
        # File handler
        fh = logging.FileHandler(log_dir / "ingestion.log", encoding='utf-8')
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        logger.addHandler(fh)
        
        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
        
    return logger

def fetch_url(url, method='GET', json_data=None, max_retries=5, backoff_factor=1.5, rate_limit_delay=0.2):
    """
    Fetches the JSON response from the given URL with custom headers,
    exponential backoff retry logic on failure, and rate-limiting delay.
    """
    logger = logging.getLogger("ingestion")
    if not logger.handlers:
        logger = setup_logging()
        
    if rate_limit_delay > 0:
        time.sleep(rate_limit_delay)
        
    retries = 0
    while retries <= max_retries:
        try:
            if method.upper() == 'GET':
                response = requests.get(url, headers=HEADERS, timeout=20)
            elif method.upper() == 'POST':
                response = requests.post(url, headers=HEADERS, json=json_data, timeout=20)
            else:
                raise ValueError(f"Unsupported HTTP method: {method}")
                
            if response.status_code == 200:
                res_json = response.json()
                # Handle API internal failure
                if res_json.get('status') == 'Failure':
                    err_desc = res_json.get('errorDescription', 'No description')
                    errors = res_json.get('error', [])
                    err_msg = errors[0].get('message', '') if errors else ''
                    
                    # If it's a validation error or schema error (e.g. invalid scheme ID), retrying won't help.
                    # But if it looks like a transient MongoDB memory or connection error, we can retry.
                    if "exceeded memory limit" in err_msg.lower() or "timeout" in err_msg.lower():
                        logger.warning(f"Transient API Failure for {url}: {err_desc} ({err_msg}). Retrying...")
                    else:
                        logger.error(f"Permanent API Failure for {url}: {err_desc} ({err_msg})")
                        return res_json
                else:
                    return res_json
            elif response.status_code == 429:
                logger.warning(f"Rate limited (429) for {url}. Retrying...")
            else:
                logger.warning(f"HTTP {response.status_code} for {url}. Retrying...")
                
        except Exception as e:
            logger.warning(f"Connection or Request error for {url}: {e}. Retrying...")
            
        retries += 1
        if retries <= max_retries:
            sleep_time = backoff_factor ** retries
            logger.info(f"Retrying in {sleep_time:.2f} seconds (Attempt {retries}/{max_retries})...")
            time.sleep(sleep_time)
            
    logger.error(f"Failed to fetch {url} after {max_retries} attempts.")
    return None

def recursive_chunk_text(text, max_chunk_size=1000, chunk_overlap=200):
    """
    Recursively splits a text into chunks of maximum size max_chunk_size.
    Maintains chunk_overlap between consecutive chunks.
    Separators are: paragraph (\\n\\n), newline (\\n), space ( ), and character ("").
    """
    if not text:
        return []
        
    separators = ["\n\n", "\n", " ", ""]
    
    def split(txt, seps):
        if len(txt) <= max_chunk_size:
            return [txt]
        if not seps:
            # Fallback to force split by character count
            return [txt[i:i+max_chunk_size] for i in range(0, len(txt), max_chunk_size - chunk_overlap)]
            
        sep = seps[0]
        next_seps = seps[1:]
        
        if sep == "":
            parts = list(txt)
        else:
            parts = txt.split(sep)
            
        chunks = []
        current_chunk = ""
        
        for part in parts:
            if len(part) > max_chunk_size:
                # Flush current chunk
                if current_chunk:
                    chunks.append(current_chunk)
                    current_chunk = ""
                # Recursively split the long part
                chunks.extend(split(part, next_seps))
            else:
                candidate = current_chunk + (sep if current_chunk else "") + part
                if len(candidate) <= max_chunk_size:
                    current_chunk = candidate
                else:
                    if current_chunk:
                        chunks.append(current_chunk)
                    
                    # Calculate overlap from the end of current_chunk
                    overlap_text = ""
                    if sep != "":
                        sub_parts = current_chunk.split(sep)
                        accumulated = []
                        acc_len = 0
                        for sp in reversed(sub_parts):
                            if acc_len + len(sp) + (len(sep) if accumulated else 0) <= chunk_overlap:
                                accumulated.insert(0, sp)
                                acc_len += len(sp) + (len(sep) if len(accumulated) > 1 else 0)
                            else:
                                break
                        overlap_text = sep.join(accumulated)
                    else:
                        overlap_text = current_chunk[-chunk_overlap:] if len(current_chunk) > chunk_overlap else current_chunk
                        
                    current_chunk = (overlap_text + sep if overlap_text else "") + part
                    
        if current_chunk:
            chunks.append(current_chunk)
            
        return chunks

    return split(text, separators)
