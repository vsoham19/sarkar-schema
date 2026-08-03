from typing import List, Dict
from src.services.profile_extractor import UserProfile
from src.services.eligibility_engine import EligibilityEngine

class RecommendationEngine:
    def __init__(self, eligibility_engine: EligibilityEngine):
        self.eligibility_engine = eligibility_engine
        
    def filter_candidate_schemes(self, profile: UserProfile) -> Dict:
        """
        Evaluates deterministic constraints across all schemes in the rules database.
        Returns a dict containing:
        - "eligible_slugs": List of scheme slugs that have 0 failed rules.
        - "missing_fields": Unified list of missing fields across all surviving schemes.
        - "reports": Dict of scheme slug -> eligibility report.
        """
        eligible_slugs = []
        all_missing_fields = set()
        reports = {}
        
        for slug, rule_info in self.eligibility_engine.rules.items():
            report = self.eligibility_engine.evaluate_scheme(slug, profile)
            reports[slug] = report
            
            if not report["failed_rules"]:
                eligible_slugs.append(slug)
                for field in report["missing_fields"]:
                    all_missing_fields.add(field)
                    
        return {
            "eligible_slugs": eligible_slugs,
            "missing_fields": list(all_missing_fields),
            "reports": reports
        }

    def rank_schemes(self, candidates: List[Dict], profile: UserProfile, reports: Dict) -> Dict:
        """
        Calculates fusion scores, filters/flags eligibility, and ranks the candidates.
        Returns a dictionary containing:
        - "eligible_schemes": List of schemes ranked by final score.
        - "ineligible_schemes": List of schemes where user failed eligibility.
        - "missing_fields": Combined list of missing fields.
        """
        if not candidates:
            return {
                "eligible_schemes": [],
                "ineligible_schemes": [],
                "missing_fields": []
            }
            
        # 1. Normalize RRF scores using Min-Max scaling
        rrf_scores = [doc.get("rrf_score", 0.0) for doc in candidates]
        max_rrf = max(rrf_scores) if rrf_scores else 1.0
        min_rrf = min(rrf_scores) if rrf_scores else 0.0
        rrf_denom = max_rrf - min_rrf
        
        # 2. Normalize Rerank scores
        rerank_scores = [doc.get("rerank_score", 0.0) for doc in candidates]
        max_rerank = max(rerank_scores) if rerank_scores else 1.0
        min_rerank = min(rerank_scores) if rerank_scores else 0.0
        rerank_denom = max_rerank - min_rerank
        
        eligible_schemes = []
        ineligible_schemes = []
        all_missing_fields = set()
        
        for doc in candidates:
            slug = doc["metadata"].get("slug")
            # Get pre-evaluated report
            el_report = reports.get(slug)
            if not el_report:
                # Fallback if slug not in database
                el_report = {
                    "eligible": False,
                    "eligibility_score": 0.0,
                    "matched_rules": [],
                    "failed_rules": ["not_in_rules_database"],
                    "missing_fields": []
                }
            
            # Normalize scores to 0-100
            norm_rrf = ((doc.get("rrf_score", 0.0) - min_rrf) / rrf_denom * 100.0) if rrf_denom > 0 else 100.0
            norm_rerank = ((doc.get("rerank_score", 0.0) - min_rerank) / rerank_denom * 100.0) if rerank_denom > 0 else 100.0
            
            el_score = el_report["eligibility_score"] # 0.0 to 100.0
            
            # Ranking formula: 50% Eligibility + 30% RRF + 20% Rerank
            final_score = (0.5 * el_score) + (0.3 * norm_rrf) + (0.2 * norm_rerank)
            
            scheme_item = {
                "chunk_id": doc["id"],
                "content": doc["content"],
                "scheme_name": doc["scheme_name"],
                "section": doc["section"],
                "source_url": doc.get("source_url", ""),
                "documents_required": doc.get("documents_required", ""),
                "eligibility_report": el_report,
                "scores": {
                    "raw_rrf": doc.get("rrf_score", 0.0),
                    "raw_rerank": doc.get("rerank_score", 0.0),
                    "norm_rrf": norm_rrf,
                    "norm_rerank": norm_rerank,
                    "eligibility_score": el_score,
                    "final_score": round(final_score, 1)
                }
            }
            
            if el_report["failed_rules"]:
                ineligible_schemes.append(scheme_item)
            else:
                eligible_schemes.append(scheme_item)
                
            for field in el_report["missing_fields"]:
                all_missing_fields.add(field)
                    
        # Sort eligible schemes by final score descending
        eligible_ranked = sorted(eligible_schemes, key=lambda x: x["scores"]["final_score"], reverse=True)
        ineligible_ranked = sorted(ineligible_schemes, key=lambda x: x["scores"]["final_score"], reverse=True)
        
        return {
            "eligible_schemes": eligible_ranked,
            "ineligible_schemes": ineligible_ranked,
            "missing_fields": list(all_missing_fields)
        }
