from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import List, Optional
from contextlib import asynccontextmanager
import json

from src.rag_pipeline import RAGPipeline
from scripts.utils import setup_logging
from src.services.profile_extractor import UserProfile

logger = setup_logging()

# Global RAG, Eligibility, and Recommendation Instances
pipeline_inst = None
eligibility_engine_inst = None
recommendation_engine_inst = None
session_manager_inst = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handles loading the models on startup and cleaning up resources."""
    global pipeline_inst, eligibility_engine_inst, recommendation_engine_inst, session_manager_inst
    logger.info("Starting FastAPI server: loading LLM and retrieval indexes...")
    try:
        pipeline_inst = RAGPipeline()
        from src.services.eligibility_engine import EligibilityEngine
        from src.services.recommendation_engine import RecommendationEngine
        from src.services.session_manager import SessionManager
        eligibility_engine_inst = EligibilityEngine()
        recommendation_engine_inst = RecommendationEngine(eligibility_engine_inst)
        session_manager_inst = SessionManager()
        logger.info("FastAPI server ready: all models loaded successfully.")
    except Exception as e:
        logger.critical(f"Failed to initialize RAG pipeline during startup: {e}")
        # We don't crash the import, but log it critically
    yield
    logger.info("Shutting down FastAPI server...")

app = FastAPI(
    title="Government Scheme Matcher API",
    description="RAG-powered API to query government schemes and extract eligibility/benefits context.",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for external requests (e.g. file:// URI)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Pydantic Schemas ---

class SearchRequest(BaseModel):
    query: str = Field(..., description="The user's query string", example="Who is eligible for Stand Up India?")
    state: Optional[str] = Field(None, description="Filter by beneficiary state", example="Gujarat")
    category: Optional[str] = Field(None, description="Filter by category", example="Social Welfare")
    level: Optional[str] = Field(None, description="Filter by level of scheme (e.g. central, state)", example="central")
    gender: Optional[str] = Field(None, description="Filter by gender")
    caste: Optional[str] = Field(None, description="Filter by caste/social category")
    top_k: int = Field(5, description="Number of results to return after reranking", ge=1, le=20)

class ChunkCitation(BaseModel):
    scheme_name: str = Field(..., description="The name of the government scheme")
    section: str = Field(..., description="The document section label (e.g., Eligibility, Benefits)")
    source_url: str = Field(..., description="The official MyScheme portal URL for references")

class SearchResponseItem(BaseModel):
    chunk_id: str = Field(..., description="Unique document chunk ID")
    content: str = Field(..., description="Text content snippet of the chunk")
    scheme_name: str = Field(..., description="Scheme name")
    section: str = Field(..., description="Section category")
    rerank_score: float = Field(..., description="Cross-Encoder reranking relevance score")
    rrf_score: float = Field(..., description="Initial hybrid search fusion score")
    source_url: str = Field("", description="The official MyScheme portal URL for references")

class QueryRequest(BaseModel):
    query: str = Field(..., description="The user's natural language question", example="What benefits does Stand Up India offer?")
    state: Optional[str] = Field(None, description="Filter by state", example="Gujarat")
    category: Optional[str] = Field(None, description="Filter by category", example="Business & Entrepreneurship")
    level: Optional[str] = Field(None, description="Filter by level (central/state)", example="central")
    gender: Optional[str] = Field(None, description="Filter by gender")
    caste: Optional[str] = Field(None, description="Filter by caste/social category")

class QueryResponse(BaseModel):
    answer: str = Field(..., description="LLM-generated answer text")
    citations: List[ChunkCitation] = Field(..., description="List of source document citations used in context")

class ProfileExtractRequest(BaseModel):
    user_message: str
    current_profile: Optional[UserProfile] = None

class RecommendationsRequest(BaseModel):
    user_message: str
    session_id: str = Field(..., description="Unique conversation session UUID")
    top_k: int = Field(5, ge=1, le=20)

class RecommendationsResponse(BaseModel):
    updated_profile: UserProfile
    eligible_schemes: List[dict] = Field(..., description="Ranked list of eligible or partially eligible schemes")
    ineligible_schemes: List[dict] = Field(..., description="Ranked list of ineligible schemes")
    missing_fields: List[str] = Field(..., description="Combined list of missing fields across candidates")
    explanation: str = Field(..., description="Qwen generated explanation for the top matched scheme")

class EligibilityCheckRequest(BaseModel):
    profile: UserProfile
    scheme_slug: str

# --- API Endpoints ---

@app.get("/")
def read_root():
    return FileResponse("frontend/code.html")

@app.get("/chatbot")
def read_chatbot():
    return FileResponse("frontend/chatbot.html")

@app.get("/chatbot.html")
def read_chatbot_html():
    return FileResponse("frontend/chatbot.html")

@app.get("/code.html")
def read_code_html():
    return FileResponse("frontend/code.html")

@app.get("/api/health")
def read_health():
    return {"status": "running", "message": "Government Scheme Matcher API is running."}

@app.post("/api/search", response_model=List[SearchResponseItem])
def search_schemes(req: SearchRequest):
    """
    Performs hybrid search (Dense + BM25) and reranks documents based on relevance.
    Exposes raw chunks for debugging and direct search needs.
    """
    global pipeline_inst
    if pipeline_inst is None:
        raise HTTPException(status_code=503, detail="RAG Pipeline not ready or failed to initialize.")
        
    # Soft Query Expansion: Append filter terms directly to the search query
    # to avoid strict exact-match failures in ChromaDB metadata.
    expanded_query = req.query
    if req.state and req.state.strip():
        expanded_query += f" {req.state.strip()}"
    if req.category and req.category.strip():
        expanded_query += f" {req.category.strip()}"
    if req.level and req.level.strip():
        expanded_query += f" {req.level.strip()}"
    if req.gender and req.gender.strip() and req.gender.strip().lower() not in ['all', 'prefer not to say', 'others']:
        expanded_query += f" {req.gender.strip()}"
    if req.caste and req.caste.strip() and req.caste.strip().lower() not in ['all', 'others']:
        expanded_query += f" {req.caste.strip()}"
        
    try:
        from scripts.retrieve import hybrid_search
        from scripts.rerank import rerank_results
        
        # Run hybrid search and reranking on the expanded query without strict metadata filters
        initial = hybrid_search(expanded_query, pipeline_inst.collection, pipeline_inst.embed_model, top_k=20, filters=None)
        reranked = rerank_results(expanded_query, initial, pipeline_inst.rerank_model, top_k=req.top_k)
        
        results = []
        for doc in reranked:
            meta = doc["metadata"]
            slug = meta.get("slug", "")
            source_url = pipeline_inst.slug_to_url.get(slug, f"https://www.myscheme.gov.in/schemes/{slug}")
            results.append(SearchResponseItem(
                chunk_id=doc["id"],
                content=doc["content"],
                scheme_name=meta.get("scheme_name", ""),
                section=meta.get("section", ""),
                rerank_score=doc.get("rerank_score", 0.0),
                rrf_score=doc.get("rrf_score", 0.0),
                source_url=source_url
            ))
        return results
    except Exception as e:
        logger.error(f"Error during search endpoint execution: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/query", response_model=QueryResponse)
def query_schemes(req: QueryRequest):
    """
    Retrieves relevant context, generates a detailed natural language answer using Qwen,
    and returns citations/references.
    """
    global pipeline_inst
    if pipeline_inst is None:
        raise HTTPException(status_code=503, detail="RAG Pipeline not ready or failed to initialize.")
        
    # Soft Query Expansion: Append filter terms directly to the search query
    expanded_query = req.query
    if req.state and req.state.strip():
        expanded_query += f" {req.state.strip()}"
    if req.category and req.category.strip():
        expanded_query += f" {req.category.strip()}"
    if req.level and req.level.strip():
        expanded_query += f" {req.level.strip()}"
    if req.gender and req.gender.strip() and req.gender.strip().lower() not in ['all', 'prefer not to say', 'others']:
        expanded_query += f" {req.gender.strip()}"
    if req.caste and req.caste.strip() and req.caste.strip().lower() not in ['all', 'others']:
        expanded_query += f" {req.caste.strip()}"
        
    try:
        result = pipeline_inst.query(expanded_query, filters=None)
        return QueryResponse(
            answer=result["answer"],
            citations=result["citations"]
        )
    except Exception as e:
        logger.error(f"Error during query endpoint execution: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/profile/extract", response_model=UserProfile)
def extract_profile_endpoint(req: ProfileExtractRequest):
    global pipeline_inst
    if pipeline_inst is None:
        raise HTTPException(status_code=503, detail="RAG Pipeline not ready or failed to initialize.")
    from src.services.profile_extractor import extract_profile
    try:
        updated = extract_profile(req.user_message, req.current_profile, pipeline_inst)
        return updated
    except Exception as e:
        logger.error(f"Error in profile extract endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/eligibility/check")
def check_eligibility_endpoint(req: EligibilityCheckRequest):
    global eligibility_engine_inst
    if eligibility_engine_inst is None:
        raise HTTPException(status_code=503, detail="Eligibility engine not ready.")
    try:
        report = eligibility_engine_inst.evaluate_scheme(req.scheme_slug, req.profile)
        return report
    except Exception as e:
        logger.error(f"Error in eligibility check endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/recommendations", response_model=RecommendationsResponse)
def get_recommendations(req: RecommendationsRequest):
    global pipeline_inst, eligibility_engine_inst, recommendation_engine_inst, session_manager_inst
    if pipeline_inst is None or eligibility_engine_inst is None or recommendation_engine_inst is None or session_manager_inst is None:
        raise HTTPException(status_code=503, detail="Services not ready or failed to initialize.")
        
    try:
        from src.services.profile_extractor import extract_profile
        from scripts.retrieve import hybrid_search
        from scripts.rerank import rerank_results
        
        # A. Load session profile from MongoDB (Phase 6.3)
        session = session_manager_inst.get_or_create_session(req.session_id)
        current_profile = session_manager_inst.get_session_profile(req.session_id)
        
        # B. Retrieve sliding window history for context (Phase 6.3)
        history = session_manager_inst.get_session_history(req.session_id, limit=4)
        
        # C. Update user profile from user message and history context (Phase 6.4)
        updated_profile = extract_profile(req.user_message, current_profile, history, pipeline_inst)
        
        # D. Save updated profile back to MongoDB (Phase 6.3)
        session_manager_inst.update_session_profile(req.session_id, updated_profile)
        
        # 2. Run deterministic candidate scheme filtering BEFORE retrieval (Phase 4.6)
        filter_report = recommendation_engine_inst.filter_candidate_schemes(updated_profile)
        eligible_slugs = filter_report["eligible_slugs"]
        missing_fields = filter_report["missing_fields"]
        reports = filter_report["reports"]
        
        # 3. Halt and Prompt Flow: If required attributes are missing, ask for them (Phase 4.4)
        if missing_fields:
            # Map machine names to user-friendly titles
            friendly_names = {
                "age": "Age (Years)",
                "gender": "Gender",
                "state": "Beneficiary State",
                "annual_family_income": "Annual Family Income",
                "category": "Caste / Social Category",
                "occupation": "Occupation",
                "education": "Education Level",
                "class12_percentage": "Class 12th Marks (%)",
                "class10_percentage": "Class 10th Marks (%)",
                "disability_status": "Disability Status (Yes/No)",
                "minority_status": "Minority Status (Yes/No)",
                "marital_status": "Marital Status",
                "farmer_status": "Farmer Status (Yes/No)",
                "labour_registration": "Labour Registration Status (Yes/No)"
            }
            bullet_points = [f"• {friendly_names.get(f, f.replace('_', ' ').title())}" for f in missing_fields]
            explanation = (
                "To accurately determine your eligibility, I still require the following information:\n\n"
                + "\n".join(bullet_points)
            )
            
            # Save User Message & AI request to history in MongoDB (Phase 6.3)
            session_manager_inst.add_session_message(req.session_id, "user", req.user_message)
            session_manager_inst.add_session_message(req.session_id, "assistant", explanation)
            
            return RecommendationsResponse(
                updated_profile=updated_profile,
                eligible_schemes=[],
                ineligible_schemes=[],
                missing_fields=missing_fields,
                explanation=explanation
            )
            
        # 4. Ineligible Termination Flow: Discard if zero eligible schemes (Phase 4.6)
        if not eligible_slugs:
            explanation = (
                "No eligible schemes found.\n\n"
                "Reason:\n"
                "You currently do not satisfy the mandatory eligibility requirements of any indexed government scheme."
            )
            
            # Save User Message & AI request to history in MongoDB (Phase 6.3)
            session_manager_inst.add_session_message(req.session_id, "user", req.user_message)
            session_manager_inst.add_session_message(req.session_id, "assistant", explanation)
            
            return RecommendationsResponse(
                updated_profile=updated_profile,
                eligible_schemes=[],
                ineligible_schemes=[],
                missing_fields=[],
                explanation=explanation
            )
            
        # 5. Build soft query expansion search string
        expanded_query = req.user_message
        if updated_profile.state:
            expanded_query += f" {updated_profile.state}"
        if updated_profile.category:
            expanded_query += f" {updated_profile.category}"
        if updated_profile.gender:
            expanded_query += f" {updated_profile.gender}"
        if updated_profile.occupation:
            expanded_query += f" {updated_profile.occupation}"
        if updated_profile.education:
            expanded_query += f" {updated_profile.education}"
            
        # 6. Retrieve and Rerank candidates restricted to eligible subset (Phase 4.7)
        initial_candidates = hybrid_search(
            expanded_query, 
            pipeline_inst.collection, 
            pipeline_inst.embed_model, 
            top_k=20, 
            filters={"slug": {"$in": eligible_slugs}}
        )
        
        # Add source URL to initial candidate metadata for retrieval
        for doc in initial_candidates:
            slug = doc["metadata"].get("slug", "")
            doc["source_url"] = pipeline_inst.slug_to_url.get(slug, f"https://www.myscheme.gov.in/schemes/{slug}")
            doc["documents_required"] = pipeline_inst.slug_to_docs.get(slug, "")
            doc["scheme_name"] = doc["metadata"].get("scheme_name", "")
            doc["section"] = doc["metadata"].get("section", "")
            
        # Rerank
        reranked_candidates = rerank_results(
            expanded_query, 
            initial_candidates, 
            pipeline_inst.rerank_model, 
            top_k=10,
            deduplicate=True
        )
        
        # 7. Rank schemes using pre-evaluated eligibility reports (Phase 4.8)
        report = recommendation_engine_inst.rank_schemes(reranked_candidates, updated_profile, reports)
        
        eligible_ranked = report["eligible_schemes"][:req.top_k]
        ineligible_ranked = report["ineligible_schemes"][:req.top_k]
        
        # 8. Explain eligibility matching (Phase 4.9) using Qwen
        explanation = "No matching schemes found."
        
        if eligible_ranked:
            # Explain the top matching scheme
            top_scheme = eligible_ranked[0]
            scheme_name = top_scheme["scheme_name"]
            el_report = top_scheme["eligibility_report"]
            
            explanation_prompt = (
                "You are a helpful and accurate government schemes advisor. "
                "Explain the user's eligibility for the scheme based on the structured verification results.\n"
                "Keep the explanation concise, user-friendly, and formatted with markdown bullet points.\n"
                "Use emojis: ✓ for met criteria, ✗ for failed criteria, and ? for missing/requested details.\n"
                "Clearly state the user's eligibility percentage at the beginning (e.g., 'You are 85% eligible...' or 'You are 85 percentage eligible...'). "
                "Do NOT use decimal fraction representations (such as '0.85' or '0.85 eligible') to state the eligibility; always convert it and state it clearly as a percentage.\n"
                "Do NOT list profile fields as missing ('?') in the explanation unless they are explicitly present in the 'Missing/Requested Fields' list provided in the Verification Results below. If a field is not in that list, do not ask the user for it or mark it with '?'.\n\n"
                f"Scheme Name: {scheme_name}\n"
                f"User Profile: {json.dumps(updated_profile.dict() if hasattr(updated_profile, 'dict') else updated_profile.model_dump())}\n"
                f"Verification Results:\n"
                f"- Eligibility Percentage: {el_report['eligibility_score']}%\n"
                f"- Matched/Passed Rules: {', '.join(el_report['matched_rules']) if el_report['matched_rules'] else 'None'}\n"
                f"- Failed Rules: {', '.join(el_report['failed_rules']) if el_report['failed_rules'] else 'None'}\n"
                f"- Missing/Requested Fields: {', '.join(el_report['missing_fields']) if el_report['missing_fields'] else 'None'}\n\n"
                "Explanation:"
            )
            
            messages = [
                {"role": "system", "content": "You are a helpful government schemes advisor."},
                {"role": "user", "content": explanation_prompt}
            ]
            
            explanation = pipeline_inst.generate_chat_response(messages)
            
        elif ineligible_ranked:
            # Explain why they failed constraints for the top candidate
            top_ineligible = ineligible_ranked[0]
            scheme_name = top_ineligible["scheme_name"]
            el_report = top_ineligible["eligibility_report"]
            
            explanation_prompt = (
                "You are a helpful government schemes advisor. Explain politely why the user is not eligible for the scheme based on the failed constraints.\n"
                "Keep the explanation concise and formatted with markdown bullet points.\n"
                "Use emojis: ✓ for met criteria, ✗ for failed criteria.\n"
                "Clearly state that the user is 0% eligible (or 0 percentage eligible) for this scheme, and do NOT represent it as a decimal fraction like 0.0.\n"
                "Do NOT list profile fields as missing ('?') in the explanation unless they are explicitly present in the 'Missing/Requested Fields' list in the Verification Results below. If a field is not in that list, do not ask the user for it or mark it with '?'.\n\n"
                f"Scheme Name: {scheme_name}\n"
                f"User Profile: {json.dumps(updated_profile.dict() if hasattr(updated_profile, 'dict') else updated_profile.model_dump())}\n"
                f"Verification Results:\n"
                f"- Eligibility Percentage: {el_report['eligibility_score']}%\n"
                f"- Matched/Passed Rules: {', '.join(el_report['matched_rules']) if el_report['matched_rules'] else 'None'}\n"
                f"- Failed Rules: {', '.join(el_report['failed_rules']) if el_report['failed_rules'] else 'None'}\n\n"
                "Explanation:"
            )
            
            messages = [
                {"role": "system", "content": "You are a helpful government schemes advisor."},
                {"role": "user", "content": explanation_prompt}
            ]
            
            explanation = pipeline_inst.generate_chat_response(messages)
            
        # Save User Message & AI response turns to MongoDB (Phase 6.3)
        session_manager_inst.add_session_message(req.session_id, "user", req.user_message)
        session_manager_inst.add_session_message(
            req.session_id, 
            "assistant", 
            explanation,
            eligible_schemes=eligible_ranked,
            citations=[{"scheme_name": s["scheme_name"], "section": s["section"], "source_url": s["source_url"]} for s in eligible_ranked]
        )
            
        return RecommendationsResponse(
            updated_profile=updated_profile,
            eligible_schemes=eligible_ranked,
            ineligible_schemes=ineligible_ranked,
            missing_fields=missing_fields,
            explanation=explanation
        )
    except Exception as e:
        logger.error(f"Error in recommendations endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/session/{session_id}")
def get_session_endpoint(session_id: str):
    global session_manager_inst
    if session_manager_inst is None:
        raise HTTPException(status_code=503, detail="Session manager not ready.")
    try:
        session = session_manager_inst.get_or_create_session(session_id)
        profile_data = session.get("user_profile", {})
        messages = session.get("messages", [])
        return {
            "session_id": session_id,
            "user_profile": profile_data,
            "messages": messages[-20:]
        }
    except Exception as e:
        logger.error(f"Error retrieving session {session_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/session/{session_id}/profile")
def update_profile_endpoint(session_id: str, profile: UserProfile):
    global session_manager_inst
    if session_manager_inst is None:
        raise HTTPException(status_code=503, detail="Session manager not ready.")
    try:
        session_manager_inst.update_session_profile(session_id, profile)
        return {"status": "success", "profile": profile}
    except Exception as e:
        logger.error(f"Error updating profile for session {session_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.main:app", host="0.0.0.0", port=8000, reload=True)
