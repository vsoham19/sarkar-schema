import json
import re
from typing import Optional
from pydantic import BaseModel, Field

class UserProfile(BaseModel):
    age: Optional[int] = Field(None, description="Age of the user")
    gender: Optional[str] = Field(None, description="Gender of the user (lowercase, e.g. male, female, transgender)")
    state: Optional[str] = Field(None, description="State of residence (lowercase, e.g. gujarat, maharashtra)")
    annual_family_income: Optional[float] = Field(None, description="Annual family income in Rupees")
    category: Optional[str] = Field(None, description="Caste/Social Category (lowercase, e.g. general, obc, sc, st, ews)")
    occupation: Optional[str] = Field(None, description="Occupation of the user (lowercase, e.g. student, farmer, unemployed)")
    education: Optional[str] = Field(None, description="Education level (lowercase, e.g. 10th pass, 12th pass, graduate)")
    class12_percentage: Optional[float] = Field(None, description="12th class marks in percentage (e.g. 60.0)")
    class10_percentage: Optional[float] = Field(None, description="10th class marks in percentage (e.g. 75.5)")
    disability_status: Optional[str] = Field(None, description="Disability status (lowercase, yes or no)")
    minority_status: Optional[str] = Field(None, description="Minority status (lowercase, yes or no)")
    marital_status: Optional[str] = Field(None, description="Marital status (lowercase, single, married, widowed, divorced)")
    farmer_status: Optional[str] = Field(None, description="Farmer status (lowercase, yes or no)")
    labour_registration: Optional[str] = Field(None, description="Labour registration status (lowercase, yes or no)")

def extract_profile(user_message: str, current_profile: UserProfile, history: list, pipeline_inst) -> UserProfile:
    """
    Extracts or updates the UserProfile based on the user's message and recent history using Qwen.
    """
    if current_profile is None:
        current_profile = UserProfile()
        
    system_prompt = (
        "You are a structured profile extractor. Your job is to update a user's structured profile based on their conversation query.\n"
        "Output ONLY a valid JSON object matching this schema:\n"
        "{\n"
        '  "age": int or null,\n'
        '  "gender": str or null,\n'
        '  "state": str or null,\n'
        '  "annual_family_income": float or null,\n'
        '  "category": str or null,\n'
        '  "occupation": str or null,\n'
        '  "education": str or null,\n'
        '  "class12_percentage": float or null,\n'
        '  "class10_percentage": float or null,\n'
        '  "disability_status": str or null,\n'
        '  "minority_status": str or null,\n'
        '  "marital_status": str or null,\n'
        '  "farmer_status": str or null,\n'
        '  "labour_registration": str or null\n'
        "}\n\n"
        "Rules:\n"
        "1. Keep existing profile values unless the user explicitly contradicts or updates them.\n"
        "2. All string values should be normalized to lowercase (e.g. state names like \"gujarat\", categories like \"general\", \"obc\", status like \"yes\", \"no\", \"single\", \"married\").\n"
        "3. Parse family income numbers. E.g. \"500000\", \"500k\", \"5 lakh\", \"5l\" should be parsed as 500000.0. E.g. \"2.5 LPA\" or \"2.5 lakh\" should be parsed as 250000.0.\n"
        "4. Parse standard results or marks (class 10 and 12). E.g. \"60 percentage\", \"60%\", \"60 marks\" should be parsed as 60.0.\n"
        "5. Use the dialogue history context to resolve replies to previous questions. E.g. if the assistant asked for class 12 marks, and the user said '65', map 65.0 to 'class12_percentage'.\n"
        "6. Output ONLY the JSON object. Do not include markdown wrapper blocks (```json) or explanations."
    )
    
    current_profile_json = current_profile.dict() if hasattr(current_profile, 'dict') else current_profile.model_dump()
    
    # Format dialogue history turns
    history_text = ""
    if history:
        for msg in history[-4:]:
            role = msg.get("role", "user").title()
            content = msg.get("content", "")
            history_text += f"{role}: {content}\n"
            
    user_content = f"Current Profile: {json.dumps(current_profile_json)}\n"
    if history_text:
        user_content += f"Recent Dialogue History:\n{history_text}\n"
    user_content += f"Latest User Message: {user_message}"
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content}
    ]
    
    try:
        generated_text = pipeline_inst.generate_chat_response(messages)
        
        # Clean JSON fences if present
        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", generated_text, re.DOTALL)
        if json_match:
            clean_json = json_match.group(1).strip()
        else:
            first_brace = generated_text.find('{')
            last_brace = generated_text.rfind('}')
            if first_brace != -1 and last_brace != -1:
                clean_json = generated_text[first_brace:last_brace+1].strip()
            else:
                clean_json = generated_text
                
        parsed = json.loads(clean_json)
        
        # Merge values into new profile
        new_profile_dict = {}
        for field in UserProfile.__fields__.keys():
            val = parsed.get(field, None)
            # If the LLM returned null or omitted, fallback to current profile's value
            if val is None or val == "":
                new_profile_dict[field] = current_profile_json.get(field)
            else:
                # String normalization
                if isinstance(val, str):
                    val = val.lower().strip()
                new_profile_dict[field] = val
                
        return UserProfile(**new_profile_dict)
    except Exception as e:
        # Fallback to current profile if extraction fails
        print(f"Error during profile extraction: {e}")
        return current_profile
