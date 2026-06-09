import os
import json
from typing import List
import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field
import instructor
from openai import OpenAI

# Load environment variables from the .env file
load_dotenv()

# Initialize the OpenAI client wrapped with Instructor for structured outputs
# API NOTE: Instructor modifies the client to accept a 'response_model' argument,
# forcing the LLM to output valid JSON matching your Pydantic schema.
client = instructor.from_openai(OpenAI(api_key=os.getenv("OPENAI_API_KEY")))

# -------------------------------------------------------------------
# 1. Define the Desired Output Structure
# -------------------------------------------------------------------

class TagInfo(BaseModel):
    tag: str = Field(..., description="The category tag assigned to the ticket.")
    confidence: float = Field(..., description="Confidence score between 0.0 and 1.0.")

class TicketAnalysis(BaseModel):
    # This guarantees the LLM returns exactly a top-3 list
    top_3_tags: List[TagInfo] = Field(..., description="The top 3 most probable tags for the ticket, ordered by probability.")

# -------------------------------------------------------------------
# 2. Define the Prompting Techniques
# -------------------------------------------------------------------

def get_zero_shot_prompt(ticket_text: str, allowed_tags: List[str]) -> str:
    """Creates a basic zero-shot prompt instructing the model on the task."""
    return f"""
    You are an AI support ticket classification assistant.
    Analyze the following support ticket and classify it into the top 3 most probable categories from the allowed list.
    
    Allowed Tags: {', '.join(allowed_tags)}
    
    Ticket Text:
    "{ticket_text}"
    """

def get_few_shot_prompt(ticket_text: str, allowed_tags: List[str]) -> str:
    """Creates a few-shot prompt with examples to guide the model's accuracy."""
    return f"""
    You are an AI support ticket classification assistant.
    Analyze the following support ticket and classify it into the top 3 most probable categories from the allowed list.
    
    Allowed Tags: {', '.join(allowed_tags)}
    
    ---
    Example 1:
    Ticket: "My screen is completely black when I try to boot up my laptop, and I hear a clicking sound."
    Output Top 3 Tags: Hardware Issue, Boot Failure, Laptop Screen
    
    Example 2:
    Ticket: "Can I get a refund for my subscription? I forgot to cancel it before the renewal date."
    Output Top 3 Tags: Billing, Refund Request, Subscription Management
    
    Example 3:
    Ticket: "I am trying to reset my password but the verification link expires before it hits my inbox."
    Output Top 3 Tags: Authentication, Password Reset, Email Delivery
    ---
    
    Now classify this ticket:
    Ticket Text:
    "{ticket_text}"
    """

# -------------------------------------------------------------------
# 3. Main Classification Function
# -------------------------------------------------------------------

def tag_ticket(ticket_text: str, allowed_tags: List[str], method: str = "few-shot") -> TicketAnalysis:
    """
    Sends the ticket to the LLM and returns the structured top 3 tags.
    
    API NOTE: 
    - We use 'gpt-4o-mini' as it is fast, highly accurate for classification, and cost-effective.
    - 'response_model=TicketAnalysis' enforces that the output matches our Pydantic structure.
    - Adjust 'temperature' closer to 0.0 for deterministic classification results.
    """
    if method == "zero-shot":
        prompt = get_zero_shot_prompt(ticket_text, allowed_tags)
    else:
        prompt = get_few_shot_prompt(ticket_text, allowed_tags)
        
    try:
        response: TicketAnalysis = client.chat.completions.create(
            model="gpt-4o-mini",
            response_model=TicketAnalysis,
            temperature=0.2, 
            messages=[
                {"role": "system", "content": "You are a precise backend classification system."},
                {"role": "user", "content": prompt}
            ]
        )
        return response
    except Exception as e:
        print(f"Error calling the API: {e}")
        return TicketAnalysis(top_3_tags=[])

# -------------------------------------------------------------------
# 4. Running the Pipeline
# -------------------------------------------------------------------

if __name__ == "__main__":
    # Define your taxonomy of support categories
    allowed_categories = [
        "Billing", "Hardware Issue", "Software Bug", "Network/Wi-Fi", 
        "Account Access", "Feature Request", "Refund Request", "Security"
    ]
    
    # Mocking your dataset (In production, load this via pd.read_csv())
    mock_dataset = pd.DataFrame({
        "ticket_id": [101, 102],
        "text": [
            "I cannot connect to the office router since morning. It keeps saying authentication error.",
            "I noticed a double charge on my credit card statement for this month's premium tier."
        ]
    })
    
    print("--- Processing Zero-Shot vs Few-Shot Testing ---\n")
    
    for idx, row in mock_dataset.iterrows():
        print(f"Ticket ID {row['ticket_id']}: {row['text']}")
        
        # Test Few-Shot Method
        few_shot_result = tag_ticket(row['text'], allowed_categories, method="few-shot")
        print("  [Few-Shot] Top 3 Predicted Tags:")
        for i, item in enumerate(few_shot_result.top_3_tags, 1):
            print(f"    {i}. {item.tag} (Confidence: {item.confidence:.2f})")
            
        print("-" * 50)