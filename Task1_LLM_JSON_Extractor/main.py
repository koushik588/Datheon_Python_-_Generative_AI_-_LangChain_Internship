
import os
import json
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field


# Load environment variables
load_dotenv()

# Initialize OpenAI client
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


# Define invoice data structure
class InvoiceData(BaseModel):
    invoice_number: str = Field(description="Unique invoice number")
    customer_name: str = Field(description="Name of the customer")
    invoice_date: str = Field(description="Invoice date in YYYY-MM-DD format")
    item: str = Field(description="Purchased product or item")
    quantity: int = Field(description="Number of items purchased")
    unit_price: float = Field(description="Price of one item")
    total_amount: float = Field(description="Total invoice amount")


# Define prompt template
PROMPT_TEMPLATE = """
You are an expert invoice data extraction assistant.

Extract these fields:
- invoice_number
- customer_name
- invoice_date
- item
- quantity
- unit_price
- total_amount

Do not invent missing information.
Convert dates into YYYY-MM-DD format.
Return structured JSON.

Invoice Text:
{invoice_text}
"""


# Extract invoice information using OpenAI

def extract_invoice(invoice_text: str) -> InvoiceData:

    prompt = PROMPT_TEMPLATE.format(
        invoice_text=invoice_text
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=InvoiceData
        )
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    validated_data = InvoiceData.model_validate_json(
        response.text
    )

    return validated_data


# Main function
def main():

    input_path = Path("data/sample_invoice.txt")
    output_path = Path("output/extracted_invoice.json")

    # Read invoice text
    invoice_text = input_path.read_text(encoding="utf-8")

    # Extract invoice information
    result = extract_invoice(invoice_text)

    # Validate extracted information
    validated_data = InvoiceData.model_validate(
        result.model_dump()
    )

    # Create output folder
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save JSON output
    output_path.write_text(
        json.dumps(validated_data.model_dump(), indent=4),
        encoding="utf-8"
    )

    print("\nInvoice extraction completed!")
    print(json.dumps(validated_data.model_dump(), indent=4))
    print(f"\nJSON file saved at: {output_path}")


# Run program
if __name__ == "__main__":
    main()
