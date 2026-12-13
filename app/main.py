
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from google import genai
from pypdf import PdfReader
from io import BytesIO

# Load .env from either project folder or app folder
APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR / ".env")
load_dotenv(APP_DIR.parent / ".env", override=False)

app = FastAPI(
    title="TIW AI",
    description="AI technology and automation for everyone",
    version="1.0.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5500"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/")
def home():
    return {
        "company": "TIW AI",
        "message": "Welcome to TIW AI",
        "status": "running",
        "product": "TIW Career AI"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "message": "TIW AI backend is working!"
    }


class CareerRequest(BaseModel):
    resume: str = Field(min_length=30, max_length=12000)
    job_description: str = Field(min_length=30, max_length=12000)


@app.post("/analyze")
def analyze_career(data: CareerRequest):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Gemini API key not found. Check your .env file."
        )

    prompt = f"""
You are TIW Career AI, a professional career assistant.

Analyze the candidate's resume against the job description.

Provide these sections:

1. Overall Match
Give an approximate match percentage.

2. Matching Skills
Identify relevant skills and experience.

3. Missing Skills
Identify skills the candidate should improve.

4. Resume Improvements
Give practical suggestions without inventing experience.

5. Interview Preparation
Generate five interview questions with sample answers.

6. Action Plan
Suggest five next steps for the candidate.

Be professional, clear and honest.

RESUME:
{data.resume}

JOB DESCRIPTION:
{data.job_description}
"""

    try:
        client = genai.Client(api_key=api_key)

        response = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=prompt
        )

        return {
            "success": True,
            "product": "TIW Career AI",
            "analysis": response.text
        }

    except Exception as error:
        print("Gemini API error:", error)

        raise HTTPException(
            status_code=502,
            detail="AI request failed. Check your API key, model access and usage limits."
        )

@app.post("/analyze-pdf")
async def analyze_pdf(
    resume_file: UploadFile = File(...),
    job_description: str = Form(...)
):
    # Check PDF file
    if not resume_file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF file."
        )

    # Read PDF
    contents = await resume_file.read()

    if len(contents) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="PDF must be smaller than 5 MB."
        )

    try:
        pdf = PdfReader(BytesIO(contents))

        resume_text = "\n".join(
            page.extract_text() or ""
            for page in pdf.pages
        ).strip()

        if not resume_text:
            raise HTTPException(
                status_code=400,
                detail="No readable text found in this PDF."
            )

        # Send extracted text to existing AI analysis function
        request_data = CareerRequest(
            resume=resume_text,
            job_description=job_description
        )

        return analyze_career(request_data)

    except HTTPException:
        raise

    except Exception as error:
        print("PDF processing error:", error)
        raise HTTPException(
            status_code=400,
            detail="Could not read this PDF. Please try another PDF."
        )
