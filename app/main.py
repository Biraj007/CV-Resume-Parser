from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import sys
import os
import logging
import time

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from app.services.pdf_extractor import PDFExtractor
    from app.services.intelligent_parser import IntelligentResumeParser
    from app.models.resume import ResumeData, ParsingMetadata, SpacyMetadata
except ImportError:
    from services.pdf_extractor import PDFExtractor
    from services.intelligent_parser import IntelligentResumeParser
    from models.resume import ResumeData, ParsingMetadata, SpacyMetadata


app = FastAPI(
    title="spaCy Resume Parser API", 
    version="6.0.0",
    description="Advanced resume parser powered by spaCy NLP for intelligent extraction and analysis"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pdf_extractor = PDFExtractor()
intelligent_parser = IntelligentResumeParser()

@app.post("/parse-resume", response_model=ResumeData)
async def parse_resume(file: UploadFile = File(None)):
    """Parse resume from PDF file using spaCy NLP and return structured data"""
    if not file:
        raise HTTPException(status_code=400, detail="PDF file must be provided")
    
    start_time = time.time()
    
    try:
        if not file.filename.lower().endswith('.pdf'):
            raise HTTPException(status_code=400, detail="Only PDF files are supported")
        
        if file.size > 10 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="File size too large. Max 10MB allowed")
        
        content = await file.read()
        
        if len(content) == 0:
            raise HTTPException(status_code=400, detail="Empty PDF file")
        
        # Extract text optimized for spaCy
        extracted_text = pdf_extractor.extract_text(content)
        if not extracted_text:
            raise HTTPException(
                status_code=400, 
                detail="Could not extract text from PDF. The PDF might be corrupted, password-protected, or contain only images."
            )
        
        if len(extracted_text.strip()) < 50:
            raise HTTPException(
                status_code=400, 
                detail=f"Extracted text is too short ({len(extracted_text.strip())} characters). The PDF might be empty or contain only images."
            )
        
        # Parse with spaCy NLP
        parsed_data = intelligent_parser.parse_resume(extracted_text)
        
        # Add spaCy-specific metadata
        processing_time = (time.time() - start_time) * 1000  # Convert to milliseconds
        
        # Create spaCy metadata
        spacy_metadata = SpacyMetadata(
            model_used="en_core_web_sm",
            processing_time_ms=processing_time,
            text_preprocessing_applied=["whitespace_normalization", "pdf_artifact_removal", "camelcase_fix"]
        )
        
        # Create parsing metadata
        parsing_metadata = ParsingMetadata(
            text_length=len(extracted_text),
            parsing_method="spacy_nlp",
            extraction_quality="nlp_optimized",
            skills_method="spacy_ner_pattern",
            other_fields_method="spacy_ner",
            spacy_metadata=spacy_metadata
        )
        
        parsed_data['parsing_metadata'] = parsing_metadata
        
        resume_data = ResumeData(**parsed_data)
        
        return resume_data
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error parsing resume: {str(e)}")

@app.get("/health")
async def health_check():
    return {
        "status": "healthy", 
        "message": "spaCy Resume Parser API is running",
        "version": "6.0.0",
        "parsing_method": "spacy_nlp",
        "nlp_model": "en_core_web_sm",
        "optimization": "spacy_focused"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)