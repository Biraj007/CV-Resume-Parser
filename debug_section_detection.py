#!/usr/bin/env python3

from app.services.pdf_extractor import PDFExtractor
from app.services.intelligent_parser import IntelligentResumeParser
import spacy

def debug_section_detection():
    # Load the PDF and extract text
    pdf_extractor = PDFExtractor()
    text = pdf_extractor.extract_text(open('test_resume.pdf', 'rb').read())
    
    # Load spaCy model
    nlp = spacy.load("en_core_web_sm")
    doc = nlp(text)
    
    # Create parser instance
    parser = IntelligentResumeParser()
    
    # Test section detection on each line
    lines = text.split('\n')
    print("=== SECTION DETECTION DEBUG ===")
    
    for i, line in enumerate(lines):
        if line.strip():  # Only check non-empty lines
            section_found = parser._detect_section_with_spacy(line, doc)
            if section_found:
                print(f"Line {i}: '{line.strip()}' -> {section_found}")
    
    print("\n=== LOOKING FOR EXPERIENCE SECTION ===")
    for i, line in enumerate(lines):
        if 'experience' in line.lower() or 'professional' in line.lower():
            print(f"Line {i}: '{line.strip()}'")
            section_found = parser._detect_section_with_spacy(line, doc)
            print(f"  Section detected: {section_found}")

if __name__ == "__main__":
    debug_section_detection() 