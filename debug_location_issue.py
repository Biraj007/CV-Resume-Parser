#!/usr/bin/env python3

import spacy
import re
from app.services.intelligent_parser import IntelligentResumeParser
from app.services.pdf_extractor import PDFExtractor

def debug_location_extraction():
    """Debug the location extraction issue"""
    
    # Load spaCy model
    nlp = spacy.load("en_core_web_sm")
    
    # Initialize parser
    parser = IntelligentResumeParser()
    
    # Extract text from PDF - read as bytes like the main app does
    extractor = PDFExtractor()
    with open("test_resume.pdf", "rb") as f:
        pdf_content = f.read()
    
    text = extractor.extract_text(pdf_content)
    
    if not text:
        print("ERROR: Could not extract text from PDF")
        return
    
    print("=== EXTRACTED TEXT (first 20 lines) ===")
    lines = text.split('\n')[:20]
    for i, line in enumerate(lines, 1):
        print(f"{i:2d}: {line}")
    
    print("\n=== SPAcy DOCUMENT ENTITIES ===")
    doc = nlp(text)
    
    # Check all entities
    print("All entities found:")
    for ent in doc.ents:
        print(f"  {ent.text} ({ent.label_})")
    
    # Check specifically for GPE and LOC entities
    print("\nGPE entities:")
    for ent in doc.ents:
        if ent.label_ == 'GPE':
            print(f"  {ent.text}")
    
    print("\nLOC entities:")
    for ent in doc.ents:
        if ent.label_ == 'LOC':
            print(f"  {ent.text}")
    
    # Test the location extraction method directly
    print("\n=== TESTING LOCATION EXTRACTION METHOD ===")
    
    # Create a mock sections dict
    sections = {}
    
    # Test the location extraction
    location = parser._extract_location_with_spacy(doc, sections)
    print(f"Extracted location: '{location}'")
    
    # Test the validation method
    print(f"Is 'React' valid location? {parser._is_valid_location('React')}")
    print(f"Is 'React.js' valid location? {parser._is_valid_location('React.js')}")
    print(f"Is 'react' valid location? {parser._is_valid_location('react')}")
    
    # Check if "React" appears in the text
    print(f"\nDoes 'React' appear in text? {'React' in text}")
    print(f"Does 'react' appear in text? {'react' in text}")
    
    # Search for "React" in the text
    react_matches = re.findall(r'\bReact\b', text, re.IGNORECASE)
    print(f"React matches found: {react_matches}")
    
    # Test the full extraction process step by step
    print("\n=== STEP-BY-STEP EXTRACTION ===")
    
    # Extract sections
    sections = parser._extract_sections_with_spacy(doc, text)
    print(f"Sections found: {list(sections.keys())}")
    
    # Extract all data
    result = parser._extract_all_data_with_spacy(doc, sections, text)
    print(f"Location after _extract_all_data_with_spacy: '{result.get('location', 'NOT FOUND')}'")
    
    # Calculate confidence
    confidence = parser._calculate_spacy_confidence(result, doc)
    result['confidence_score'] = confidence
    print(f"Location after confidence calculation: '{result.get('location', 'NOT FOUND')}'")
    
    # Clean final result
    result = parser._clean_final_result(result)
    print(f"Location after _clean_final_result: '{result.get('location', 'NOT FOUND')}'")
    
    # Test with preprocessing like the main parse_resume method
    print("\n=== TESTING WITH PREPROCESSING ===")
    
    # Preprocess text like parse_resume does
    cleaned_text = parser._preprocess_for_spacy(text)
    print(f"Original text length: {len(text)}")
    print(f"Cleaned text length: {len(cleaned_text)}")
    
    # Create new doc with cleaned text
    cleaned_doc = nlp(cleaned_text)
    
    # Extract sections with cleaned text
    cleaned_sections = parser._extract_sections_with_spacy(cleaned_doc, cleaned_text)
    print(f"Cleaned sections found: {list(cleaned_sections.keys())}")
    
    # Extract all data with cleaned text
    cleaned_result = parser._extract_all_data_with_spacy(cleaned_doc, cleaned_sections, cleaned_text)
    print(f"Location with cleaned text: '{cleaned_result.get('location', 'NOT FOUND')}'")
    
    # Check the full parsing result
    print("\n=== FULL PARSING RESULT ===")
    final_result = parser.parse_resume(text)
    print(f"Final location: '{final_result.get('location', 'NOT FOUND')}'")
    
    # Check if location is being overridden somewhere
    print(f"Location confidence: {final_result.get('confidence_score', 'NOT FOUND')}")

if __name__ == "__main__":
    debug_location_extraction() 