#!/usr/bin/env python3

import re
from app.services.intelligent_parser import IntelligentResumeParser
from app.services.pdf_extractor import PDFExtractor

def debug_regex():
    """Debug the regex patterns for location extraction"""
    
    # Initialize parser
    parser = IntelligentResumeParser()
    
    # Extract text from PDF
    extractor = PDFExtractor()
    with open("test_resume.pdf", "rb") as f:
        pdf_content = f.read()
    
    text = extractor.extract_text(pdf_content)
    
    if not text:
        print("ERROR: Could not extract text from PDF")
        return
    
    # Preprocess text like the parser does
    cleaned_text = parser._preprocess_for_spacy(text)
    
    print("=== PREPROCESSED TEXT (first 200 chars) ===")
    print(cleaned_text[:200])
    print("...")
    
    # Test each regex pattern
    location_patterns = [
        r'location[:\s]+([A-Za-z\s,]+?)(?=\s+(?:linkedin|email|phone|professional|technical|experience|education|projects|certifications|languages|summary|objective|profile|about|overview))',
        r'address[:\s]+([A-Za-z\s,]+?)(?=\s+(?:linkedin|email|phone|professional|technical|experience|education|projects|certifications|languages|summary|objective|profile|about|overview))',
        r'location[:\s]+([A-Za-z\s,]+?)(?=\s+[A-Z][A-Z\s]+)',  # Stop at ALL CAPS section headers
        r'location[:\s]+([A-Za-z\s,]+?)(?=\s+Linked)',  # Stop at LinkedIn
        r'location[:\s]+([A-Za-z\s,]+?)(?=\s+PROFESSIONAL)',  # Stop at PROFESSIONAL SUMMARY
    ]
    
    print("\n=== REGEX PATTERN TESTING ===")
    for i, pattern in enumerate(location_patterns, 1):
        print(f"\nPattern {i}: {pattern}")
        matches = re.findall(pattern, cleaned_text, re.IGNORECASE)
        if matches:
            print(f"  Found: {matches}")
            for match in matches:
                print(f"    Length: {len(match)}")
                print(f"    Content: '{match}'")
        else:
            print("  No matches found")
    
    # Test a simpler approach
    print("\n=== SIMPLER APPROACH ===")
    
    # Find the location: part
    location_match = re.search(r'location[:\s]+([^A-Z]+?)(?=\s+[A-Z][A-Z\s]+)', cleaned_text, re.IGNORECASE)
    if location_match:
        print(f"Simple match: '{location_match.group(1)}'")
    
    # Try to find the exact text around location
    location_context = re.search(r'location[:\s]+([^A-Z]+?)(?=\s+Linked)', cleaned_text, re.IGNORECASE)
    if location_context:
        print(f"Context match: '{location_context.group(1)}'")
    
    # Try to find the exact text around location with more context
    print("\n=== CONTEXT AROUND LOCATION ===")
    location_index = cleaned_text.lower().find('location:')
    if location_index != -1:
        start = max(0, location_index - 20)
        end = min(len(cleaned_text), location_index + 100)
        context = cleaned_text[start:end]
        print(f"Context: '{context}'")
        
        # Try to extract location from this context
        location_extract = re.search(r'location[:\s]+([^A-Z]+?)(?=\s+Linked)', context, re.IGNORECASE)
        if location_extract:
            print(f"Extracted: '{location_extract.group(1)}'")

if __name__ == "__main__":
    debug_regex() 