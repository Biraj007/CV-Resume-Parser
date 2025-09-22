#!/usr/bin/env python3
"""
Debug script to test location extraction
"""

import sys
import os

# Add the app directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), 'app'))

from services.intelligent_parser import IntelligentResumeParser

def debug_location_extraction():
    """Debug location extraction specifically"""
    
    print("Debugging Location Extraction")
    print("=" * 40)
    
    # Initialize the parser
    intelligent_parser = IntelligentResumeParser()
    
    # Test text with location
    test_text = """
    RAHUL KUMAR SHARMA
    Software Engineer
    Email: rahul.sharma@email.com
    Phone: +91 98765 43210
    Location: Bangalore, Karnataka
    
    SUMMARY
    Experienced software engineer with expertise in AWS and Docker.
    """
    
    print("Test Text:")
    print(test_text)
    print()
    
    # Parse with spaCy
    doc = intelligent_parser.nlp(test_text)
    
    print("spaCy Entities:")
    for ent in doc.ents:
        print(f"  {ent.text} -> {ent.label_}")
    print()
    
    # Test location extraction
    sections = {}
    location = intelligent_parser._extract_location_with_spacy(doc, sections)
    print(f"Extracted Location: '{location}'")
    print()
    
    # Test location validation
    test_locations = ["Spring Framework", "React", "Bangalore, Karnataka", "Mumbai, Maharashtra"]
    for loc in test_locations:
        is_valid = intelligent_parser._is_valid_location(loc)
        print(f"'{loc}' -> Valid: {is_valid}")

if __name__ == "__main__":
    debug_location_extraction() 