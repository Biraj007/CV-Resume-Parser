import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.services.pdf_extractor import PDFExtractor
from app.services.intelligent_parser import IntelligentResumeParser

def debug_experience_text():
    # Create instances
    pdf_extractor = PDFExtractor()
    intelligent_parser = IntelligentResumeParser()
    
    # Read the PDF file
    with open("test_resume.pdf", "rb") as f:
        content = f.read()
    
    # Extract text
    extracted_text = pdf_extractor.extract_text(content)
    
    print("EXTRACTED TEXT:")
    print("=" * 50)
    print(extracted_text)
    print("\n" + "=" * 50)
    
    # Look for experience-related lines
    lines = extracted_text.split('\n')
    print("\nEXPERIENCE-RELATED LINES:")
    print("=" * 50)
    
    for i, line in enumerate(lines):
        line = line.strip()
        if any(keyword in line.lower() for keyword in ['senior', 'software', 'engineer', 'developer', 'tech', 'corp', 'present', 'january', '2023']):
            print(f"Line {i}: {line}")
    
    # Test the job header parsing on specific lines
    print("\nJOB HEADER PARSING TESTS:")
    print("=" * 50)
    
    test_lines = [
        "Senior Software Engineer - TechCorp - January 2023 - Present",
        "Senior Software Engineer - TechCorp",
        "Senior Software Engineer at TechCorp",
        "TechCorp - Senior Software Engineer"
    ]
    
    for line in test_lines:
        print(f"\nTesting: '{line}'")
        result = intelligent_parser._parse_job_header_spacy(line)
        print(f"  Company: '{result.get('company', 'N/A')}'")
        print(f"  Position: '{result.get('position', 'N/A')}'")

if __name__ == "__main__":
    debug_experience_text() 