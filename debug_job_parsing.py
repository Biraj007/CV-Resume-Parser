import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.services.intelligent_parser import IntelligentResumeParser
from app.services.pdf_extractor import PDFExtractor

def debug_job_parsing():
    """Debug job header parsing with actual resume content"""
    
    # Initialize parser
    parser = IntelligentResumeParser()
    pdf_extractor = PDFExtractor()
    
    # Read the test resume
    with open('test_resume.pdf', 'rb') as f:
        pdf_content = f.read()
    
    # Extract text
    text = pdf_extractor.extract_text(pdf_content)
    if not text:
        print("Failed to extract text from PDF")
        return
    
    print("=== EXTRACTED TEXT PREVIEW ===")
    print(text[:1000])
    print("\n" + "="*50 + "\n")
    
    # Parse resume
    result = parser.parse_resume(text)
    
    print("=== EXPERIENCE PARSING RESULTS ===")
    for i, exp in enumerate(result.get('experience', [])):
        print(f"\nExperience {i+1}:")
        print(f"  Position: '{exp.get('position', '')}'")
        print(f"  Company: '{exp.get('company', '')}'")
        print(f"  Start Date: '{exp.get('start_date', '')}'")
        print(f"  End Date: '{exp.get('end_date', '')}'")
        print(f"  Description: '{exp.get('description', '')[:100]}...'")
        print(f"  Confidence: {exp.get('confidence', 0)}")
    
    # Now let's debug the specific job header parsing
    print("\n" + "="*50 + "\n")
    print("=== DEBUGGING JOB HEADER PARSING ===")
    
    # Find experience section
    lines = text.split('\n')
    in_experience = False
    experience_lines = []
    
    for i, line in enumerate(lines):
        line_lower = line.lower().strip()
        if any(header in line_lower for header in ['experience', 'work experience', 'employment', 'work history', 'professional experience']):
            in_experience = True
            print(f"Found experience section at line {i}: '{line}'")
            continue
        
        if in_experience:
            # Check if we've hit another major section
            if any(header in line_lower for header in ['education', 'skills', 'projects', 'certifications', 'languages']):
                break
            
            if line.strip():
                experience_lines.append((i, line.strip()))
    
    print(f"\nFound {len(experience_lines)} experience lines:")
    for i, (line_num, line) in enumerate(experience_lines):
        print(f"  Line {line_num}: '{line}'")
        
        # Test job header detection
        is_header = parser._is_job_header_spacy(line)
        print(f"    Is job header: {is_header}")
        
        if is_header:
            # Test parsing
            parsed = parser._parse_job_header_spacy(line)
            print(f"    Parsed result:")
            print(f"      Position: '{parsed.get('position', '')}'")
            print(f"      Company: '{parsed.get('company', '')}'")
            print(f"      Start Date: '{parsed.get('start_date', '')}'")
            print(f"      End Date: '{parsed.get('end_date', '')}'")
        
        print()

if __name__ == "__main__":
    debug_job_parsing() 