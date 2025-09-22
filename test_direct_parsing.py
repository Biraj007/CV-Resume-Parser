import sys
import os
import time
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.services.pdf_extractor import PDFExtractor
from app.services.intelligent_parser import IntelligentResumeParser

def test_direct_parsing():
    print("Testing direct parsing (same as API flow)...")
    
    # Create fresh instances (like the API does)
    pdf_extractor = PDFExtractor()
    intelligent_parser = IntelligentResumeParser()
    
    # Read the PDF file
    with open("test_resume.pdf", "rb") as f:
        content = f.read()
    
    start_time = time.time()
    
    # Extract text (same as API)
    extracted_text = pdf_extractor.extract_text(content)
    print(f"Extracted text length: {len(extracted_text)}")
    
    # Parse with spaCy NLP (same as API)
    parsed_data = intelligent_parser.parse_resume(extracted_text)
    
    processing_time = (time.time() - start_time) * 1000
    
    print(f"\nDIRECT PARSING RESULTS:")
    print("=" * 50)
    print(f"✅ Name: {parsed_data.get('name', 'N/A')}")
    print(f"✅ Email: {parsed_data.get('email', 'N/A')}")
    print(f"✅ Phone: {parsed_data.get('phone', 'N/A')}")
    print(f"📍 Location: {parsed_data.get('location', 'N/A')}")
    
    # Check experience
    experiences = parsed_data.get('experience', [])
    if experiences:
        exp = experiences[0]
        print(f"💼 Experience:")
        print(f"   Company: {exp.get('company', 'N/A')}")
        print(f"   Position: {exp.get('position', 'N/A')}")
        print(f"   Confidence: {exp.get('confidence', 'N/A')}")
    
    # Check skills
    skills = parsed_data.get('skills', [])
    print(f"💻 Skills ({len(skills)}): {', '.join(skills[:10])}")
    
    # Check for problematic skills
    problematic_skills = [s for s in skills if "participated in requirement analysis" in s.lower()]
    if problematic_skills:
        print(f"❌ Still has problematic skills: {problematic_skills}")
    else:
        print("✅ No problematic skills found")
    
    # Check projects
    projects = parsed_data.get('projects', [])
    if projects:
        print(f"🚀 Projects:")
        for i, proj in enumerate(projects[:2], 1):
            print(f"   {i}. {proj.get('name', 'N/A')}")
    
    print(f"🎯 Overall Confidence: {parsed_data.get('confidence_score', 'N/A')}")
    print(f"⏱️ Processing time: {processing_time:.2f}ms")

if __name__ == "__main__":
    test_direct_parsing() 