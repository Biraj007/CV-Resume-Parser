#!/usr/bin/env python3
"""
Final comprehensive test to verify all improvements made to the resume parser
"""

import sys
import os
import json

# Add the app directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), 'app'))

from services.pdf_extractor import PDFExtractor
from services.intelligent_parser import IntelligentResumeParser

def final_comprehensive_test():
    """Final comprehensive test of all improvements"""
    
    print("FINAL COMPREHENSIVE TEST - Resume Parser Improvements")
    print("=" * 60)
    
    # Initialize the parser
    pdf_extractor = PDFExtractor()
    intelligent_parser = IntelligentResumeParser()
    
    # Test with the original problematic output structure
    test_text = """
    RAHUL KUMAR SHARMA
    Software Engineer
    Email: rahul.sharma@email.com
    Phone: +91 98765 43210
    Location: Bangalore, Karnataka
    
    SUMMARY
    Experienced software engineer with expertise in AWS and Docker.
    
    EXPERIENCE
    Senior Software Engineer - TechCorp - January 2023 - Present | Bangalore, Karnataka
    Led development of microservices-based e-commerce platform using Spring Boot and React.js
    Collaborated with cross-functional teams using Agile methodologies
    Mentored junior developers and conducted code reviews
    Achieved 40% improvement in application performance through optimization
    
    Software Developer - AP - June 2021 - December 2022 | Pune, Maharashtra
    Developed and maintained web applications using Java, Spring Framework, and JavaScript
    
    EDUCATION
    Bachelor of Technology - National Institute of Technology - 2017 - GPA: 8.5/10
    
    SKILLS
    Java, Python, JavaScript, React, Spring Boot, AWS, Docker, Kubernetes, Git, Jenkins, Redis, Oracle, SQL, Postman
    
    CERTIFICATIONS
    AWS Developer Associate - AWS
    Oracle Professional Java Programmer - Oracle
    MongoDB - MongoDB
    Docker - Docker
    
    LANGUAGES
    English, Hindi, Telugu, Kannada
    
    PROJECTS
    E-commerce Platform - Developed a complete e-commerce solution using Spring Boot, React.js, and MySQL. Implemented features like user authentication, product catalog, shopping cart, and payment integration. Deployed on AWS using Docker containers.
    
    Real-time Messaging App - Built a real-time messaging application using Node.js, Socket.io, and MongoDB. Features include user registration, private messaging, group chats, and file sharing. Implemented WebSocket connections for instant message delivery.
    """
    
    print("Testing with sample resume text...")
    print()
    
    # Parse the resume
    result = intelligent_parser.parse_resume(test_text)
    
    print("PARSING RESULTS:")
    print("=" * 60)
    
    # Basic info
    print(f"✅ Name: {result.get('name', 'N/A')}")
    print(f"✅ Email: {result.get('email', 'N/A')}")
    print(f"✅ Phone: {result.get('phone', 'N/A')}")
    print(f"📍 Location: {result.get('location', 'N/A')}")
    print(f"📝 Summary: {result.get('summary', 'N/A')}")
    print(f"🎯 Overall Confidence: {result.get('confidence_score', 0):.2f}")
    print()
    
    # Skills
    skills = result.get('skills', [])
    print(f"💻 Skills ({len(skills)}): {', '.join(skills[:10])}")
    if len(skills) > 10:
        print(f"   ... and {len(skills) - 10} more")
    print()
    
    # Experience
    experience = result.get('experience', [])
    print(f"💼 Experience ({len(experience)}):")
    for i, exp in enumerate(experience[:3], 1):
        print(f"   {i}. {exp.get('position', 'N/A')} at {exp.get('company', 'N/A')}")
        print(f"      📅 {exp.get('start_date', 'N/A')} - {exp.get('end_date', 'N/A')}")
        print(f"      🎯 Confidence: {exp.get('confidence', 'N/A')}")
        print()
    
    # Education
    education = result.get('education', [])
    print(f"🎓 Education ({len(education)}):")
    for i, edu in enumerate(education[:2], 1):
        print(f"   {i}. {edu.get('degree', 'N/A')} from {edu.get('institution', 'N/A')}")
        print(f"      📅 {edu.get('graduation_date', 'N/A')} | GPA: {edu.get('gpa', 'N/A')}")
        print(f"      🎯 Confidence: {edu.get('confidence', 'N/A')}")
        print()
    
    # Certifications
    certifications = result.get('certifications', [])
    print(f"🏆 Certifications ({len(certifications)}):")
    for i, cert in enumerate(certifications[:3], 1):
        print(f"   {i}. {cert.get('name', 'N/A')} by {cert.get('issuer', 'N/A')}")
        print(f"      📅 {cert.get('date', 'N/A')}")
        print(f"      🎯 Confidence: {cert.get('confidence', 'N/A')}")
        print()
    
    # Projects
    projects = result.get('projects', [])
    print(f"🚀 Projects ({len(projects)}):")
    for i, project in enumerate(projects[:2], 1):
        print(f"   {i}. {project.get('name', 'N/A')}")
        print(f"      🛠️  Tech: {', '.join(project.get('technologies', [])[:5])}")
        print(f"      🎯 Confidence: {project.get('confidence', 'N/A')}")
        print()
    
    # Languages
    languages = result.get('languages', [])
    print(f"🌍 Languages ({len(languages)}): {', '.join(languages)}")
    print()
    
    # IMPROVEMENTS VERIFICATION
    print("IMPROVEMENTS VERIFICATION:")
    print("=" * 60)
    
    improvements = []
    
    # 1. Company names should be clean (not mixed with dates/locations)
    company_issues = []
    for exp in experience:
        company = exp.get('company', '')
        if company and ('|' in company or 'Present' in company or 'December' in company or 'January' in company):
            company_issues.append(company)
    
    if company_issues:
        improvements.append(f"❌ Company names still mixed: {company_issues}")
    else:
        improvements.append("✅ Company names are clean")
    
    # 2. Skills should be technical (not descriptions)
    non_technical_skills = [skill for skill in skills if len(skill.split()) > 3]
    if non_technical_skills:
        improvements.append(f"❌ Non-technical skills found: {non_technical_skills[:2]}")
    else:
        improvements.append("✅ Skills are technical")
    
    # 3. Project names should be complete
    incomplete_projects = []
    for project in projects:
        name = project.get('name', '')
        if name and len(name.split()) < 2:
            incomplete_projects.append(name)
    
    if incomplete_projects:
        improvements.append(f"❌ Incomplete project names: {incomplete_projects}")
    else:
        improvements.append("✅ Project names are complete")
    
    # 4. All confidence scores should be present
    confidence_missing = []
    for exp in experience:
        if exp.get('confidence') is None:
            confidence_missing.append('experience')
    for edu in education:
        if edu.get('confidence') is None:
            confidence_missing.append('education')
    for cert in certifications:
        if cert.get('confidence') is None:
            confidence_missing.append('certifications')
    for project in projects:
        if project.get('confidence') is None:
            confidence_missing.append('projects')
    
    if confidence_missing:
        improvements.append(f"❌ Missing confidence scores: {confidence_missing}")
    else:
        improvements.append("✅ All confidence scores present")
    
    # 5. Location should be a real location
    location = result.get('location', '')
    if location and location.lower() in ['react', 'spring framework', 'node.js', 'docker']:
        improvements.append(f"❌ Location is technical term: {location}")
    elif location and ('bangalore' in location.lower() or 'mumbai' in location.lower() or 'delhi' in location.lower()):
        improvements.append(f"✅ Location is valid: {location}")
    else:
        improvements.append(f"⚠️  Location unclear: {location}")
    
    # 6. Education institution should be complete
    incomplete_institutions = []
    for edu in education:
        institution = edu.get('institution', '')
        if institution and len(institution.split()) < 2:
            incomplete_institutions.append(institution)
    
    if incomplete_institutions:
        improvements.append(f"❌ Incomplete institutions: {incomplete_institutions}")
    else:
        improvements.append("✅ Education institutions are complete")
    
    # Display improvements
    for improvement in improvements:
        print(improvement)
    
    print()
    print("SUMMARY:")
    print("=" * 60)
    
    # Count successes and issues
    successes = sum(1 for imp in improvements if imp.startswith("✅"))
    issues = sum(1 for imp in improvements if imp.startswith("❌"))
    warnings = sum(1 for imp in improvements if imp.startswith("⚠️"))
    
    print(f"✅ Successes: {successes}")
    print(f"❌ Issues: {issues}")
    print(f"⚠️  Warnings: {warnings}")
    
    if issues == 0:
        print("🎉 All major issues have been resolved!")
    else:
        print(f"🔧 {issues} issues still need attention")
    
    print()
    print("Test completed!")

if __name__ == "__main__":
    final_comprehensive_test() 