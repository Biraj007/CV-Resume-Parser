import requests
import json

def test_api():
    url = "http://localhost:8000/parse-resume"
    
    with open("test_resume.pdf", "rb") as f:
        files = {"file": ("test_resume.pdf", f, "application/pdf")}
        response = requests.post(url, files=files)
    
    if response.status_code == 200:
        result = response.json()
        
        print("API TEST RESULTS:")
        print("=" * 50)
        
        # Check key fixes
        print(f"✅ Name: {result.get('name', 'N/A')}")
        print(f"✅ Email: {result.get('email', 'N/A')}")
        print(f"✅ Phone: {result.get('phone', 'N/A')}")
        print(f"📍 Location: {result.get('location', 'N/A')}")
        
        # Check experience
        experiences = result.get('experience', [])
        if experiences:
            exp = experiences[0]
            print(f"💼 Experience:")
            print(f"   Company: {exp.get('company', 'N/A')}")
            print(f"   Position: {exp.get('position', 'N/A')}")
            print(f"   Confidence: {exp.get('confidence', 'N/A')}")
        
        # Check skills
        skills = result.get('skills', [])
        print(f"💻 Skills ({len(skills)}): {', '.join(skills[:10])}")
        
        # Check for problematic skills
        problematic_skills = [s for s in skills if "participated in requirement analysis" in s.lower()]
        if problematic_skills:
            print(f"❌ Still has problematic skills: {problematic_skills}")
        else:
            print("✅ No problematic skills found")
        
        # Check projects
        projects = result.get('projects', [])
        if projects:
            print(f"🚀 Projects:")
            for i, proj in enumerate(projects[:2], 1):
                print(f"   {i}. {proj.get('name', 'N/A')}")
        
        print(f"🎯 Overall Confidence: {result.get('confidence_score', 'N/A')}")
        
    else:
        print(f"❌ API Error: {response.status_code}")
        print(response.text)

if __name__ == "__main__":
    test_api() 