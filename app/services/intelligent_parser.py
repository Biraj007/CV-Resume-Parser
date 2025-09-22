import re
import spacy
import time
from typing import Dict, List, Any, Optional, Set, Tuple
from dataclasses import dataclass
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ResumeSection:
    title: str
    content: str
    start_line: int
    end_line: int
    confidence: float

class IntelligentResumeParser:
    """
    Optimized resume parser using spaCy NLP for intelligent extraction
    Focused on spaCy-specific features and optimizations
    """
    
    def __init__(self):
        """Initialize the parser with spaCy model and optimizations"""
        try:
            # Load spaCy model with optimizations
            self.nlp = spacy.load("en_core_web_sm")
            
            # Disable unnecessary pipeline components for better performance
            # We only need NER, POS tagging, and dependency parsing
            disabled_pipes = ['tagger', 'attribute_ruler', 'lemmatizer']
            for pipe in disabled_pipes:
                if pipe in self.nlp.pipe_names:
                    self.nlp.disable_pipe(pipe)
            
            logger.info("spaCy model loaded successfully with optimizations")
        except OSError:
            logger.error("spaCy model not found. Please install with: python -m spacy download en_core_web_sm")
            raise
        
        # Enhanced section headers optimized for Indian resumes
        self.section_headers = {
            'experience': ['experience', 'work experience', 'employment', 'work history', 'professional experience', 'career', 'work', 'job'],
            'education': ['education', 'academic', 'qualifications', 'degrees', 'academic background', 'academics', 'qualification'],
            'skills': ['skills', 'technical skills', 'competencies', 'technologies', 'programming languages', 'expertise', 'technical', 'skill set'],
            'projects': ['projects', 'personal projects', 'academic projects', 'portfolio', 'project work', 'mini projects'],
            'certifications': ['certifications', 'certificates', 'accreditations', 'licenses', 'certification', 'certificate'],
            'languages': ['languages', 'language skills', 'foreign languages', 'language', 'languages known'],
            'summary': ['summary', 'objective', 'profile', 'about', 'overview', 'career objective', 'career summary', 'professional summary']
        }
        
        # Comprehensive skill categories optimized for Indian tech industry
        self.skill_categories = {
            'programming_languages': [
                'python', 'java', 'javascript', 'typescript', 'c++', 'c#', 'go', 'rust', 'swift', 'kotlin',
                'php', 'ruby', 'scala', 'r', 'matlab', 'perl', 'bash', 'powershell', 'html', 'css', 'sql',
                'c', 'cobol', 'fortran', 'pascal', 'assembly', 'vb.net', 'vb', 'vba'
            ],
            'frameworks': [
                'django', 'flask', 'fastapi', 'spring', 'react', 'angular', 'vue', 'node.js', 'express',
                'laravel', 'rails', 'asp.net', 'tensorflow', 'pytorch', 'scikit-learn', 'bootstrap', 'jquery',
                'hibernate', 'struts', 'jsf', 'primefaces', 'spring boot', 'spring mvc', 'spring security',
                'next.js', 'nuxt.js', 'ember.js', 'backbone.js', 'meteor', 'svelte', 'alpine.js'
            ],
            'databases': [
                'mysql', 'postgresql', 'mongodb', 'redis', 'sqlite', 'oracle', 'sql server', 'dynamodb',
                'cassandra', 'elasticsearch', 'neo4j', 'mariadb', 'db2', 'sybase', 'informix', 'teradata'
            ],
            'cloud_platforms': [
                'aws', 'azure', 'gcp', 'heroku', 'digitalocean', 'kubernetes', 'docker', 'terraform',
                'ibm cloud', 'oracle cloud', 'alibaba cloud', 'linode', 'vultr', 'rackspace'
            ],
            'tools': [
                'git', 'jenkins', 'jira', 'confluence', 'slack', 'postman', 'figma', 'adobe', 'vscode', 'intellij',
                'eclipse', 'netbeans', 'sublime text', 'atom', 'vim', 'emacs', 'notepad++', 'brackets',
                'maven', 'gradle', 'ant', 'npm', 'yarn', 'webpack', 'gulp', 'grunt', 'babel'
            ],
            'indian_tech_stack': [
                'hadoop', 'spark', 'kafka', 'zookeeper', 'hive', 'pig', 'hbase', 'flume', 'sqoop',
                'mahout', 'oozie', 'flink', 'storm', 'samza', 'airflow', 'luigi', 'azkaban'
            ]
        }
        
        # spaCy entity patterns optimized for Indian resumes
        self.entity_patterns = {
            'phone': [
                r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b',  # 555-123-4567
                r'\b\(\d{3}\)\s?\d{3}[-.\s]?\d{4}\b',  # (555) 123-4567
                r'\b\+\d{1,3}[-.\s]?\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b',  # +1-555-123-4567
                r'\b\(\d{3}\)\s\d{3}-\d{4}\b',  # (555) 123-4567
                r'\b\+\d{2}\s\d{5}\s\d{5}\b',  # +91 98765 43210 (Indian format)
                r'\b\d{10}\b',  # 9876543210 (10 digits)
                r'\b\d{5}\s\d{5}\b',  # 98765 43210
                r'\b\d{3}\s\d{3}\s\d{4}\b',  # 987 654 3210
            ],
            'email': [
                r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
            ]
        }

    def parse_resume(self, text: str) -> Dict[str, Any]:
        """
        Main method to parse resume text using optimized spaCy NLP
        """
        start_time = time.time()
        
        try:
            # Extract sections from original text (before preprocessing)
            sections = self._extract_sections_with_spacy(self.nlp(text), text)
            
            # Preprocess text for spaCy
            cleaned_text = self._preprocess_for_spacy(text)
            
            # Parse with spaCy
            doc = self.nlp(cleaned_text)
            
            # Extract data using spaCy NLP
            result = self._extract_all_data_with_spacy(doc, sections, cleaned_text)
            
            # Calculate spaCy-based confidence
            confidence = self._calculate_spacy_confidence(result, doc)
            result['confidence_score'] = confidence
            
            # Clean and validate result
            result = self._clean_final_result(result)
            
            processing_time = (time.time() - start_time) * 1000
            logger.info(f"Resume parsed successfully with spaCy in {processing_time:.2f}ms, confidence: {confidence:.2f}")
            return result
            
        except Exception as e:
            logger.error(f"Error parsing resume with spaCy: {str(e)}")
            return self._get_fallback_result()

    def _preprocess_for_spacy(self, text: str) -> str:
        """Preprocess text specifically for spaCy NLP processing"""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Fix common OCR issues that affect spaCy
        text = re.sub(r'[^\w\s\.\,\-\@\(\)\:\;\+\/]', ' ', text)
        
        # Normalize line breaks for better sentence detection
        text = re.sub(r'\n+', '\n', text)
        
        # Fix common text issues that confuse spaCy
        text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)  # Fix camelCase
        text = re.sub(r'([A-Z])([A-Z][a-z])', r'\1 \2', text)  # Fix ALLCAPS followed by TitleCase
        
        return text.strip()

    def _extract_sections_with_spacy(self, doc: spacy.tokens.Doc, text: str) -> Dict[str, ResumeSection]:
        """Extract resume sections using spaCy NLP"""
        sections = {}
        lines = text.split('\n')
        
        current_section = None
        current_content = []
        current_start = 0
        
        for i, line in enumerate(lines):
            line_lower = line.lower().strip()
            
            # Use spaCy to check if line is a section header
            section_found = self._detect_section_with_spacy(line, doc)
            
            if section_found:
                # Save previous section
                if current_section and current_content:
                    sections[current_section] = ResumeSection(
                        title=current_section,
                        content='\n'.join(current_content),
                        start_line=current_start,
                        end_line=i-1,
                        confidence=0.8
                    )
                
                # Start new section
                current_section = section_found
                current_content = [line]
                current_start = i
            elif current_section:
                current_content.append(line)
        
        # Save last section
        if current_section and current_content:
            sections[current_section] = ResumeSection(
                title=current_section,
                content='\n'.join(current_content),
                start_line=current_start,
                end_line=len(lines)-1,
                confidence=0.8
            )
        
        return sections

    def _detect_section_with_spacy(self, line: str, doc: spacy.tokens.Doc) -> Optional[str]:
        """Use spaCy to detect if a line is a section header"""
        line_lower = line.lower().strip()
        
        # Skip lines that are clearly not section headers
        if len(line.strip()) < 3:
            return None
        
        # Skip lines that look like contact info or personal details
        if any(keyword in line_lower for keyword in ['email:', 'phone:', 'location:', 'linkedin:', '@', '+91', '+1']):
            return None
        
        # Skip lines that are clearly names (first few lines of resume)
        # But don't skip section headers that happen to be in ALL CAPS
        if (re.match(r'^[A-Z][A-Z\s]+$', line.strip()) and 
            len(line.strip()) < 50 and
            not any(header in line.lower().strip() for headers in self.section_headers.values() for header in headers)):
            return None
        
        # Check for ALL CAPS section headers first (common in resumes)
        if line.strip().isupper() and len(line.strip()) > 3:
            for section_type, headers in self.section_headers.items():
                for header in headers:
                    if header in line_lower:
                        return section_type
        
        # Check against known section headers with word boundary matching
        for section_type, headers in self.section_headers.items():
            for header in headers:
                # Use word boundary matching to avoid false positives
                if re.search(r'\b' + re.escape(header) + r'\b', line_lower):
                    # Additional validation for experience section
                    if section_type == 'experience':
                        # Don't match if line contains contact info or is too short
                        if any(keyword in line_lower for keyword in ['email', 'phone', 'location', '@', '+']):
                            continue
                        if len(line.strip()) < 10:
                            continue
                        # Don't match if line contains "summary" (to avoid "professional summary")
                        if 'summary' in line_lower:
                            continue
                        # Don't match if line contains "experienced" (to avoid "Experienced Software Engineer...")
                        if 'experienced' in line_lower:
                            continue
                        # For experience section, require either ALL CAPS or exact word match
                        if not (line.strip().isupper() or line_lower.strip() == header):
                            continue
                    return section_type
        
        # Use spaCy POS tagging to detect section headers
        line_doc = self.nlp(line)
        
        # Check if line looks like a section header (all caps, short, etc.)
        if (len(line.strip()) < 30 and 
            line.strip().isupper() and 
            any(token.pos_ in ['NOUN', 'PROPN'] for token in line_doc)):
            # Try to match with section types
            for section_type, headers in self.section_headers.items():
                if any(header in line_lower for header in headers):
                    return section_type
        
        return None

    def _extract_all_data_with_spacy(self, doc: spacy.tokens.Doc, sections: Dict[str, ResumeSection], text: str) -> Dict[str, Any]:
        """Extract all resume data using spaCy NLP"""
        result = {
            'name': '',
            'email': '',
            'phone': '',
            'location': '',
            'summary': '',
            'skills': [],
            'experience': [],
            'education': [],
            'certifications': [],
            'languages': [],
            'projects': [],
            'confidence_score': 0.0
        }
        
        # Extract basic information using spaCy
        result['name'] = self._extract_name_with_spacy(doc, sections)
        result['email'] = self._extract_email_with_spacy(doc)
        result['phone'] = self._extract_phone_with_spacy(doc)
        result['location'] = self._extract_location_with_spacy(doc, sections)
        result['summary'] = self._extract_summary_with_spacy(doc, sections)
        
        # Extract structured data using spaCy
        result['skills'] = self._extract_skills_with_spacy(doc, sections)
        result['experience'] = self._extract_experience_with_spacy(doc, sections)
        result['education'] = self._extract_education_with_spacy(doc, sections)
        result['certifications'] = self._extract_certifications_with_spacy(doc, sections)
        result['languages'] = self._extract_languages_with_spacy(doc, sections)
        result['projects'] = self._extract_projects_with_spacy(doc, sections)
        
        return result

    def _extract_name_with_spacy(self, doc: spacy.tokens.Doc, sections: Dict[str, ResumeSection]) -> str:
        """Extract name using spaCy NER with optimizations"""
        # First, look for the most prominent name pattern in the first few lines
        lines = doc.text.split('\n')[:10]
        
        # Look for name patterns (including Indian names) in the first few lines
        for line in lines:
            line = line.strip()
            if line:
                # Check for name patterns at the beginning of lines (including Indian names)
                name_patterns = [
                    r'^([A-Z][A-Z\s]+?)(?:\s+Software|\s+Engineer|\s+Email|\s+Phone|\s+Location)',  # ALL CAPS names followed by job title
                    r'^([A-Z][A-Z\s]+?)(?:\s+[A-Z][a-z]+)',  # ALL CAPS names followed by title case
                    r'^([A-Z][A-Z\s]+)$',  # ALL CAPS names like "RAHUL KUMAR SHARMA" (standalone)
                    r'^([A-Z][a-z]+ [A-Z][a-z]+)(?:\s+Software|\s+Engineer|\s+Email|\s+Phone|\s+Location)',  # Title case names followed by job title
                    r'^([A-Z][a-z]+ [A-Z][a-z]+ [A-Z][a-z]+)(?:\s+Software|\s+Engineer|\s+Email|\s+Phone|\s+Location)',  # Three word names
                    r'^([A-Z][a-z]+ [A-Z][a-z]+ [A-Z][a-z]+ [A-Z][a-z]+)(?:\s+Software|\s+Engineer|\s+Email|\s+Phone|\s+Location)',  # Four word names
                ]
                for pattern in name_patterns:
                    match = re.match(pattern, line)
                    if match:
                        name = match.group(1)
                        if self._is_valid_name(name):
                            # For ALL CAPS names, convert to proper case
                            if name.isupper():
                                name = name.title()
                            return name
        
        # Fallback: look for PERSON entities
        for ent in doc.ents:
            if ent.label_ == 'PERSON':
                name = ent.text.strip()
                if self._is_valid_name(name):
                    # Take only first two words if it's longer
                    words = name.split()
                    if len(words) > 2:
                        name = ' '.join(words[:2])
                    return name
        
        # Additional fallback: look in first few lines for name patterns
        for line in lines:
            line_doc = self.nlp(line)
            for ent in line_doc.ents:
                if ent.label_ == 'PERSON':
                    name = ent.text.strip()
                    if self._is_valid_name(name):
                        words = name.split()
                        if len(words) > 2:
                            name = ' '.join(words[:2])
                        return name
        
        return ""

    def _is_valid_name(self, name: str) -> bool:
        """Validate if extracted text looks like a name"""
        if not name or len(name) < 2:
            return False
        
        # Should contain letters and possibly spaces
        if not re.match(r'^[A-Za-z\s\.]+$', name):
            return False
        
        # Should have at least 2 words or be a reasonable single name
        words = name.split()
        if len(words) == 1 and len(name) < 3:
            return False
        
        return True

    def _extract_email_with_spacy(self, doc: spacy.tokens.Doc) -> str:
        """Extract email using regex patterns"""
        for pattern in self.entity_patterns['email']:
            matches = re.findall(pattern, doc.text)
            if matches:
                return matches[0]
        return ""

    def _extract_phone_with_spacy(self, doc: spacy.tokens.Doc) -> str:
        """Extract phone number using regex patterns"""
        # Enhanced phone patterns optimized for Indian numbers
        phone_patterns = [
            # Indian phone number patterns (prioritize these)
            r'\b\+\d{2}\s\d{5}\s\d{5}\b',  # +91 98765 43210
            r'\b\+\d{2}\s\d{10}\b',  # +91 9876543210
            r'\b\+\d{2}\s\d{3}\s\d{3}\s\d{4}\b',  # +91 987 654 3210
            r'\b\+\d{2}\s\d{4}\s\d{3}\s\d{3}\b',  # +91 9876 543 210
            # Other patterns
            r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b',  # 555-123-4567
            r'\b\(\d{3}\)\s?\d{3}[-.\s]?\d{4}\b',  # (555) 123-4567
            r'\b\(\d{3}\)\s\d{3}-\d{4}\b',  # (555) 123-4567
            r'\b\+\d{1,3}[-.\s]?\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b',  # +1-555-123-4567
            r'\b\d{3}\.\d{3}\.\d{4}\b',  # 555.123.4567
            r'\b\d{3}\s\d{3}\s\d{4}\b',  # 555 123 4567
            r'\(\d{3}\)\s\d{3}-\d{4}',  # (555) 123-4567 (no word boundaries)
            # Fallback patterns (only if no country code found)
            r'\b\d{10}\b',  # 9876543210 (10 digits)
            r'\b\d{5}\s\d{5}\b',  # 98765 43210
            r'\b\d{3}\s\d{3}\s\d{4}\b',  # 987 654 3210
            r'\b\d{4}\s\d{3}\s\d{3}\b',  # 9876 543 210
        ]
        
        for pattern in phone_patterns:
            matches = re.findall(pattern, doc.text)
            if matches:
                phone = matches[0]
                # Ensure we have the full phone number with country code if available
                if phone.startswith('+') and len(phone) >= 10:
                    return phone
                elif not phone.startswith('+') and len(phone) >= 10:
                    # If we have a 10-digit number without country code, check if we can find the full one
                    full_pattern = r'\+\d{2}\s' + re.escape(phone)
                    full_matches = re.findall(full_pattern, doc.text)
                    if full_matches:
                        return full_matches[0]
                    else:
                        return phone
                return phone
        
        # Also check for phone numbers in the first few lines (contact info area)
        lines = doc.text.split('\n')[:10]
        for line in lines:
            for pattern in phone_patterns:
                matches = re.findall(pattern, line)
                if matches:
                    phone = matches[0]
                    # Ensure we have the full phone number with country code if available
                    if phone.startswith('+') and len(phone) >= 10:
                        return phone
                    elif not phone.startswith('+') and len(phone) >= 10:
                        # If we have a 10-digit number without country code, check if we can find the full one
                        full_pattern = r'\+\d{2}\s' + re.escape(phone)
                        full_matches = re.findall(full_pattern, doc.text)
                        if full_matches:
                            return full_matches[0]
                        else:
                            return phone
                    return phone
        
        return ""

    def _extract_location_with_spacy(self, doc: spacy.tokens.Doc, sections: Dict[str, ResumeSection]) -> str:
        """Extract location using spaCy NER with improved pattern matching"""
        # First, look for location patterns in the text
        text = doc.text
        
        # Look for specific location patterns in the text FIRST (before spaCy entities)
        # Handle both preprocessed text (no line breaks) and original text
        if '\n' in text:
            # Original text with line breaks
            lines = text.split('\n')
            for line in lines:
                line_lower = line.lower()
                if 'location:' in line_lower or 'address:' in line_lower:
                    # Extract location from this line using simple split approach
                    if 'location:' in line_lower:
                        parts = line.split(':', 1)
                        if len(parts) > 1:
                            location = parts[1].strip()
                            if self._is_valid_location(location):
                                return location
                    elif 'address:' in line_lower:
                        parts = line.split(':', 1)
                        if len(parts) > 1:
                            location = parts[1].strip()
                            if self._is_valid_location(location):
                                return location
        else:
            # Preprocessed text without line breaks - use regex patterns
            location_patterns = [
                r'location[:\s]+([A-Za-z\s,]+?)(?=\s+Linked)',  # Stop at LinkedIn - most specific
                r'location[:\s]+([A-Za-z\s,]+?)(?=\s+PROFESSIONAL)',  # Stop at PROFESSIONAL SUMMARY
                r'location[:\s]+([A-Za-z\s,]+?)(?=\s+(?:linkedin|email|phone|professional|technical|experience|education|projects|certifications|languages|summary|objective|profile|about|overview))',
                r'address[:\s]+([A-Za-z\s,]+?)(?=\s+(?:linkedin|email|phone|professional|technical|experience|education|projects|certifications|languages|summary|objective|profile|about|overview))',
                r'location[:\s]+([A-Za-z\s,]+?)(?=\s+[A-Z][A-Z\s]+)',  # Stop at ALL CAPS section headers - least specific
            ]
            
            for pattern in location_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                if matches:
                    location = matches[0].strip()
                    if self._is_valid_location(location):
                        return location
        
        # Look for GPE (Geo-Political Entity) entities - but filter out technical terms
        # Only use these if we haven't found a location through pattern matching
        gpe_locations = []
        for ent in doc.ents:
            if ent.label_ == 'GPE':
                location = ent.text.strip()
                if self._is_valid_location(location):
                    gpe_locations.append(location)
        
        # Look for LOC (Location) entities - but filter out technical terms
        loc_locations = []
        for ent in doc.ents:
            if ent.label_ == 'LOC':
                location = ent.text.strip()
                if self._is_valid_location(location):
                    loc_locations.append(location)
        
        # If we found valid GPE or LOC entities, return the first one
        if gpe_locations:
            return gpe_locations[0]
        if loc_locations:
            return loc_locations[0]
        
        # If no valid location found from entities, try direct pattern matching
        # Look for location patterns in the first few lines
        lines = text.split('\n')[:15] if '\n' in text else [text[:500]]  # First 500 chars if no line breaks
        for line in lines:
            line_lower = line.lower()
            if 'location:' in line_lower:
                # Extract location from this line
                location_match = re.search(r'location[:\s]+([A-Za-z\s,]+?)(?:\n|$)', line, re.IGNORECASE)
                if location_match:
                    location = location_match.group(1).strip()
                    if self._is_valid_location(location):
                        return location
        
        # If no location found, try to find it in the first few lines where contact info usually is
        lines = text.split('\n')[:10] if '\n' in text else [text[:300]]  # First 300 chars if no line breaks
        for line in lines:
            line_lower = line.lower()
            if 'bangalore' in line_lower or 'mumbai' in line_lower or 'delhi' in line_lower or 'hyderabad' in line_lower or 'chennai' in line_lower or 'pune' in line_lower or 'kolkata' in line_lower:
                # Extract the location from this line
                location_match = re.search(r'([A-Za-z\s,]+?)(?:bangalore|mumbai|delhi|hyderabad|chennai|pune|kolkata)([A-Za-z\s,]*?)(?:\n|$)', line, re.IGNORECASE)
                if location_match:
                    location = location_match.group(0).strip()
                    if self._is_valid_location(location):
                        return location
        
        return ""

    def _is_valid_location(self, location: str) -> bool:
        """Validate if extracted text looks like a location"""
        if not location or len(location) < 2:
            return False
        
        # Should contain letters and possibly spaces, commas, etc.
        if not re.match(r'^[A-Za-z\s,\.]+$', location):
            return False
        
        # Exclude technical terms that might be misidentified as locations
        technical_terms = [
            'spring framework', 'spring boot', 'spring mvc', 'spring security',
            'node.js', 'react.js', 'angular.js', 'vue.js', 'express.js',
            'django', 'flask', 'fastapi', 'laravel', 'rails',
            'mysql', 'postgresql', 'mongodb', 'redis', 'oracle',
            'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins',
            # Add individual technology names that spaCy might misidentify
            'react', 'angular', 'vue', 'node', 'java', 'python', 'javascript',
            'typescript', 'html', 'css', 'sql', 'nosql', 'git', 'maven', 'gradle',
            'spring', 'hibernate', 'junit', 'mockito', 'selenium', 'postman',
            'vscode', 'intellij', 'eclipse', 'netbeans', 'tomcat', 'jetty',
            'nginx', 'apache', 'linux', 'unix', 'windows', 'macos'
        ]
        
        location_lower = location.lower()
        for term in technical_terms:
            if term in location_lower:
                return False
        
        return True

    def _extract_summary_with_spacy(self, doc: spacy.tokens.Doc, sections: Dict[str, ResumeSection]) -> str:
        """Extract summary/objective using spaCy"""
        # Check if we have a summary section
        if 'summary' in sections:
            summary_text = sections['summary'].content
            # Take the full summary content, not just first sentence
            summary_doc = self.nlp(summary_text)
            sentences = list(summary_doc.sents)
            if sentences:
                # Take up to 3 sentences for a comprehensive summary
                summary_sentences = []
                for i, sent in enumerate(sentences[:3]):
                    sent_text = sent.text.strip()
                    if len(sent_text) > 10:  # Only include substantial sentences
                        summary_sentences.append(sent_text)
                
                if summary_sentences:
                    return ' '.join(summary_sentences)
        
        # Look for summary patterns in the text
        text = doc.text
        summary_patterns = [
            r'summary[:\s]*(.+)',
            r'objective[:\s]*(.+)',
            r'profile[:\s]*(.+)',
            r'about[:\s]*(.+)',
            r'professional\s+summary[:\s]*(.+)',
            r'career\s+objective[:\s]*(.+)',
            r'career\s+summary[:\s]*(.+)',
        ]
        
        for pattern in summary_patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                summary = match.group(1).strip()
                # Clean up the summary
                summary = re.sub(r'\n+', ' ', summary)
                summary = re.sub(r'\s+', ' ', summary)
                if len(summary) > 20 and len(summary) < 1000:
                    return summary
        
        # Fallback: look for summary-like content in first paragraph
        lines = doc.text.split('\n')[:15]
        for line in lines:
            line = line.strip()
            if (len(line) > 50 and 
                not self._is_section_header(line) and 
                not self._looks_like_phone(line) and 
                '@' not in line and
                not re.match(r'^[A-Z\s]+$', line)):  # Not all caps
                return line
        
        return ""

    def _is_section_header(self, line: str) -> bool:
        """Check if line looks like a section header"""
        line_lower = line.lower().strip()
        for headers in self.section_headers.values():
            if any(header in line_lower for header in headers):
                return True
        return False

    def _extract_skills_with_spacy(self, doc: spacy.tokens.Doc, sections: Dict[str, ResumeSection]) -> List[str]:
        """Extract skills using spaCy NLP and pattern matching"""
        skills = set()
        
        # Extract from skills section if available
        if 'skills' in sections:
            skills_section = sections['skills'].content
            skills.update(self._extract_skills_from_section_spacy(skills_section))
        
        # Extract skills from entire document using spaCy
        skills.update(self._extract_skills_from_document_spacy(doc))
        
        # Clean and categorize skills
        cleaned_skills = self._clean_and_categorize_skills_spacy(list(skills))
        
        return cleaned_skills

    def _extract_skills_from_section_spacy(self, section_text: str) -> Set[str]:
        """Extract skills from a specific section using spaCy"""
        skills = set()
        
        # Split by common delimiters
        delimiters = [',', ';', '|', '\n', '•', '-']
        for delimiter in delimiters:
            parts = section_text.split(delimiter)
            for part in parts:
                skill = part.strip()
                if self._is_valid_skill(skill) and self._is_likely_skill(skill.lower()):
                    skills.add(skill.lower())
        
        return skills

    def _extract_skills_from_document_spacy(self, doc: spacy.tokens.Doc) -> Set[str]:
        """Extract skills from entire document using spaCy NLP"""
        skills = set()
        
        # Look for technical terms and proper nouns using spaCy
        for token in doc:
            if token.pos_ in ['NOUN', 'PROPN'] and not token.is_stop:
                text = token.text.lower()
                if self._is_likely_skill(text):
                    skills.add(text)
        
        # Look for skill patterns in noun chunks using spaCy
        for chunk in doc.noun_chunks:
            text = chunk.text.lower()
            if self._is_likely_skill(text):
                skills.add(text)
        
        # Use spaCy pattern matching for known skills
        skill_patterns = [
            r'\b(python|javascript|react|django|fastapi|aws|docker|git|java|c\+\+|c#|go|rust|swift|kotlin|php|ruby|scala|r|matlab|perl|bash|powershell|html|css|sql)\b',
            r'\b(mysql|postgresql|mongodb|redis|sqlite|oracle|sql server|dynamodb|cassandra|elasticsearch|neo4j|mariadb)\b',
            r'\b(azure|gcp|heroku|digitalocean|kubernetes|terraform)\b',
            r'\b(jenkins|jira|confluence|slack|postman|figma|adobe|vscode|intellij)\b'
        ]
        
        for pattern in skill_patterns:
            matches = re.findall(pattern, doc.text.lower())
            skills.update(matches)
        
        return skills

    def _is_valid_skill(self, skill: str) -> bool:
        """Check if text is a valid skill"""
        if not skill or len(skill) < 2:
            return False
        
        # Should contain letters and possibly numbers, spaces, etc.
        if not re.match(r'^[A-Za-z0-9\s\+\#\.]+$', skill):
            return False
        
        return True

    def _is_likely_skill(self, text: str) -> bool:
        """Check if text is likely a technical skill using spaCy insights"""
        # Check against known skill categories
        for category, skills in self.skill_categories.items():
            if text in skills:
                return True
        
        # Check for common skill patterns
        skill_patterns = [
            r'^[a-z]+\+?$',  # python, c++
            r'^[a-z]+\.[a-z]+$',  # node.js
            r'^[a-z]+[0-9]+$',  # html5, css3
        ]
        
        for pattern in skill_patterns:
            if re.match(pattern, text):
                return True
        
        # Filter out common non-technical words (including Indian context)
        non_technical_words = {
            'years', 'experience', 'development', 'software', 'engineer', 'team',
            'project', 'work', 'company', 'university', 'college', 'school',
            'degree', 'bachelor', 'master', 'phd', 'science', 'technology',
            'computer', 'information', 'systems', 'management', 'business',
            'francisco', 'california', 'berkeley', 'startup', 'corp', 'tech',
            # Indian context words
            'delhi', 'mumbai', 'bangalore', 'chennai', 'hyderabad', 'pune',
            'kolkata', 'ahmedabad', 'noida', 'gurgaon', 'gurugram', 'indore',
            'bhopal', 'lucknow', 'kanpur', 'nagpur', 'vadodara', 'surat',
            'jaipur', 'chandigarh', 'patna', 'bhubaneswar', 'coimbatore',
            'visakhapatnam', 'madurai', 'vijayawada', 'rajkot', 'jabalpur',
            'srinagar', 'jammu', 'shimla', 'dehradun', 'ranchi', 'guwahati',
            # Additional non-technical words that were being captured
            'participated', 'requirement', 'analysis', 'technical', 'design', 'discussions',
            'led', 'microservices', 'based', 'ecommerce', 'platform', 'using',
            'collaborated', 'cross', 'functional', 'teams', 'agile', 'methodologies',
            'mentored', 'junior', 'developers', 'conducted', 'code', 'reviews',
            'achieved', 'improvement', 'application', 'performance', 'through', 'optimization',
            'developed', 'maintained', 'web', 'applications', 'framework', 'script',
            'built', 'real', 'time', 'messaging', 'application', 'socket', 'features',
            'include', 'user', 'registration', 'private', 'messaging', 'group', 'chats',
            'file', 'sharing', 'implemented', 'connections', 'instant', 'message', 'delivery',
            # Additional phrases that should be filtered out
            'participated in requirement analysis and technical design discussions'
        }
        
        if text in non_technical_words:
            return False
        
        # Additional validation: skip very long phrases that are likely descriptions
        if len(text.split()) > 3:
            return False
        
        return False

    def _clean_and_categorize_skills_spacy(self, skills: List[str]) -> List[str]:
        """Clean and categorize extracted skills with spaCy insights"""
        cleaned = []
        
        for skill in skills:
            # Clean the skill
            skill = skill.strip().lower()
            if len(skill) < 2:
                continue
            
            # Remove common prefixes/suffixes
            skill = re.sub(r'^(proficient in|experience with|knowledge of)\s+', '', skill)
            skill = re.sub(r'\s+(experience|knowledge|proficiency)$', '', skill)
            
            # Remove duplicates and invalid skills
            if skill and skill not in cleaned and skill != 'skills':
                cleaned.append(skill)
        
        # Sort by importance (known skills first)
        known_skills = []
        other_skills = []
        
        for skill in cleaned:
            is_known = False
            for category, skill_list in self.skill_categories.items():
                if skill in skill_list:
                    known_skills.append(skill)
                    is_known = True
                    break
            if not is_known:
                other_skills.append(skill)
        
        # Return known skills first, then others
        result = known_skills + other_skills
        return result[:50]  # Limit to top 50 skills

    def _extract_experience_with_spacy(self, doc: spacy.tokens.Doc, sections: Dict[str, ResumeSection]) -> List[Dict]:
        """Extract work experience using spaCy NLP"""
        experiences = []
        
        # Extract from experience section if available
        if 'experience' in sections:
            experience_text = sections['experience'].content
            section_experiences = self._parse_experience_section_spacy(experience_text)
            if section_experiences:
                experiences.extend(section_experiences)
        
        # Always extract from entire document using spaCy as fallback
        doc_experiences = self._extract_experience_from_document_spacy(doc)
        if doc_experiences:
            experiences.extend(doc_experiences)
        
        # Clean and deduplicate
        cleaned_experiences = self._clean_experience_entries(experiences)
        
        return cleaned_experiences

    def _parse_experience_section_spacy(self, section_text: str) -> List[Dict]:
        """Parse experience section using spaCy"""
        experiences = []
        lines = section_text.split('\n')
        
        current_exp = {}
        current_content = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Check if line looks like a job header using spaCy
            if self._is_job_header_spacy(line):
                # Save previous experience
                if current_exp and current_content:
                    current_exp['description'] = '\n'.join(current_content)
                    experiences.append(current_exp.copy())
                
                # Start new experience
                current_exp = self._parse_job_header_spacy(line)
                current_content = []
            else:
                current_content.append(line)
        
        # Save last experience
        if current_exp and current_content:
            current_exp['description'] = '\n'.join(current_content)
            experiences.append(current_exp)
        
        return experiences

    def _is_job_header_spacy(self, line: str) -> bool:
        """Check if line looks like a job header using spaCy"""
        # Skip lines that are clearly not job headers
        if len(line.strip()) < 5:
            return False
        
        # Skip lines that look like contact info
        if any(keyword in line.lower() for keyword in ['email:', 'phone:', 'location:', 'linkedin:', '@', '+91', '+1']):
            return False
        
        # Skip lines that are clearly date lines (like "January 2023 - Present | Bangalore, Karnataka")
        if re.search(r'\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{4}\s*[-–—]\s*(?:present|\d{4})\b', line, re.IGNORECASE):
            return False
        
        # Skip lines that are just dates
        if re.search(r'^\d{4}\s*[-–—]\s*(?:present|\d{4})\b', line, re.IGNORECASE):
            return False
        
        # Use spaCy to analyze the line
        line_doc = self.nlp(line)
        
        # Look for patterns like "Software Engineer at Google" or "Software Engineer - Company"
        patterns = [
            r'.*\bat\b.*',
            r'.*\b@\b.*',
            r'.*\bposition\b.*',
            r'.*\brole\b.*',
            r'.*\s+[-–—]\s+.*',  # Title - Company pattern
            r'.*\s+\([A-Z]+\)\s*$'  # Company with acronym like (TCS)
        ]
        
        for pattern in patterns:
            if re.search(pattern, line, re.IGNORECASE):
                return True
        
        # Use spaCy entities to detect job headers
        if any(ent.label_ in ['ORG', 'DATE'] for ent in line_doc.ents):
            return True
        
        # Check for common job titles with more specific patterns
        job_title_patterns = [
            r'\b(?:senior|junior|associate|lead|principal)\s+(?:software\s+)?(?:engineer|developer|architect|analyst|consultant|manager|coordinator)\b',
            r'\bsoftware\s+(?:engineer|developer|architect|analyst|consultant|manager|coordinator)\b',
            r'\b(?:full\s+stack|front\s+end|back\s+end|devops|data|machine\s+learning|ai|ml)\s+(?:engineer|developer|architect|analyst)\b',
            r'\b(?:engineer|developer|manager|analyst|consultant|specialist|architect)\b'
        ]
        
        line_lower = line.lower()
        for pattern in job_title_patterns:
            if re.search(pattern, line_lower):
                return True
        
        return False

    def _parse_job_header_spacy(self, header: str) -> Dict:
        """Parse job header using spaCy NLP with improved company extraction"""
        doc = self.nlp(header)
        
        experience = {
            'position': '',
            'company': '',
            'start_date': '',
            'end_date': '',
            'description': '',
            'achievements': [],
            'confidence': 0.0,
            'extraction_method': 'spacy_ner'
        }
        
        # Extract dates using spaCy
        dates = []
        for ent in doc.ents:
            if ent.label_ == 'DATE':
                date_text = ent.text
                # Validate that it's not a phone number
                if not self._looks_like_phone(date_text):
                    dates.append(date_text)
        
        if len(dates) >= 2:
            experience['start_date'] = dates[0]
            experience['end_date'] = dates[1]
        elif len(dates) == 1:
            experience['start_date'] = dates[0]
        
        # Improved company extraction - avoid mixing with dates/locations
        # Pattern 1: "Position - Company" (most common format)
        title_match = re.search(r'^(.+?)\s+[-–—]\s+(.+?)(?:\s*[-–—]\s*|\s*\|.*|$)', header, re.IGNORECASE)
        if title_match:
            experience['position'] = title_match.group(1).strip()
            potential_company = title_match.group(2).strip()
            # Clean company name - remove location info and extra whitespace
            company_clean = re.sub(r'\s*\|.*$', '', potential_company)  # Remove "| Location"
            company_clean = re.sub(r'\s*[-–—]\s*.*$', '', company_clean)  # Remove trailing date/location
            company_clean = re.sub(r'\s*,\s*[A-Za-z\s]+$', '', company_clean)  # Remove trailing location
            company_clean = company_clean.strip()
            # Additional check: if company looks like a date or "Present", skip it
            if (company_clean and len(company_clean) > 2 and 
                not re.match(r'^(Present|\d{4}|\w+\s+\d{4})$', company_clean, re.IGNORECASE)):
                experience['company'] = company_clean
        else:
            # Pattern 2: "Position at Company"
            title_match = re.search(r'^(.+?)\s+(?:at|@)\s+(.+?)(?:\s*[-–—]\s*|\s*\|.*|$)', header, re.IGNORECASE)
            if title_match:
                experience['position'] = title_match.group(1).strip()
                potential_company = title_match.group(2).strip()
                # Clean company name
                company_clean = re.sub(r'\s*\|.*$', '', potential_company)
                company_clean = re.sub(r'\s*[-–—]\s*.*$', '', company_clean)
                company_clean = re.sub(r'\s*,\s*[A-Za-z\s]+$', '', company_clean)
                if company_clean and len(company_clean) > 2:
                    experience['company'] = company_clean
            else:
                # Pattern 3: "Position | Company" or "Position | Location"
                title_match = re.search(r'^(.+?)\s*\|\s*(.+?)(?:\s*[-–—]\s*|\s*\|.*|$)', header, re.IGNORECASE)
                if title_match:
                    experience['position'] = title_match.group(1).strip()
                    potential_company = title_match.group(2).strip()
                    # Clean company name
                    company_clean = re.sub(r'\s*\|.*$', '', potential_company)
                    company_clean = re.sub(r'\s*[-–—]\s*.*$', '', company_clean)
                    company_clean = re.sub(r'\s*,\s*[A-Za-z\s]+$', '', company_clean)
                    if company_clean and len(company_clean) > 2:
                        experience['company'] = company_clean
                else:
                    # Fallback: try to extract position from the beginning
                    # Look for job title patterns first
                    title_patterns = [
                        r'^([A-Z][A-Za-z\s]+?(?:Engineer|Developer|Architect|Analyst|Consultant|Manager|Coordinator|Lead|Senior|Junior|Associate|Principal))\b',
                        r'^([A-Z][A-Za-z\s]+?(?:Software|Full\s+Stack|Front\s+End|Back\s+End|DevOps|Data|Machine\s+Learning|AI|ML))\b',
                        r'^([A-Z][A-Za-z\s]+?)\s*[-–—]\s*',  # "Software Engineer -"
                        r'^([A-Z][A-Za-z\s]+?)\s*\(',         # "Software Engineer ("
                        r'^([A-Z][A-Za-z\s]+?)\s*$',          # "Software Engineer" (standalone)
                    ]
                    
                    for pattern in title_patterns:
                        match = re.search(pattern, header, re.IGNORECASE)
                        if match:
                            potential_title = match.group(1).strip()
                            # Validate that it looks like a job title
                            if (len(potential_title) > 3 and 
                                not self._looks_like_phone(potential_title) and 
                                '@' not in potential_title):
                                experience['position'] = potential_title
                                break
                    
                    # If still no position, try first few words
                    if not experience['position']:
                        words = header.split()
                        if len(words) >= 2:
                            # Assume first 2-3 words are the position
                            experience['position'] = ' '.join(words[:min(3, len(words))])
        
        return experience

    def _extract_experience_from_document_spacy(self, doc: spacy.tokens.Doc) -> List[Dict]:
        """Extract experience from entire document using spaCy"""
        experiences = []
        
        # Extract experience from text patterns
        text = doc.text
        lines = text.split('\n')
        
        current_exp = {}
        current_content = []
        
        # Skip the first few lines (usually header/contact info)
        start_line = 0
        for i, line in enumerate(lines[:10]):
            if any(keyword in line.lower() for keyword in ['email:', 'phone:', 'location:', 'linkedin:', 'summary', 'objective']):
                start_line = i + 1
                break
        
        for i, line in enumerate(lines[start_line:], start_line):
            line = line.strip()
            if not line:
                continue
            
            # Skip lines that are clearly not job experience
            if self._looks_like_phone(line) or '@' in line or 'email' in line.lower():
                continue
            
            # Skip very short lines
            if len(line) < 5:
                continue
            
            # Check for job patterns (including Indian job titles and companies)
            job_patterns = [
                # Job title patterns
                r'.*\b(?:senior|junior|associate|lead|principal)\s+(?:software\s+)?(?:engineer|developer|architect|analyst|consultant|manager|coordinator)\b.*',
                r'.*\bsoftware\s+(?:engineer|developer|architect|analyst|consultant|manager|coordinator)\b.*',
                r'.*\b(?:full\s+stack|front\s+end|back\s+end|devops|data|machine\s+learning|ai|ml)\s+(?:engineer|developer|architect|analyst)\b.*',
                # Company patterns (Indian companies)
                r'.*\b(?:tcs|infosys|wipro|hcl|tech\s+mahindra|cognizant|accenture|capgemini|mindtree|larsen\s+&?\s+toubro|lt|mahindra|reliance|tata|birla)\b.*',
                # General patterns
                r'.*\bat\b.*',  # "Software Engineer at Google"
                r'.*\b@\b.*',   # "Software Engineer @ Google"
                r'.*\bposition\b.*',  # "Position: Software Engineer"
                r'.*\brole\b.*',      # "Role: Software Engineer"
            ]
            
            is_job_line = False
            for pattern in job_patterns:
                if re.search(pattern, line, re.IGNORECASE):
                    is_job_line = True
                    break
            
            # Also check for date patterns that might indicate job duration
            date_patterns = [
                r'\b\d{4}\s*[-–—]\s*(?:Present|\d{4})\b',  # 2020 - Present
                r'\b\d{4}\s*to\s*(?:Present|\d{4})\b',     # 2020 to Present
                r'\b\d{4}\s*-\s*(?:Present|\d{4})\b',      # 2020-Present
                r'\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{4}\s*[-–—]\s*(?:present|(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{4})\b',
            ]
            
            has_date = any(re.search(pattern, line, re.IGNORECASE) for pattern in date_patterns)
            
            # Additional check for Indian job patterns
            indian_job_patterns = [
                r'.*\b(?:tata\s+consultancy\s+services|tcs)\b.*',
                r'.*\binfosys\s+limited\b.*',
                r'.*\bwipro\s+(?:limited|technologies)\b.*',
                r'.*\bhcl\s+(?:technologies|limited)\b.*',
                r'.*\btech\s+mahindra\b.*',
                r'.*\bcognizant\s+(?:technology\s+solutions|limited)\b.*',
            ]
            
            has_indian_company = any(re.search(pattern, line, re.IGNORECASE) for pattern in indian_job_patterns)
            
            # Check if this line looks like a job header
            if self._is_job_header_spacy(line) or is_job_line or has_indian_company:
                # Save previous experience
                if current_exp and current_content:
                    current_exp['description'] = '\n'.join(current_content)
                    experiences.append(current_exp.copy())
                
                # Start new experience
                current_exp = self._parse_job_header_spacy(line)
                current_content = []
            elif current_exp:
                # Check if this line contains date information that should be part of the header
                if any(re.search(pattern, line, re.IGNORECASE) for pattern in date_patterns):
                    # This is a date line, update the current experience
                    if not current_exp.get('start_date'):
                        # Extract dates from this line
                        date_match = re.search(r'(\w+\s+\d{4})\s*[-–—]\s*(Present|\w+\s+\d{4})', line)
                        if date_match:
                            current_exp['start_date'] = date_match.group(1)
                            current_exp['end_date'] = date_match.group(2)
                else:
                    # Only add to description if it's not a date line and not empty
                    if line.strip() and not any(re.search(pattern, line, re.IGNORECASE) for pattern in date_patterns):
                        current_content.append(line)
        
        # Save last experience
        if current_exp and current_content:
            current_exp['description'] = '\n'.join(current_content)
            experiences.append(current_exp)
        
        return experiences

    def _clean_experience_entries(self, experiences: List[Dict]) -> List[Dict]:
        """Clean and deduplicate experience entries with confidence scores"""
        cleaned = []
        seen = set()
        
        for exp in experiences:
            # Create a unique key
            key = f"{exp.get('position', '')}-{exp.get('company', '')}"
            if key not in seen and key.strip():
                seen.add(key)
                
                # Calculate confidence score for this experience entry
                confidence = 0.0
                if exp.get('position'):
                    confidence += 0.3
                if exp.get('company'):
                    confidence += 0.3
                if exp.get('start_date'):
                    confidence += 0.2
                if exp.get('description'):
                    confidence += 0.2
                
                exp['confidence'] = round(confidence, 2)
                cleaned.append(exp)
        
        return cleaned[:10]  # Limit to top 10 experiences

    def _extract_education_with_spacy(self, doc: spacy.tokens.Doc, sections: Dict[str, ResumeSection]) -> List[Dict]:
        """Extract education using spaCy NLP"""
        education = []
        
        # Extract from education section if available
        if 'education' in sections:
            education_text = sections['education'].content
            education.extend(self._parse_education_section_spacy(education_text))
        
        # Extract from entire document using spaCy
        education.extend(self._extract_education_from_document_spacy(doc))
        
        return self._clean_education_entries(education)

    def _parse_education_section_spacy(self, section_text: str) -> List[Dict]:
        """Parse education section using spaCy"""
        education = []
        lines = section_text.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            edu_entry = self._parse_education_line_spacy(line)
            if edu_entry:
                education.append(edu_entry)
        
        return education

    def _parse_education_line_spacy(self, line: str) -> Optional[Dict]:
        """Parse a single education line using spaCy with improved institution extraction"""
        doc = self.nlp(line)
        
        edu = {
            'degree': '',
            'institution': '',
            'field': None,
            'graduation_date': '',
            'gpa': '',
            'confidence': 0.0,
            'extraction_method': 'spacy_ner'
        }
        
        # Skip lines that are clearly not education (like phone numbers, emails, etc.)
        if self._looks_like_phone(line) or '@' in line or 'email' in line.lower():
            return None
        
        # First, try to extract using regex patterns for better accuracy
        # Look for degree patterns first
        degree_patterns = [
            r'\b(bachelor|master|phd|doctorate|associate|diploma)\s+(?:of|in)\s+(?:technology|science|engineering|arts|commerce|computer|information|applications)\b',
            r'\b(b\.?tech|b\.?e|b\.?sc|b\.?com|b\.?ba|b\.?ca|m\.?tech|m\.?e|m\.?sc|m\.?com|m\.?ba|m\.?ca)\b',
            r'\b(bachelor|master)\s+(?:of|in)\s+computer\s+applications\b'
        ]
        
        for pattern in degree_patterns:
            match = re.search(pattern, line, re.IGNORECASE)
            if match:
                edu['degree'] = match.group(0).title()
                break
        
        # Look for institution patterns (improved to get complete names)
        institution_patterns = [
            # Full institution names with proper boundaries
            r'\b(?:university|college|school|institute|academy)\s+(?:of|at|,)?\s*([A-Z][A-Za-z\s&()]+?)(?:\s*[,.]|\s*$|\s*\()',
            r'\b([A-Z][A-Za-z\s&()]+?)\s+(?:university|college|school|institute|academy)\b',
            # Indian institutions with abbreviations
            r'\b([A-Z][A-Za-z\s&()]+?)\s*\(([A-Z]+)\)',  # For patterns like "National Institute of Technology (NIT)"
            r'\b(iit|nit|iim|nift|nid|nsit|dtu|jnu|du)\b',
            # More specific patterns for complete names
            r'\b([A-Z][A-Za-z\s&()]+?(?:University|College|School|Institute|Academy))\b',
            r'\b([A-Z][A-Za-z\s&()]+?)\s+(?:Technical|Engineering|Medical|Dental|Pharmacy|Polytechnic)\s+(?:University|College|Institute)\b',
            # Pattern for "National Institute of Technology" specifically
            r'\b(National\s+Institute\s+of\s+Technology)\b',
            r'\b([A-Z][A-Za-z\s]+?)\s*[-–—]\s*([A-Z][A-Za-z\s]+?)\s*[-–—]\s*([A-Z][A-Za-z\s]+?)\b',
        ]
        
        for pattern in institution_patterns:
            match = re.search(pattern, line, re.IGNORECASE)
            if match:
                if len(match.groups()) > 1:
                    # For patterns with multiple groups like "Name (Abbr)"
                    edu['institution'] = f"{match.group(1)} ({match.group(2)})"
                else:
                    institution = match.group(1).strip()
                    # Clean up the institution name
                    institution = re.sub(r'\s+', ' ', institution)  # Normalize whitespace
                    institution = re.sub(r'[^\w\s&()]', '', institution)  # Remove unwanted characters
                    if len(institution) > 3:  # Ensure it's not too short
                        edu['institution'] = institution
                break
        
        # If we still don't have an institution, try to extract from the full line
        if not edu['institution']:
            # Look for patterns like "Degree - Institution - Date"
            full_pattern = re.search(r'([^-–—]+?)\s*[-–—]\s*([^-–—]+?)\s*[-–—]\s*([^-–—]+?)(?:\s*[-–—]\s*([^-–—]+?))?', line)
            if full_pattern:
                # The second group is likely the institution
                potential_institution = full_pattern.group(2).strip()
                if len(potential_institution) > 5 and not self._looks_like_phone(potential_institution):
                    edu['institution'] = potential_institution
        
        # If still no institution, try to get the full institution name from the line
        if not edu['institution'] or len(edu['institution'].split()) < 2:
            # Look for "National Institute of Technology" specifically
            nit_pattern = re.search(r'(National\s+Institute\s+of\s+Technology)', line, re.IGNORECASE)
            if nit_pattern:
                edu['institution'] = nit_pattern.group(1)
            else:
                # Try to extract institution from the line more broadly
                words = line.split()
                for i, word in enumerate(words):
                    if word.lower() in ['national', 'institute', 'technology', 'university', 'college']:
                        # Get surrounding words to form complete institution name
                        start = max(0, i-2)
                        end = min(len(words), i+3)
                        potential_institution = ' '.join(words[start:end])
                        if len(potential_institution.split()) >= 2:
                            edu['institution'] = potential_institution
                            break
        
        # Look for date patterns (year ranges or single years) - improved validation
        date_patterns = [
            r'\b(19|20)\d{2}\s*[-–]\s*(19|20)\d{2}\b',  # Year ranges like 2017-2021
            r'\b(19|20)\d{2}\b',  # Single years
            r'\b(?:graduated|completed|finished)\s+(?:in\s+)?(19|20)\d{2}\b'
        ]
        
        for pattern in date_patterns:
            match = re.search(pattern, line)
            if match:
                date_text = match.group(0)
                # Additional validation to ensure it's not a phone number
                if not self._looks_like_phone(date_text) and len(date_text) <= 10:
                    edu['graduation_date'] = date_text
                    break
        
        # Look for GPA patterns
        gpa_patterns = [
            r'\b(?:gpa|cgpa|grade)\s*:?\s*(\d+\.?\d*)\s*/\s*(\d+\.?\d*)\b',
            r'\b(?:gpa|cgpa|grade)\s*:?\s*(\d+\.?\d*)\b'
        ]
        
        for pattern in gpa_patterns:
            match = re.search(pattern, line, re.IGNORECASE)
            if match:
                if len(match.groups()) > 1:
                    edu['gpa'] = f"{match.group(1)}/{match.group(2)}"
                else:
                    edu['gpa'] = match.group(1)
                break
        
        # Fallback: use spaCy entities if regex didn't find anything
        if not edu['institution']:
            for ent in doc.ents:
                if ent.label_ == 'ORG' and self._is_educational_institution(ent.text):
                    # Additional validation to avoid false positives
                    if not self._looks_like_phone(ent.text) and len(ent.text) > 2:
                        edu['institution'] = ent.text
                        break
        
        if not edu['graduation_date']:
            for ent in doc.ents:
                if ent.label_ == 'DATE' and not self._looks_like_phone(ent.text):
                    # Additional validation for dates
                    if len(ent.text) <= 10 and re.match(r'^\d{4}', ent.text):
                        edu['graduation_date'] = ent.text
                        break
        
        # Only return if we have meaningful data and it's not clearly wrong
        if (edu['degree'] or edu['institution']) and not self._looks_like_phone(edu['institution']):
            return edu
        
        return None

    def _extract_education_from_document_spacy(self, doc: spacy.tokens.Doc) -> List[Dict]:
        """Extract education from entire document using spaCy"""
        education = []
        
        # Extract education from text patterns
        text = doc.text
        lines = text.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Skip lines that are too short or too long
            if len(line) < 10 or len(line) > 200:
                continue
            
            # Skip lines that look like headers or contact info
            if re.match(r'^[A-Z\s]+$', line) or 'email' in line.lower() or 'phone' in line.lower():
                continue
            
            # Check for education patterns (including Indian institutions)
            edu_patterns = [
                # Degree patterns
                r'.*\b(?:bachelor|master|phd|doctorate|associate|diploma)\s+(?:of|in)\s+(?:technology|science|engineering|arts|commerce|computer|information|applications)\b.*',
                r'.*\b(?:b\.?tech|b\.?e|b\.?sc|b\.?com|b\.?ba|b\.?ca|m\.?tech|m\.?e|m\.?sc|m\.?com|m\.?ba|m\.?ca)\b.*',
                r'.*\b(?:bachelor|master)\s+(?:of|in)\s+computer\s+applications\b.*',
                # Institution patterns
                r'.*\b(?:university|college|school|institute|academy)\b.*',
                r'.*\b(?:iit|nit|iim|nift|nid|nsit|dtu|jnu|du)\b.*',  # Indian institutions
                r'.*\b(?:technical|engineering|medical|dental|pharmacy|polytechnic)\s+(?:university|college|institute)\b.*',
            ]
            
            is_edu_line = any(re.search(pattern, line, re.IGNORECASE) for pattern in edu_patterns)
            
            if is_edu_line:
                edu_entry = self._parse_education_line_spacy(line)
                if edu_entry and (edu_entry.get('degree') or edu_entry.get('institution')):
                    education.append(edu_entry)
        
        return education

    def _is_educational_institution(self, text: str) -> bool:
        """Check if text looks like an educational institution (including Indian institutions)"""
        edu_keywords = [
            'university', 'college', 'school', 'institute', 'academy',
            'iit', 'nit', 'iim', 'nift', 'nid', 'nsit', 'dtu', 'jnu', 'du',
            'technical', 'engineering', 'medical', 'dental', 'pharmacy',
            'polytechnic', 'it', 'information technology'
        ]
        text_lower = text.lower()
        return any(keyword in text_lower for keyword in edu_keywords)

    def _looks_like_phone(self, text: str) -> bool:
        """Check if text looks like a phone number"""
        # Remove common phone number separators
        cleaned = re.sub(r'[\s\-\(\)\+]', '', text)
        # Check if it's a sequence of digits that could be a phone number
        return bool(re.match(r'^\d{7,15}$', cleaned))

    def _clean_education_entries(self, education: List[Dict]) -> List[Dict]:
        """Clean and deduplicate education entries with confidence scores"""
        cleaned = []
        seen = set()
        
        for edu in education:
            key = f"{edu.get('degree', '')}-{edu.get('institution', '')}"
            if key not in seen and key.strip():
                seen.add(key)
                
                # Calculate confidence score for this education entry
                confidence = 0.0
                if edu.get('degree'):
                    confidence += 0.4
                if edu.get('institution'):
                    confidence += 0.4
                if edu.get('graduation_date'):
                    confidence += 0.2
                
                edu['confidence'] = round(confidence, 2)
                cleaned.append(edu)
        
        return cleaned[:5]  # Limit to top 5 education entries

    def _extract_certifications_with_spacy(self, doc: spacy.tokens.Doc, sections: Dict[str, ResumeSection]) -> List[Dict]:
        """Extract certifications using spaCy NLP"""
        certifications = []
        
        # Extract from certifications section if available
        if 'certifications' in sections:
            cert_text = sections['certifications'].content
            certifications.extend(self._parse_certifications_section_spacy(cert_text))
        
        # Extract certifications from entire document
        text = doc.text
        lines = text.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Skip lines that are too short or too long
            if len(line) < 10 or len(line) > 150:
                continue
            
            # Skip lines that look like headers or contact info
            if re.match(r'^[A-Z\s]+$', line) or 'email' in line.lower() or 'phone' in line.lower():
                continue
            
            # Check for certification patterns
            cert_patterns = [
                r'.*\bcertified\b.*',      # "AWS Certified"
                r'.*\bcertification\b.*',  # "Professional Certification"
                r'.*\bcertificate\b.*',    # "Certificate in"
                r'.*\blicensed\b.*',       # "Licensed Professional"
                r'.*\bcredential\b.*',     # "Professional Credential"
                r'.*\b(?:aws|azure|gcp|oracle|microsoft|google|amazon)\s+(?:certified|certification)\b.*',  # Cloud certifications
                r'.*\b(?:ocpjp|ocp|oca|ocm)\b.*',  # Oracle certifications
                r'.*\b(?:ccna|ccnp|ccie)\b.*',  # Cisco certifications
                r'.*\b(?:pmp|prince2)\b.*',  # Project management certifications
            ]
            
            is_cert_line = any(re.search(pattern, line, re.IGNORECASE) for pattern in cert_patterns)
            
            if is_cert_line:
                cert = self._parse_certification_line_spacy(line)
                if cert and cert.get('name'):
                    certifications.append(cert)
        
        return self._clean_certification_entries(certifications)

    def _parse_certifications_section_spacy(self, section_text: str) -> List[Dict]:
        """Parse certifications section using spaCy"""
        certifications = []
        lines = section_text.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            cert = self._parse_certification_line_spacy(line)
            if cert:
                certifications.append(cert)
        
        return certifications

    def _parse_certification_line_spacy(self, line: str) -> Optional[Dict]:
        """Parse a single certification line using spaCy"""
        doc = self.nlp(line)
        
        cert = {
            'name': '',
            'issuer': '',
            'date': '',
            'expiry': None,
            'confidence': 0.0,
            'extraction_method': 'spacy_ner'
        }
        
        # Skip lines that are clearly not certifications
        if self._looks_like_phone(line) or '@' in line or 'email' in line.lower():
            return None
        
        # Skip lines that are too long (likely not a certification)
        if len(line) > 150:
            return None
        
        # First, try to extract using regex patterns for better accuracy
        # Look for certification name patterns
        cert_name_patterns = [
            r'\b(aws|azure|gcp|oracle|microsoft|google|amazon)\s+(?:certified|certification)\s+([a-z\s]+?)(?:\s*$|\s*[,.]|\s*\(|\s*\-)',
            r'\b(ocpjp|ocp|oca|ocm)\b',
            r'\b(ccna|ccnp|ccie)\b',
            r'\b(pmp|prince2)\b',
            r'\b([a-z\s]+?)\s+(?:certified|certification|certificate)\b',
            r'\b(?:certified|certification|certificate)\s+(?:in\s+)?([a-z\s]+?)(?:\s*$|\s*[,.]|\s*\(|\s*\-)',
            # Pattern for "AWS Developer Associate" specifically
            r'\b(aws)\s+(developer|solutions|architect|devops|security|database|machine\s+learning)\s+(associate|professional|specialty)\b',
            r'\b(oracle)\s+(professional|associate|master|expert)\s+(java|database|cloud|middleware)\s+(programmer|developer|administrator|architect)\b',
            r'\b(mongodb)\s+(certified|professional)\s+(developer|administrator|architect)\b',
            r'\b(docker)\s+(certified|professional)\s+(associate|developer|administrator)\b',
        ]
        
        for pattern in cert_name_patterns:
            match = re.search(pattern, line, re.IGNORECASE)
            if match:
                if len(match.groups()) > 1:
                    # For patterns with multiple groups
                    cert['name'] = f"{match.group(1)} {match.group(2)}".title()
                else:
                    cert['name'] = match.group(1).title()
                break
        
        # Look for issuer patterns
        issuer_patterns = [
            r'\b(aws|amazon|microsoft|oracle|google|cisco|pmi|axelos)\b',
            r'\b(?:by|from|issued\s+by)\s+([a-z\s]+?)(?:\s*$|\s*[,.]|\s*\()',
            r'\b([a-z\s]+?)\s+(?:certification|certified)\b'
        ]
        
        for pattern in issuer_patterns:
            match = re.search(pattern, line, re.IGNORECASE)
            if match:
                cert['issuer'] = match.group(1).title() if match.groups() else match.group(0).title()
                break
        
        # Look for date patterns (avoid phone numbers)
        date_patterns = [
            r'\b(19|20)\d{2}\b',  # Years
            r'\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+(19|20)\d{2}\b',
            r'\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\s+(19|20)\d{2}\b'
        ]
        
        for pattern in date_patterns:
            match = re.search(pattern, line, re.IGNORECASE)
            if match and not self._looks_like_phone(match.group(0)):
                cert['date'] = match.group(0)
                break
        
        # Fallback: use spaCy entities if regex didn't find anything
        if not cert['issuer']:
            for ent in doc.ents:
                if ent.label_ == 'ORG' and not self._is_educational_institution(ent.text):
                    # Additional validation to avoid false positives
                    if not self._looks_like_phone(ent.text) and len(ent.text) < 50:
                        cert['issuer'] = ent.text
                        break
        
        if not cert['date']:
            for ent in doc.ents:
                if ent.label_ == 'DATE' and not self._looks_like_phone(ent.text):
                    # Additional validation for dates
                    if len(ent.text) <= 10 and re.match(r'^\d{4}', ent.text):
                        cert['date'] = ent.text
                        break
        
        # If we still don't have a name, try to extract from the line
        if not cert['name']:
            # Remove issuer and date from the line to get the name
            line_clean = line
            if cert['issuer']:
                line_clean = re.sub(re.escape(cert['issuer']), '', line_clean, flags=re.IGNORECASE)
            if cert['date']:
                line_clean = re.sub(re.escape(cert['date']), '', line_clean, flags=re.IGNORECASE)
            
            # Clean up the remaining text
            line_clean = re.sub(r'[^\w\s]', ' ', line_clean).strip()
            if line_clean and len(line_clean) < 100:  # Avoid very long text
                cert['name'] = line_clean.title()
        
        # Only return if we have a meaningful name and it's not clearly wrong
        if (cert['name'] and len(cert['name']) < 100 and 
            not self._looks_like_phone(cert['name']) and 
            not self._looks_like_phone(cert['issuer'])):
            return cert
        
        return None

    def _clean_certification_entries(self, certifications: List[Dict]) -> List[Dict]:
        """Clean and deduplicate certification entries with confidence scores"""
        cleaned = []
        seen = set()
        
        for cert in certifications:
            key = f"{cert.get('name', '')}-{cert.get('issuer', '')}"
            if key not in seen and key.strip():
                seen.add(key)
                
                # Calculate confidence score for this certification entry
                confidence = 0.0
                if cert.get('name'):
                    confidence += 0.5
                if cert.get('issuer'):
                    confidence += 0.3
                if cert.get('date'):
                    confidence += 0.2
                
                cert['confidence'] = round(confidence, 2)
                cleaned.append(cert)
        
        return cleaned[:10]  # Limit to top 10 certifications

    def _extract_languages_with_spacy(self, doc: spacy.tokens.Doc, sections: Dict[str, ResumeSection]) -> List[str]:
        """Extract languages using spaCy NLP"""
        languages = []
        
        # Extract from languages section if available
        if 'languages' in sections:
            lang_text = sections['languages'].content
            languages.extend(self._parse_languages_section_spacy(lang_text))
        
        # Extract languages from entire document
        text = doc.text
        lines = text.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Check for language patterns
            lang_patterns = [
                r'.*\blanguage\b.*',     # "Language Skills"
                r'.*\blanguages\b.*',    # "Languages"
                r'.*\bfluent\b.*',       # "Fluent in"
                r'.*\bnative\b.*',       # "Native English"
                r'.*\bintermediate\b.*', # "Intermediate Spanish"
                r'.*\bconversational\b.*', # "Conversational Hindi"
                r'.*\bbasic\b.*',        # "Basic Telugu"
                r'.*\bprofessional\b.*', # "Professional English"
            ]
            
            is_lang_line = any(re.search(pattern, line, re.IGNORECASE) for pattern in lang_patterns)
            
            if is_lang_line:
                # Extract languages from this line
                line_languages = self._parse_languages_section_spacy(line)
                languages.extend(line_languages)
        
        # Also look for language names directly in the text
        common_languages = [
            'english', 'spanish', 'french', 'german', 'italian', 'portuguese',
            'russian', 'chinese', 'japanese', 'korean', 'arabic', 'hindi',
            'dutch', 'swedish', 'norwegian', 'danish', 'finnish', 'polish',
            # Indian languages
            'hindi', 'tamil', 'telugu', 'kannada', 'malayalam', 'marathi',
            'gujarati', 'punjabi', 'bengali', 'odia', 'assamese', 'sanskrit',
            'urdu', 'konkani', 'manipuri', 'nepali', 'bodo', 'santhali',
            'kashmiri', 'dogri', 'maithili', 'sindhi'
        ]
        
        # Look for language names in the entire text
        text_lower = text.lower()
        for lang in common_languages:
            if lang in text_lower and lang.title() not in languages:
                languages.append(lang.title())
        
        return list(set(languages))[:10]  # Limit to top 10 languages

    def _parse_languages_section_spacy(self, section_text: str) -> List[str]:
        """Parse languages section using spaCy"""
        languages = []
        
        # Common language names (including Indian languages)
        common_languages = [
            'english', 'spanish', 'french', 'german', 'italian', 'portuguese',
            'russian', 'chinese', 'japanese', 'korean', 'arabic', 'hindi',
            'dutch', 'swedish', 'norwegian', 'danish', 'finnish', 'polish',
            # Indian languages
            'hindi', 'tamil', 'telugu', 'kannada', 'malayalam', 'marathi',
            'gujarati', 'punjabi', 'bengali', 'odia', 'assamese', 'sanskrit',
            'urdu', 'konkani', 'manipuri', 'nepali', 'bodo', 'santhali',
            'kashmiri', 'dogri', 'maithili', 'sindhi'
        ]
        
        # Split by delimiters and check for language names
        delimiters = [',', ';', '|', '\n', '•', '-']
        for delimiter in delimiters:
            parts = section_text.split(delimiter)
            for part in parts:
                lang = part.strip().lower()
                if lang in common_languages:
                    languages.append(lang.title())
        
        return languages

    def _extract_projects_with_spacy(self, doc: spacy.tokens.Doc, sections: Dict[str, ResumeSection]) -> List[Dict]:
        """Extract projects using spaCy NLP with improved detection"""
        projects = []
        
        # Extract from projects section if available
        if 'projects' in sections:
            project_text = sections['projects'].content
            projects.extend(self._parse_projects_section_spacy(project_text))
        
        # Extract projects from entire document with better patterns
        text = doc.text
        lines = text.split('\n')
        
        current_project = {}
        current_description = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Check for project patterns with more specific matching
            project_patterns = [
                r'^[A-Z][A-Za-z\s]+(?:Platform|Application|System|API|Website|App|Solution|Tool|Dashboard|Portal)\s*[-–—]',  # "E-commerce Platform -"
                r'^[A-Z][A-Za-z\s]+(?:Messaging|Chat|Social|Blog|Forum|Marketplace|Store|Shop)\s*[-–—]',  # "Real-time Messaging -"
                r'^[A-Z][A-Za-z\s]+(?:Management|Tracking|Monitoring|Analytics|Reporting)\s*[-–—]',  # "Project Management -"
                r'.*\b(?:developed|built|created|implemented)\s+(?:a\s+)?(?:complete\s+)?(?:ecommerce|platform|application|system|website|api|dashboard|portal|tool|app|solution)\b.*',
                r'.*\b(?:developed|built|created|implemented)\s+(?:a\s+)?(?:real.time|messaging|chat|social|blog|forum|marketplace|store|shop)\b.*',
            ]
            
            is_project_line = any(re.search(pattern, line, re.IGNORECASE) for pattern in project_patterns)
            
            if is_project_line:
                # Save previous project
                if current_project and current_description:
                    current_project['description'] = '\n'.join(current_description)
                    projects.append(current_project.copy())
                
                # Start new project
                current_project = self._parse_project_header_spacy(line)
                current_description = []
            elif current_project:
                current_description.append(line)
        
        # Save last project
        if current_project and current_description:
            current_project['description'] = '\n'.join(current_description)
            projects.append(current_project)
        
        return self._clean_project_entries(projects)

    def _parse_projects_section_spacy(self, section_text: str) -> List[Dict]:
        """Parse projects section using spaCy"""
        projects = []
        lines = section_text.split('\n')
        
        current_project = {}
        current_description = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Check if line looks like a project header using spaCy
            if self._is_project_header_spacy(line):
                # Save previous project
                if current_project and current_description:
                    current_project['description'] = '\n'.join(current_description)
                    projects.append(current_project.copy())
                
                # Start new project
                current_project = self._parse_project_header_spacy(line)
                current_description = []
            else:
                current_description.append(line)
        
        # Save last project
        if current_project and current_description:
            current_project['description'] = '\n'.join(current_description)
            projects.append(current_project)
        
        return projects

    def _is_project_header_spacy(self, line: str) -> bool:
        """Check if line looks like a project header using spaCy"""
        # Look for patterns like "Project Name - Description"
        patterns = [
            r'^[A-Z][A-Za-z\s]+[-–—]',
            r'^[A-Z][A-Za-z\s]+:',
            r'^Project\s+',
            r'^[A-Z][A-Za-z\s]+\s+\([0-9]{4}\)'
        ]
        
        for pattern in patterns:
            if re.search(pattern, line):
                return True
        
        return False

    def _parse_project_header_spacy(self, header: str) -> Dict:
        """Parse project header using spaCy with improved name and technology extraction"""
        project = {
            'name': '',
            'description': '',
            'technologies': [],
            'url': '',
            'confidence': 0.0,
            'extraction_method': 'spacy_pattern'
        }
        
        # Extract project name (everything before dash, colon, or pipe)
        name_match = re.search(r'^([^-–—:|]+)', header)
        if name_match:
            project_name = name_match.group(1).strip()
            # Clean up project name - remove common prefixes and get complete name
            project_name = re.sub(r'^(Developed|Built|Created|Implemented)\s+', '', project_name, flags=re.IGNORECASE)
            project_name = re.sub(r'^(a|an)\s+', '', project_name, flags=re.IGNORECASE)
            # Get the complete project name (up to first meaningful break)
            words = project_name.split()
            if len(words) > 1:
                # Look for complete project names
                complete_name_patterns = [
                    r'^([A-Za-z\s]+?(?:ecommerce|platform|application|system|website|api|dashboard|portal|tool|app|solution))',
                    r'^([A-Za-z\s]+?(?:messaging|chat|social|blog|forum|marketplace|store|shop))',
                    r'^([A-Za-z\s]+?(?:management|tracking|monitoring|analytics|reporting))',
                    r'^([A-Za-z\s]+?(?:platform|application|system|website|api|dashboard|portal|tool|app|solution))',
                ]
                
                for pattern in complete_name_patterns:
                    match = re.search(pattern, project_name, re.IGNORECASE)
                    if match:
                        project['name'] = match.group(1).strip().title()
                        break
                else:
                    # Fallback: take first few meaningful words
                    meaningful_words = []
                    for word in words[:6]:  # Limit to 6 words
                        if len(word) > 2 and word.lower() not in ['the', 'and', 'for', 'with', 'using']:
                            meaningful_words.append(word)
                    if meaningful_words:
                        project['name'] = ' '.join(meaningful_words).title()
            else:
                project['name'] = project_name.title()
        
        # Extract technologies using more sophisticated patterns
        # Look for technology patterns in the header
        tech_patterns = [
            r'\b(?:using|with|built\s+with|developed\s+with|technologies?:\s*)([^.]+)',
            r'\b(?:Spring\s+Boot|React\.js|Node\.js|Python|Java|JavaScript|TypeScript|Django|Flask|Angular|Vue\.js|MongoDB|MySQL|PostgreSQL|Redis|Docker|Kubernetes|AWS|Azure|GCP)\b',
            r'\b(?:HTML|CSS|SQL|Git|Jenkins|Jira|Postman|Figma|Adobe|VSCode|IntelliJ|Eclipse|Maven|Gradle|npm|yarn|webpack|gulp|grunt)\b',
        ]
        
        technologies = set()
        for pattern in tech_patterns:
            matches = re.findall(pattern, header, re.IGNORECASE)
            for match in matches:
                if isinstance(match, str):
                    # Clean up the match
                    tech = match.strip()
                    if tech and len(tech) > 1:
                        # Split by common delimiters and add each technology
                        for tech_part in re.split(r'[,;\s]+', tech):
                            tech_part = tech_part.strip()
                            if tech_part and self._is_likely_skill(tech_part.lower()):
                                technologies.add(tech_part)
        
        # Also check individual tokens using spaCy - but be more selective
        doc = self.nlp(header)
        for token in doc:
            if (self._is_likely_skill(token.text.lower()) and 
                len(token.text) > 2 and 
                token.text.lower() not in ['the', 'and', 'for', 'with', 'using', 'built', 'developed']):
                technologies.add(token.text)
        
        project['technologies'] = list(technologies)
        return project

    def _clean_project_entries(self, projects: List[Dict]) -> List[Dict]:
        """Clean and deduplicate project entries with confidence scores"""
        cleaned = []
        seen = set()
        
        for project in projects:
            key = project.get('name', '')
            if key not in seen and key.strip():
                seen.add(key)
                
                # Calculate confidence score for this project entry
                confidence = 0.0
                if project.get('name'):
                    confidence += 0.4
                if project.get('description'):
                    confidence += 0.3
                if project.get('technologies'):
                    confidence += 0.3
                
                project['confidence'] = round(confidence, 2)
                cleaned.append(project)
        
        return cleaned[:10]  # Limit to top 10 projects

    def _calculate_spacy_confidence(self, result: Dict[str, Any], doc: spacy.tokens.Doc) -> float:
        """Calculate confidence score based on spaCy extraction quality"""
        confidence = 0.0
        total_fields = 0
        
        # Check each field
        if result.get('name'):
            confidence += 0.15
        total_fields += 1
        
        if result.get('email'):
            confidence += 0.1
        total_fields += 1
        
        if result.get('phone'):
            confidence += 0.1
        total_fields += 1
        
        if result.get('location'):
            confidence += 0.1
        total_fields += 1
        
        if result.get('summary'):
            confidence += 0.1
        total_fields += 1
        
        if result.get('skills'):
            confidence += 0.15
        total_fields += 1
        
        if result.get('experience'):
            confidence += 0.2
        total_fields += 1
        
        if result.get('education'):
            confidence += 0.1
        total_fields += 1
        
        # Normalize confidence
        if total_fields > 0:
            confidence = min(confidence, 1.0)
        
        return round(confidence, 2)

    def _get_fallback_result(self) -> Dict[str, Any]:
        """Return fallback result when parsing fails"""
        return {
            'name': '',
            'email': '',
            'phone': '',
            'location': '',
            'summary': '',
            'skills': [],
            'experience': [],
            'education': [],
            'certifications': [],
            'languages': [],
            'projects': [],
            'confidence_score': 0.0
        }

    def _clean_final_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Clean and validate final result"""
        # Ensure all required fields exist
        required_fields = [
            'name', 'email', 'phone', 'location', 'summary',
            'skills', 'experience', 'education', 'certifications',
            'languages', 'projects', 'confidence_score'
        ]
        
        for field in required_fields:
            if field not in result:
                if field in ['skills', 'experience', 'education', 'certifications', 'languages', 'projects']:
                    result[field] = []
                elif field == 'confidence_score':
                    result[field] = 0.0
                else:
                    result[field] = ''
        
        return result 