import io
import re
from typing import Optional, List
import logging

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False

class PDFExtractor:
    """
    Optimized PDF text extractor for spaCy-based resume parsing
    Focuses on clean text extraction without unnecessary dependencies
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        if not PDFPLUMBER_AVAILABLE:
            self.logger.error("pdfplumber not available. Please install with: pip install pdfplumber")
    
    def extract_text(self, pdf_file: bytes) -> Optional[str]:
        """Extract text from PDF optimized for spaCy processing"""
        try:
            self.logger.info("Starting PDF extraction with pdfplumber")
            
            text = self._extract_with_pdfplumber(pdf_file)
            
            if text:
                self.logger.info(f"pdfplumber returned {len(text)} characters")
                if len(text.strip()) > 50:
                    # Optimize text for spaCy processing
                    cleaned_text = self._optimize_for_spacy(text)
                    self.logger.info(f"After spaCy optimization: {len(cleaned_text)} characters")
                    
                    if self._validate_for_spacy(cleaned_text):
                        self.logger.info("Successfully extracted text optimized for spaCy")
                        return cleaned_text
                    else:
                        self.logger.warning("spaCy validation failed")
                        if len(cleaned_text) > 100:
                            self.logger.info(f"Returning text despite validation failure (length: {len(cleaned_text)})")
                            return cleaned_text
                else:
                    self.logger.warning(f"pdfplumber returned too little text: {len(text.strip())} chars")
            else:
                self.logger.warning("pdfplumber returned None or empty text")
            
            self.logger.error("PDF extraction failed")
            return None
            
        except Exception as e:
            self.logger.error(f"Error in PDF extraction: {e}")
            return None
    
    def _extract_with_pdfplumber(self, pdf_file: bytes) -> Optional[str]:
        """Extract using pdfplumber optimized for spaCy"""
        if not PDFPLUMBER_AVAILABLE:
            return None
            
        try:
            with pdfplumber.open(io.BytesIO(pdf_file)) as pdf:
                text_parts = []
                
                for page in pdf.pages:
                    # Use layout=True for better text structure preservation
                    page_text = page.extract_text(layout=True)
                    if page_text:
                        text_parts.append(page_text)
                    
                    # Extract tables separately for better structure
                    tables = page.extract_tables()
                    for table in tables:
                        table_text = self._extract_text_from_table(table)
                        if table_text:
                            text_parts.append(table_text)
                
                return '\n\n'.join(text_parts)
                
        except Exception as e:
            self.logger.error(f"pdfplumber extraction failed: {e}")
            return None
    
    def _extract_text_from_table(self, table: List[List[str]]) -> str:
        """Extract text from pdfplumber table optimized for spaCy"""
        if not table:
            return ""
        
        text_parts = []
        for row in table:
            row_text = " | ".join([cell.strip() for cell in row if cell and cell.strip()])
            if row_text:
                text_parts.append(row_text)
        
        return '\n'.join(text_parts)
    
    def _optimize_for_spacy(self, text: str) -> str:
        """Optimize text specifically for spaCy NLP processing with Indian CV enhancements"""
        if not text:
            return ""
        
        # Basic cleanup
        text = re.sub(r'\t+', ' ', text)
        text = re.sub(r'\r\n', '\n', text)
        text = re.sub(r'\r', '\n', text)
        
        # Remove PDF artifacts that confuse spaCy
        text = re.sub(r'\(cid:\d+\)', '', text)  # Remove PDF character codes
        text = re.sub(r'[^\x20-\x7E\n]', '', text)  # Remove non-printable characters
        
        # Fix common text issues that affect spaCy parsing
        text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)  # Fix camelCase
        text = re.sub(r'([A-Z])([A-Z][a-z])', r'\1 \2', text)  # Fix ALLCAPS followed by TitleCase
        
        # Indian CV specific fixes
        # Fix common Indian name formatting issues
        text = re.sub(r'([A-Z])\s+([A-Z])\s+([A-Z])', r'\1 \2 \3', text)  # Fix spaced initials
        text = re.sub(r'([A-Z])\s*\.\s*([A-Z])\s*\.\s*([A-Z])', r'\1 \2 \3', text)  # Fix dotted initials
        
        # Fix Indian phone number formatting
        text = re.sub(r'(\+91)\s*(\d{5})\s*(\d{5})', r'\1 \2 \3', text)  # Standardize +91 format
        text = re.sub(r'(\d{5})\s*(\d{5})', r'\1 \2', text)  # Fix 10-digit numbers
        
        # Fix common Indian job title and company name issues
        text = re.sub(r'(\w+)\s*[-–—]\s*(\w+)\s*[-–—]\s*(\w+)', r'\1 - \2 - \3', text)  # Fix multiple dashes
        text = re.sub(r'(\w+)\s*\|\s*(\w+)\s*\|\s*(\w+)', r'\1 | \2 | \3', text)  # Fix multiple pipes
        
        # Fix common Indian education degree abbreviations
        text = re.sub(r'\bB\.?\s*Tech\.?\b', 'B.Tech', text, flags=re.IGNORECASE)
        text = re.sub(r'\bM\.?\s*Tech\.?\b', 'M.Tech', text, flags=re.IGNORECASE)
        text = re.sub(r'\bB\.?\s*E\.?\b', 'B.E', text, flags=re.IGNORECASE)
        text = re.sub(r'\bM\.?\s*E\.?\b', 'M.E', text, flags=re.IGNORECASE)
        text = re.sub(r'\bB\.?\s*Sc\.?\b', 'B.Sc', text, flags=re.IGNORECASE)
        text = re.sub(r'\bM\.?\s*Sc\.?\b', 'M.Sc', text, flags=re.IGNORECASE)
        text = re.sub(r'\bB\.?\s*Com\.?\b', 'B.Com', text, flags=re.IGNORECASE)
        text = re.sub(r'\bM\.?\s*Com\.?\b', 'M.Com', text, flags=re.IGNORECASE)
        text = re.sub(r'\bB\.?\s*BA\.?\b', 'BBA', text, flags=re.IGNORECASE)
        text = re.sub(r'\bM\.?\s*BA\.?\b', 'MBA', text, flags=re.IGNORECASE)
        text = re.sub(r'\bB\.?\s*CA\.?\b', 'BCA', text, flags=re.IGNORECASE)
        text = re.sub(r'\bM\.?\s*CA\.?\b', 'MCA', text, flags=re.IGNORECASE)
        
        # Fix common Indian job title abbreviations
        text = re.sub(r'\bS\.?\s*E\.?\b', 'Software Engineer', text, flags=re.IGNORECASE)
        text = re.sub(r'\bS\.?\s*D\.?\b', 'Software Developer', text, flags=re.IGNORECASE)
        text = re.sub(r'\bT\.?\s*L\.?\b', 'Team Lead', text, flags=re.IGNORECASE)
        text = re.sub(r'\bP\.?\s*M\.?\b', 'Project Manager', text, flags=re.IGNORECASE)
        
        # Fix common Indian education/degree abbreviations
        text = re.sub(r'\bB\.?\s*Tech\.?\b', 'B.Tech', text, flags=re.IGNORECASE)
        text = re.sub(r'\bM\.?\s*Tech\.?\b', 'M.Tech', text, flags=re.IGNORECASE)
        text = re.sub(r'\bB\.?\s*E\.?\b', 'B.E', text, flags=re.IGNORECASE)
        text = re.sub(r'\bM\.?\s*E\.?\b', 'M.E', text, flags=re.IGNORECASE)
        text = re.sub(r'\bB\.?\s*Sc\.?\b', 'B.Sc', text, flags=re.IGNORECASE)
        text = re.sub(r'\bM\.?\s*Sc\.?\b', 'M.Sc', text, flags=re.IGNORECASE)
        text = re.sub(r'\bB\.?\s*Com\.?\b', 'B.Com', text, flags=re.IGNORECASE)
        text = re.sub(r'\bM\.?\s*Com\.?\b', 'M.Com', text, flags=re.IGNORECASE)
        text = re.sub(r'\bB\.?\s*BA\.?\b', 'BBA', text, flags=re.IGNORECASE)
        text = re.sub(r'\bM\.?\s*BA\.?\b', 'MBA', text, flags=re.IGNORECASE)
        text = re.sub(r'\bB\.?\s*CA\.?\b', 'BCA', text, flags=re.IGNORECASE)
        text = re.sub(r'\bM\.?\s*CA\.?\b', 'MCA', text, flags=re.IGNORECASE)
        
        # Fix common Indian job title abbreviations
        text = re.sub(r'\bS\.?\s*E\.?\b', 'Software Engineer', text, flags=re.IGNORECASE)
        text = re.sub(r'\bS\.?\s*D\.?\b', 'Software Developer', text, flags=re.IGNORECASE)
        text = re.sub(r'\bT\.?\s*L\.?\b', 'Team Lead', text, flags=re.IGNORECASE)
        text = re.sub(r'\bP\.?\s*M\.?\b', 'Project Manager', text, flags=re.IGNORECASE)
        
        # Normalize whitespace for better spaCy tokenization (preserve line breaks)
        text = re.sub(r'[ \t]+', ' ', text)  # Normalize spaces and tabs (but not newlines)
        text = re.sub(r'\n\s*\n', '\n\n', text)  # Clean up multiple newlines
        
        # Clean up excessive punctuation that can confuse spaCy
        text = re.sub(r'\.{3,}', '...', text)
        text = re.sub(r'!{2,}', '!', text)
        text = re.sub(r'\?{2,}', '?', text)
        
        return text.strip()
    
    def _validate_for_spacy(self, text: str) -> bool:
        """Validate that extracted text is suitable for spaCy processing with Indian CV awareness"""
        if not text or len(text.strip()) < 30:
            return False
        
        text_lower = text.lower()
        
        # Check for resume-specific content that spaCy can process
        resume_indicators = [
            # General resume terms
            'education', 'experience', 'skills', 'objective', 'summary',
            'university', 'college', 'work', 'job', 'position', 'company',
            'contact', 'email', 'phone', 'address', 'name', 'date', 'year',
            'project', 'certification', 'language', 'technology', 'software',
            'programming', 'development', 'management', 'analysis', 'design',
            
            # Indian-specific terms
            'b.tech', 'm.tech', 'b.e', 'm.e', 'b.sc', 'm.sc', 'b.com', 'm.com', 'bba', 'mba', 'bca', 'mca',
            'software engineer', 'developer', 'team lead', 'project manager',
            'bangalore', 'mumbai', 'delhi', 'hyderabad', 'chennai', 'pune', 'kolkata',
            'gurgaon', 'noida', 'ahmedabad', 'indore', 'jaipur', 'lucknow',
            'tcs', 'infosys', 'wipro', 'hcl', 'tech mahindra', 'cognizant',
            'iit', 'nit', 'bits', 'vit', 'manipal', 'amity', 'symbiosis',
            'java', 'python', 'javascript', 'react', 'angular', 'node.js',
            'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins', 'git'
        ]
        
        indicator_count = sum(1 for indicator in resume_indicators if indicator in text_lower)
        
        # Text should have at least some resume-like content
        if indicator_count >= 2:  # Increased threshold for better validation
            return True
        
        # Or be substantial enough for general NLP processing
        if len(text.strip()) > 200:
            return True
        
        return False
    
    def get_text_preview(self, text: str, max_lines: int = 20) -> str:
        """Get a preview of extracted text for debugging"""
        if not text:
            return "No text extracted"
        
        lines = text.split('\n')
        preview_lines = lines[:max_lines]
        
        preview = '\n'.join(preview_lines)
        if len(lines) > max_lines:
            preview += f"\n... (showing {max_lines} of {len(lines)} lines)"
        
        return preview