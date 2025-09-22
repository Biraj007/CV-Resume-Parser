from pydantic import BaseModel, EmailStr
from typing import List, Optional, Dict, Any

class Experience(BaseModel):
    company: Optional[str] = None
    position: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    description: Optional[str] = None
    achievements: Optional[List[str]] = []
    # spaCy-specific fields
    confidence: Optional[float] = None
    extraction_method: str = "spacy_ner"

class Education(BaseModel):
    institution: Optional[str] = None
    degree: Optional[str] = None
    field: Optional[str] = None
    graduation_date: Optional[str] = None
    gpa: Optional[str] = None
    # spaCy-specific fields
    confidence: Optional[float] = None
    extraction_method: str = "spacy_ner"

class Certification(BaseModel):
    name: Optional[str] = None
    issuer: Optional[str] = None
    date: Optional[str] = None
    expiry: Optional[str] = None
    # spaCy-specific fields
    confidence: Optional[float] = None
    extraction_method: str = "spacy_ner"

class Project(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    technologies: Optional[List[str]] = []
    url: Optional[str] = None
    # spaCy-specific fields
    confidence: Optional[float] = None
    extraction_method: str = "spacy_pattern"

class SpacyMetadata(BaseModel):
    """spaCy-specific parsing metadata"""
    model_used: str = "en_core_web_sm"
    entities_found: Dict[str, int] = {}  # entity_type: count
    sections_detected: List[str] = []
    confidence_threshold: float = 0.5
    processing_time_ms: Optional[float] = None
    text_preprocessing_applied: List[str] = []

class ParsingMetadata(BaseModel):
    text_length: int = 0
    parsing_method: str = "spacy_nlp"
    extraction_quality: str = "nlp_optimized"
    skills_method: str = "spacy_ner_pattern"
    other_fields_method: str = "spacy_ner"
    spacy_metadata: Optional[SpacyMetadata] = None

class ResumeData(BaseModel):
    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None
    skills: List[str] = []
    experience: List[Experience] = []
    education: List[Education] = []
    summary: Optional[str] = None
    certifications: List[Certification] = []
    languages: List[str] = []
    projects: List[Project] = []
    confidence_score: float = 0.0
    parsing_metadata: Optional[ParsingMetadata] = None