"""Small heading vocabulary; matches whole headings, never substrings."""

import re

from .models import SectionType

ALIASES = {
    SectionType.SUMMARY: ("summary", "profile", "professional summary", "about me", "objective", "career objective",
                          "professional profile", "profile summary", "career summary"),
    SectionType.SKILLS: ("skills", "technical skills", "core skills", "technologies", "technical expertise",
                         "key skills", "core competencies", "technical proficiency", "areas of expertise",
                         "tools and technologies", "skills & tools", "tech stack"),
    SectionType.EXPERIENCE: ("experience", "work experience", "professional experience", "employment history",
                             "career history", "work history", "professional background", "employment",
                             "employment experience", "internships"),
    SectionType.PROJECTS: ("projects", "selected projects", "personal projects", "key projects", "academic projects",
                           "project experience", "project details"),
    SectionType.EDUCATION: ("education", "academic background", "educational qualifications",
                            "academic qualifications", "educational background", "education and training",
                            "education & training"),
    SectionType.CERTIFICATIONS: ("certifications", "certificates", "certification", "licenses and certifications",
                                 "courses", "training", "courses & certifications", "training and certifications"),
    SectionType.AWARDS: ("awards", "award", "honors", "achievements", "achievement", "achivement",
                         "awards and achievements", "awards & achievements", "accomplishments"),
    SectionType.LANGUAGES: ("languages", "spoken languages", "languages known", "language skills"),
    SectionType.INTERESTS: ("interests", "hobbies", "hobbies and interests", "hobbies & interests"),
    SectionType.CONTACT: ("contact", "contact information", "contact details"),
    SectionType.OTHER: ("additional information", "other information", "declaration", "references",
                        "personal details", "personal information", "strengths"),
}


def heading_type(text):
    normalized = re.sub(r"^\s*\d{1,2}[.)]\s*", "", text)
    normalized = " ".join(normalized.strip().rstrip(":").lower().split())
    for section, aliases in ALIASES.items():
        if normalized in aliases:
            return section
    return SectionType.UNKNOWN
