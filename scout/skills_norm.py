"""Merge spelling variants of the same skill ("Postgres" == "PostgreSQL").

The LLM is told to use canonical spelling, but models are not consistent
across batches, so we also normalise deterministically here. Deterministic
merging matters because skill counts feed a number in the brief.
"""
import re

# Lower-case variant -> canonical display name. Extend as new variants show up.
ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "psql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "java script": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js",
    "react": "React", "reactjs": "React", "react.js": "React",
    "vue": "Vue.js", "vuejs": "Vue.js", "vue.js": "Vue.js",
    "powerbi": "Power BI", "power bi": "Power BI", "microsoft power bi": "Power BI",
    "ms excel": "Excel", "microsoft excel": "Excel", "excel": "Excel", "advanced excel": "Excel",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "sklearn": "scikit-learn", "scikit learn": "scikit-learn", "scikit-learn": "scikit-learn",
    "tf": "TensorFlow", "tensorflow": "TensorFlow",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    "gcp": "Google Cloud", "google cloud platform": "Google Cloud", "google cloud": "Google Cloud",
    "aws": "AWS", "amazon web services": "AWS",
    "azure": "Azure", "microsoft azure": "Azure",
    "mssql": "SQL Server", "ms sql": "SQL Server", "sql server": "SQL Server",
    "microsoft sql server": "SQL Server",
    "mysql": "MySQL", "my sql": "MySQL",
    "mongo": "MongoDB", "mongodb": "MongoDB",
    "golang": "Go", "c sharp": "C#", "c#": "C#", "c++": "C++", "cpp": "C++",
    "py": "Python", "python": "Python", "python3": "Python",
    "sql": "SQL", "tableau": "Tableau", "looker": "Looker", "dbt": "dbt",
    "ci/cd": "CI/CD", "cicd": "CI/CD", "ci cd": "CI/CD",
}


def _squash(text: str) -> str:
    """Lower-case and drop everything but letters/digits/+/# so 'Power-BI' == 'power bi'."""
    return re.sub(r"[^a-z0-9+#]", "", text.lower())


_SQUASHED_ALIASES = {_squash(k): v for k, v in ALIASES.items()}


def canonical(skill: str) -> str | None:
    """Return the canonical name for one skill string, or None if it is junk."""
    cleaned = re.sub(r"\s+", " ", skill.strip().strip(".,;:()"))
    if len(cleaned) < 2 or len(cleaned) > 40:
        return None
    key = _squash(cleaned)
    if key in _SQUASHED_ALIASES:
        return _SQUASHED_ALIASES[key]
    # Keep the model's casing if it has any capitals ("Apache Spark"); otherwise tidy it.
    if cleaned == cleaned.lower():
        return cleaned.upper() if len(cleaned) <= 3 else cleaned.title()
    return cleaned


def canonical_set(skills: list[str]) -> set[str]:
    """Canonical skills for ONE posting. A set, so each skill counts once per posting."""
    names = (canonical(s) for s in skills)
    return {n for n in names if n}
