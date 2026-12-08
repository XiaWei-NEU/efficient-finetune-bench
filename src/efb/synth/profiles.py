"""Deterministic generator of fictional job applications.

Every value comes from the lists below, so the profiles are fully owned by this
project and contain no real people or companies. Output rows use the same column
names as efb.prompts.FIELDS, so the training code is unchanged.

    python -m efb.synth.profiles
"""
from __future__ import annotations

import json
import random
from pathlib import Path

ROLE_FAMILIES = {
    "backend": {
        "titles": ["Backend Engineer", "Software Engineer, Backend", "Senior Backend Engineer", "Java Developer"],
        "skills": ["Java", "Spring Boot", "Go", "Python", "PostgreSQL", "Redis", "Kafka", "gRPC",
                   "REST APIs", "Docker", "Kubernetes", "AWS", "microservices", "system design"],
    },
    "data_science": {
        "titles": ["Data Scientist", "Senior Data Scientist", "Product Data Scientist"],
        "skills": ["Python", "R", "SQL", "pandas", "scikit-learn", "A/B testing", "causal inference",
                   "statistics", "Tableau", "forecasting", "experiment design", "XGBoost"],
    },
    "ml_engineering": {
        "titles": ["Machine Learning Engineer", "ML Engineer, LLM Platform", "Applied ML Engineer"],
        "skills": ["Python", "PyTorch", "TensorFlow", "model serving", "feature stores", "MLflow",
                   "Kubeflow", "LLM fine-tuning", "retrieval-augmented generation", "vector databases",
                   "Docker", "GPU optimization"],
    },
    "frontend": {
        "titles": ["Frontend Engineer", "Senior Frontend Engineer", "UI Engineer"],
        "skills": ["TypeScript", "JavaScript", "React", "Next.js", "CSS", "accessibility", "GraphQL",
                   "Jest", "web performance", "design systems", "Vue"],
    },
    "data_engineering": {
        "titles": ["Data Engineer", "Senior Data Engineer", "Analytics Engineer"],
        "skills": ["Python", "SQL", "Spark", "Airflow", "dbt", "Kafka", "Snowflake", "BigQuery",
                   "data modeling", "ETL pipelines", "data quality"],
    },
    "sre": {
        "titles": ["Site Reliability Engineer", "DevOps Engineer", "Platform Engineer"],
        "skills": ["Linux", "Kubernetes", "Terraform", "AWS", "GCP", "Prometheus", "Grafana",
                   "incident response", "CI/CD", "Python", "Go", "observability"],
    },
    "security": {
        "titles": ["Security Engineer", "Application Security Engineer", "Cloud Security Engineer"],
        "skills": ["threat modeling", "penetration testing", "OWASP", "IAM", "Python", "SIEM",
                   "cloud security", "incident response", "cryptography", "secure code review"],
    },
    "mobile": {
        "titles": ["iOS Engineer", "Android Engineer", "Mobile Engineer"],
        "skills": ["Swift", "SwiftUI", "Kotlin", "Jetpack Compose", "React Native", "mobile CI/CD",
                   "app performance", "offline sync", "REST APIs", "unit testing"],
    },
}

COMPANY_PREFIX = ["Bluepeak", "Cedarline", "Ironwood", "Lumen", "Northfield", "Quartzline", "Riverbend",
                  "Silverleaf", "Stonebridge", "Tidewater", "Brightpath", "Crestview", "Driftwood",
                  "Granite", "Harborview", "Kestrel", "Maplecrest", "Oakmont", "Pinewood", "Summitline"]
COMPANY_SUFFIX = ["Systems", "Analytics", "Labs", "Health", "Logistics", "Financial", "Software",
                  "Robotics", "Media", "Energy", "Commerce", "Networks"]

FIRST_NAMES = ["Aisha", "Ben", "Carlos", "Diana", "Elena", "Farid", "Grace", "Hiro", "Ines", "Jamal",
               "Kavya", "Liam", "Mei", "Noah", "Olivia", "Priya", "Quinn", "Rosa", "Samuel", "Tara",
               "Umar", "Valeria", "Wei", "Ximena", "Yusuf", "Zoe"]
LAST_NAMES = ["Adeyemi", "Brooks", "Chen", "Dubois", "Evans", "Fernandez", "Gupta", "Hansen", "Ito",
              "Jensen", "Kim", "Lopez", "Mensah", "Nakamura", "Okafor", "Patel", "Rossi", "Silva",
              "Tanaka", "Ueda", "Volkov", "Walsh", "Yilmaz", "Zhang"]

DEGREES = ["BS in Computer Science", "MS in Computer Science", "BS in Computer Engineering",
           "MS in Data Science", "BS in Mathematics", "BS in Electrical Engineering", "MS in Statistics"]
CERTS = ["AWS Certified Solutions Architect", "Certified Kubernetes Administrator",
         "Google Cloud Professional Data Engineer", "CISSP", None, None, None]


def _years(n: int) -> str:
    return f"{n} year" if n == 1 else f"{n} years"


def _company(rng: random.Random) -> str:
    return f"{rng.choice(COMPANY_PREFIX)} {rng.choice(COMPANY_SUFFIX)}"


def make_profile(rng: random.Random, pid: int) -> dict:
    family = rng.choice(sorted(ROLE_FAMILIES))
    spec = ROLE_FAMILIES[family]
    title = rng.choice(spec["titles"])
    company = _company(rng)

    required = rng.sample(spec["skills"], k=rng.randint(2, 4))
    years_req = rng.choice([2, 3, 4, 5, 7])
    preferred = f"{years_req}+ years of experience; strong {', '.join(required)}"

    # The applicant usually matches most requirements but not all, so tailoring matters.
    has = set(rng.sample(required, k=max(1, len(required) - rng.randint(0, 1))))
    extra = [s for s in spec["skills"] if s not in required]
    has.update(rng.sample(extra, k=rng.randint(2, 4)))
    skills = sorted(has, key=str.lower)

    past_company, current_company = _company(rng), _company(rng)
    while current_company == company:
        current_company = _company(rng)
    past_years, current_years = rng.randint(1, 4), rng.randint(1, 5)
    past_title = rng.choice(spec["titles"])
    cert = rng.choice(CERTS)
    degree = rng.choice(DEGREES)

    return {
        "id": pid,
        "family": family,
        "Job Title": title,
        "Hiring Company": company,
        "Preferred Qualifications": preferred,
        "Applicant Name": f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}",
        "Past Working Experience": f"{past_title} at {past_company} for {_years(past_years)}",
        "Current Working Experience": f"{title.replace('Senior ', '')} at {current_company} for {_years(current_years)}",
        "Skillsets": ", ".join(skills),
        "Qualifications": degree + (f"; {cert}" if cert else ""),
    }


def make_profiles(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    return [make_profile(rng, i) for i in range(n)]


def all_skills() -> set[str]:
    return {s for spec in ROLE_FAMILIES.values() for s in spec["skills"]}


def main():
    from ..config import load_common

    cfg = load_common()
    sc = cfg["synth"]
    out = Path(sc["out_dir"]) / "profiles.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = make_profiles(sc["n_profiles"], sc["seed"])
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} profiles -> {out}")


if __name__ == "__main__":
    main()
