import json
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Pemetaan deterministik tingkat kesulitan ke tambahan jam belajar dan indeks biaya (0/40/60).
DIFFICULTY_OFFSET_HOURS: Dict[str, int] = {
    "Beginner": 0,
    "Conversant": 1,
    "Intermediate": 3,
    "Advanced": 5,
}

DIFFICULTY_COST: Dict[str, Tuple[str, int]] = {
    "Beginner": ("Gratis (Audit)", 0),
    "Conversant": ("Gratis (Audit)", 0),
    "Intermediate": ("Sertifikat Menengah", 40),
    "Advanced": ("Spesialisasi Lanjutan", 60),
}


# Daftar 31 keahlian kanonik beserta prasyaratnya yang membentuk struktur graf DAG.
SKILL_DEFINITIONS: List[Dict] = [
    {
        "id": "python_basics",
        "name": "Python Programming",
        "category": "Foundations",
        "description": "Python syntax, variables, control flow, functions, data structures, scripting, and automation.",
        "keywords": ["python", "programming for everybody", "python basics", "scripting"],
        "prerequisites": [],
    },
    {
        "id": "sql_basics",
        "name": "SQL Queries",
        "category": "Foundations",
        "description": "Structured Query Language, SELECT queries, joins, aggregations, filtering, and querying tables.",
        "keywords": ["sql", "select (sql)", "structured query language", "single-table sql"],
        "prerequisites": [],
    },
    {
        "id": "statistics_probability",
        "name": "Statistics & Probability",
        "category": "Foundations",
        "description": "Descriptive statistics, probability distributions, bayes theorem, hypothesis testing, variance, and sampling.",
        "keywords": ["statistics", "probability", "statistical", "hypothesis testing", "bayes"],
        "prerequisites": [],
    },
    {
        "id": "linear_algebra",
        "name": "Linear Algebra & Matrix Math",
        "category": "Foundations",
        "description": "Vectors, matrices, eigenvalues, vector spaces, linear transformations, and matrix calculus.",
        "keywords": ["linear algebra", "matrix", "eigenvalues", "vectors", "mathematics for machine learning"],
        "prerequisites": [],
    },
    {
        "id": "linux_fundamentals",
        "name": "Linux & Command Line",
        "category": "Foundations",
        "description": "Linux shell, bash scripting, file permissions, unix commands, system administration, and OS basics.",
        "keywords": ["linux", "bash", "unix", "shell", "command line", "operating system"],
        "prerequisites": [],
    },
    {
        "id": "networking_basics",
        "name": "Computer Networking",
        "category": "Foundations",
        "description": "TCP/IP, OSI model, DNS, HTTP, routing, switching, packets, and network protocols.",
        "keywords": ["computer networking", "tcp/ip", "networking", "network protocols", "routing"],
        "prerequisites": [],
    },
    {
        "id": "spreadsheet_excel",
        "name": "Spreadsheets & Excel Modeling",
        "category": "Foundations",
        "description": "Microsoft Excel formulas, pivot tables, lookup functions, spreadsheet modeling, and business reporting.",
        "keywords": ["excel", "spreadsheet", "pivot table", "spreadsheets"],
        "prerequisites": [],
    },
    {
        "id": "data_wrangling_pandas",
        "name": "Data Wrangling with Pandas",
        "category": "Data & Analytics",
        "description": "Data cleaning, dataframe manipulation, pandas, numpy arrays, missing value handling, and transformation.",
        "keywords": ["pandas", "numpy", "data manipulation", "data wrangling", "data cleaning"],
        "prerequisites": ["python_basics"],
    },
    {
        "id": "relational_databases",
        "name": "Relational Database Design",
        "category": "Data & Analytics",
        "description": "Database modeling, normalization, entity relationship diagrams, indexing, PostgreSQL, and MySQL.",
        "keywords": ["relational database", "database design", "postgresql", "mysql", "database management"],
        "prerequisites": ["sql_basics"],
    },
    {
        "id": "data_visualization",
        "name": "Data Visualization",
        "category": "Data & Analytics",
        "description": "Visualizing data with charts, matplotlib, seaborn, visual perception, storytelling with graphs.",
        "keywords": ["data visualization", "matplotlib", "seaborn", "ggplot", "plotting"],
        "prerequisites": ["statistics_probability"],
    },
    {
        "id": "bi_dashboards",
        "name": "BI Dashboards (Tableau / Power BI)",
        "category": "Data & Analytics",
        "description": "Interactive business intelligence dashboards, KPI reporting, Tableau, Power BI, and executive analytics.",
        "keywords": ["tableau", "power bi", "business intelligence", "dashboard"],
        "prerequisites": ["sql_basics", "data_visualization"],
    },
    {
        "id": "exploratory_data_analysis",
        "name": "Exploratory Data Analysis",
        "category": "Data & Analytics",
        "description": "Exploratory data analysis, correlation analysis, outlier detection, feature summaries, and insight discovery.",
        "keywords": ["exploratory data analysis", "data analysis", "eda", "descriptive analytics"],
        "prerequisites": ["data_wrangling_pandas", "statistics_probability"],
    },
    {
        "id": "ab_testing_inference",
        "name": "A/B Testing & Statistical Inference",
        "category": "Data & Analytics",
        "description": "Experimental design, A/B testing, confidence intervals, p-values, causal inference, and regression analysis.",
        "keywords": ["statistical inference", "a/b testing", "experimental design", "regression analysis", "bayesian statistics"],
        "prerequisites": ["statistics_probability"],
    },
    {
        "id": "algorithms_data_structures",
        "name": "Algorithms & Data Structures",
        "category": "Machine Learning & AI",
        "description": "Trees, graphs, hash tables, dynamic programming, sorting, searching, and algorithmic complexity.",
        "keywords": ["data structures", "algorithms", "graph algorithms", "dynamic programming", "shortest path"],
        "prerequisites": ["python_basics"],
    },
    {
        "id": "supervised_ml",
        "name": "Supervised Machine Learning",
        "category": "Machine Learning & AI",
        "description": "Regression, classification, decision trees, random forests, SVM, scikit-learn, cross-validation.",
        "keywords": ["machine learning", "supervised", "classification", "regression", "scikit-learn", "decision tree"],
        "prerequisites": ["data_wrangling_pandas", "statistics_probability"],
    },
    {
        "id": "unsupervised_ml",
        "name": "Unsupervised Learning & Clustering",
        "category": "Machine Learning & AI",
        "description": "Clustering, k-means, dimensionality reduction, PCA, anomaly detection, and customer segmentation.",
        "keywords": ["unsupervised", "clustering", "k-means", "principal component", "dimensionality reduction"],
        "prerequisites": ["supervised_ml", "linear_algebra"],
    },
    {
        "id": "neural_networks_dl",
        "name": "Neural Networks & Deep Learning",
        "category": "Machine Learning & AI",
        "description": "Artificial neural networks, backpropagation, TensorFlow, PyTorch, optimization, and regularization.",
        "keywords": ["deep learning", "neural networks", "tensorflow", "pytorch", "backpropagation"],
        "prerequisites": ["supervised_ml", "linear_algebra"],
    },
    {
        "id": "nlp_text_mining",
        "name": "Natural Language Processing",
        "category": "Machine Learning & AI",
        "description": "Text processing, tokenization, sentiment analysis, sequence models, embeddings, and language modeling.",
        "keywords": ["natural language processing", "nlp", "text mining", "sentiment analysis", "sequence models"],
        "prerequisites": ["supervised_ml", "neural_networks_dl"],
    },
    {
        "id": "computer_vision",
        "name": "Computer Vision & CNN",
        "category": "Machine Learning & AI",
        "description": "Convolutional neural networks, image classification, object detection, OpenCV, and visual recognition.",
        "keywords": ["computer vision", "convolutional neural", "image classification", "object detection", "cnn"],
        "prerequisites": ["neural_networks_dl"],
    },
    {
        "id": "mlops_deployment",
        "name": "MLOps & Model Deployment",
        "category": "Machine Learning & AI",
        "description": "Deploying machine learning models to production, model serving, pipelines, monitoring, and CI/CD.",
        "keywords": ["mlops", "model deployment", "tensorflow serving", "ai in production", "production machine learning", "machine learning engineering"],
        "prerequisites": ["supervised_ml", "cloud_fundamentals"],
    },
    {
        "id": "cloud_fundamentals",
        "name": "Cloud Computing Foundations",
        "category": "Data Engineering & Cloud",
        "description": "Cloud architecture, IaaS, PaaS, virtualization, cloud storage, compute instances, and IAM.",
        "keywords": ["cloud computing", "cloud architecture", "google cloud", "cloud infrastructure", "cloud storage"],
        "prerequisites": ["linux_fundamentals"],
    },
    {
        "id": "aws_cloud_services",
        "name": "AWS Cloud Engineering",
        "category": "Data Engineering & Cloud",
        "description": "Amazon Web Services, EC2, S3, Lambda, RDS, IAM, and serverless cloud workflows.",
        "keywords": ["aws", "amazon web services", "aws fundamentals", "aws cloud"],
        "prerequisites": ["cloud_fundamentals", "networking_basics"],
    },
    {
        "id": "data_warehousing_etl",
        "name": "Data Warehousing & ETL",
        "category": "Data Engineering & Cloud",
        "description": "ETL pipelines, data warehousing, dimensional modeling, Snowflake, BigQuery, and batch ingestion.",
        "keywords": ["data warehouse", "data warehouses", "data engineering", "etl", "bigquery", "data pipelines"],
        "prerequisites": ["relational_databases", "python_basics"],
    },
    {
        "id": "big_data_spark",
        "name": "Big Data Processing (Spark)",
        "category": "Data Engineering & Cloud",
        "description": "Distributed data processing, Apache Spark, PySpark, Hadoop, MapReduce, and scalable analytics.",
        "keywords": ["apache spark", "spark", "hadoop", "big data", "pyspark"],
        "prerequisites": ["data_warehousing_etl", "data_wrangling_pandas"],
    },
    {
        "id": "containers_kubernetes",
        "name": "Containers & Kubernetes",
        "category": "Data Engineering & Cloud",
        "description": "Docker containers, Kubernetes orchestration, microservices, pods, and container registries.",
        "keywords": ["docker", "kubernetes", "containerization", "microservices"],
        "prerequisites": ["linux_fundamentals", "cloud_fundamentals"],
    },
    {
        "id": "security_fundamentals",
        "name": "Cybersecurity Fundamentals",
        "category": "Cyber Security",
        "description": "CIA triad, threat landscape, access control, authentication, vulnerabilities, and security hygiene.",
        "keywords": ["cybersecurity", "information security", "security fundamentals", "cyber security", "it security"],
        "prerequisites": ["networking_basics"],
    },
    {
        "id": "cryptography_basics",
        "name": "Applied Cryptography",
        "category": "Cyber Security",
        "description": "Symmetric and asymmetric encryption, hashing, PKI, digital signatures, TLS, and cryptographic protocols.",
        "keywords": ["cryptography", "symmetric cryptography", "public key", "encryption"],
        "prerequisites": ["security_fundamentals"],
    },
    {
        "id": "network_security",
        "name": "Network Security & Firewalls",
        "category": "Cyber Security",
        "description": "Firewalls, VPNs, intrusion detection systems, packet inspection, wireless security, and defense in depth.",
        "keywords": ["network security", "firewall", "intrusion detection", "cyber threat", "defense against the digital"],
        "prerequisites": ["networking_basics", "security_fundamentals"],
    },
    {
        "id": "risk_compliance",
        "name": "Security Risk & Compliance",
        "category": "Cyber Security",
        "description": "Risk assessment, governance, NIST, ISO 27001, security auditing, policy management, and compliance.",
        "keywords": ["security risk", "cybersecurity", "security management", "business of cybersecurity", "security governance"],
        "prerequisites": ["security_fundamentals"],
    },
    {
        "id": "incident_response_siem",
        "name": "Incident Response & Threat Hunting",
        "category": "Cyber Security",
        "description": "Security operations center, SIEM monitoring, digital forensics, malware analysis, and incident handling.",
        "keywords": ["incident response", "cyber threat intelligence", "digital forensics", "security operations", "monitoring, and analyzing"],
        "prerequisites": ["network_security", "linux_fundamentals"],
    },
    {
        "id": "cloud_security",
        "name": "Cloud Security Architecture",
        "category": "Cyber Security",
        "description": "Securing cloud workloads, IAM policies, cloud posture management, key management, and zero trust.",
        "keywords": ["cloud security", "security in google cloud", "addressing security risk", "securing cloud"],
        "prerequisites": ["security_fundamentals", "cloud_fundamentals"],
    },
]


# Definisi 5 target profesi beserta kompetensi inti yang dicocokkan dengan data lowongan kerja.
ROLE_DEFINITIONS: List[Dict] = [
    {
        "id": "data_analyst",
        "name": "Data Analyst",
        "source_category": "data analyst",
        "description": (
            "Analyze business datasets using SQL, Excel spreadsheets, Python pandas, statistical summaries, "
            "exploratory data analysis, and interactive BI dashboards in Tableau or Power BI."
        ),
        "target_skills": [
            "spreadsheet_excel",
            "sql_basics",
            "relational_databases",
            "statistics_probability",
            "python_basics",
            "data_wrangling_pandas",
            "data_visualization",
            "bi_dashboards",
            "exploratory_data_analysis",
        ],
    },
    {
        "id": "data_scientist",
        "name": "Data Scientist",
        "source_category": "data science",
        "description": (
            "Build predictive models and statistical experiments using Python, SQL, statistics, linear algebra, "
            "data wrangling, A/B testing, supervised and unsupervised machine learning, and visualization."
        ),
        "target_skills": [
            "python_basics",
            "sql_basics",
            "statistics_probability",
            "linear_algebra",
            "data_wrangling_pandas",
            "exploratory_data_analysis",
            "ab_testing_inference",
            "supervised_ml",
            "unsupervised_ml",
            "data_visualization",
        ],
    },
    {
        "id": "ml_ai_engineer",
        "name": "Machine Learning & AI Engineer",
        "source_category": "data science",
        "description": (
            "Design, train, and deploy neural networks, deep learning, NLP, computer vision, and supervised ML "
            "systems into cloud production environments with solid algorithms and linear algebra."
        ),
        "target_skills": [
            "python_basics",
            "algorithms_data_structures",
            "statistics_probability",
            "linear_algebra",
            "data_wrangling_pandas",
            "supervised_ml",
            "neural_networks_dl",
            "nlp_text_mining",
            "computer_vision",
            "mlops_deployment",
        ],
    },
    {
        "id": "data_cloud_engineer",
        "name": "Data & Cloud Engineer",
        "source_category": "data science",
        "description": (
            "Architect scalable ETL data pipelines, relational databases, data warehouses, Apache Spark jobs, "
            "AWS cloud infrastructure, Linux servers, and Docker/Kubernetes containers."
        ),
        "target_skills": [
            "python_basics",
            "sql_basics",
            "linux_fundamentals",
            "networking_basics",
            "relational_databases",
            "cloud_fundamentals",
            "aws_cloud_services",
            "data_warehousing_etl",
            "big_data_spark",
            "containers_kubernetes",
        ],
    },
    {
        "id": "cyber_security_analyst",
        "name": "Cyber Security Analyst",
        "source_category": "cyber security",
        "description": (
            "Protect networks, cloud workloads, and enterprise systems via security risk management, cryptography, "
            "firewalls, Linux administration, SIEM incident response, and compliance auditing."
        ),
        "target_skills": [
            "linux_fundamentals",
            "networking_basics",
            "security_fundamentals",
            "cryptography_basics",
            "network_security",
            "risk_compliance",
            "incident_response_siem",
            "cloud_fundamentals",
            "cloud_security",
        ],
    },
]


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return cleaned[:48]


# Menghitung estimasi jam belajar dari panjang deskripsi silabus asli dan tingkat kesulitan.
def _estimate_hours(difficulty: str, description: str) -> int:
    offset = DIFFICULTY_OFFSET_HOURS[difficulty]
    word_count = len(str(description).split())
    scope_hours = min(26, math.floor(word_count / 10))
    return 6 + scope_hours + offset


# Memastikan graf prasyarat skill bebas siklus menggunakan NetworkX sebelum dipakai mencari jalur.
def _verify_skill_dag(skills: List[Dict]) -> None:
    graph = nx.DiGraph()
    skill_ids = {s["id"] for s in skills}
    for s in skills:
        graph.add_node(s["id"])
        for pre in s["prerequisites"]:
            if pre not in skill_ids:
                raise ValueError(f"Unknown prerequisite {pre} for skill {s['id']}")
            graph.add_edge(pre, s["id"])
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("Skill prerequisite graph contains a cycle.")


def _compute_role_corpora(jobs_df: pd.DataFrame) -> Dict[str, str]:
    corpora: Dict[str, str] = {}
    for role in ROLE_DEFINITIONS:
        cat = role["source_category"]
        matched = jobs_df[jobs_df["Search"] == cat]
        if role["id"] == "ml_ai_engineer":
            mask = matched["Description"].fillna("").str.lower().str.contains(
                "deep learning|neural|tensorflow|pytorch|nlp|computer vision|mlops"
            )
            sub = matched[mask]
            if len(sub) >= 5:
                matched = sub
        elif role["id"] == "data_cloud_engineer":
            mask = jobs_df["Description"].fillna("").str.lower().str.contains(
                "spark|etl|warehouse|aws|cloud|kubernetes|docker|pipeline"
            )
            sub = jobs_df[mask]
            if len(sub) >= 5:
                matched = sub
        text = " ".join(matched["Description"].fillna("").tolist()) + " " + role["description"]
        corpora[role["id"]] = text
    return corpora


# Pipeline utama: membersihkan CSV Kaggle, menghitung TF-IDF Scikit-learn, dan menyimpan 3 JSON ke data/processed/.
def build_knowledge_base(raw_dir: Path, out_dir: Path, max_courses_per_skill: int = 6) -> Dict:
    _verify_skill_dag(SKILL_DEFINITIONS)

    courses_df = pd.read_csv(raw_dir / "coursera_courses.csv")
    jobs_df = pd.read_csv(raw_dir / "data_science_jobs.csv")

    courses_df = courses_df[courses_df["Difficulty Level"].isin(DIFFICULTY_OFFSET_HOURS.keys())].copy()
    courses_df["rating_num"] = pd.to_numeric(courses_df["Course Rating"], errors="coerce")
    courses_df = courses_df[courses_df["rating_num"] >= 4.0].copy()
    courses_df = courses_df[~courses_df["Course Name"].fillna("").str.contains(r"\?", regex=True)].copy()
    courses_df = courses_df.drop_duplicates(subset=["Course Name"]).reset_index(drop=True)

    courses_df["combined_text"] = (
        courses_df["Course Name"].fillna("")
        + " "
        + courses_df["Skills"].fillna("")
        + " "
        + courses_df["Course Description"].fillna("")
    ).str.lower()

    skill_docs = [
        f"{s['name']} {s['description']} {' '.join(s['keywords'])}" for s in SKILL_DEFINITIONS
    ]
    role_corpora = _compute_role_corpora(jobs_df)
    role_ids = [r["id"] for r in ROLE_DEFINITIONS]
    role_docs = [role_corpora[rid] for rid in role_ids]

    vectorizer = TfidfVectorizer(stop_words="english", max_features=6000, ngram_range=(1, 2))
    all_texts = courses_df["combined_text"].tolist() + skill_docs + role_docs
    tfidf_matrix = vectorizer.fit_transform(all_texts)

    n_courses = len(courses_df)
    n_skills = len(SKILL_DEFINITIONS)
    course_vecs = tfidf_matrix[:n_courses]
    skill_vecs = tfidf_matrix[n_courses : n_courses + n_skills]
    role_vecs = tfidf_matrix[n_courses + n_skills :]

    course_skill_sim = cosine_similarity(course_vecs, skill_vecs)
    course_role_sim = cosine_similarity(course_vecs, role_vecs)
    skill_role_sim = cosine_similarity(skill_vecs, role_vecs)

    skill_map = {s["id"]: s for s in SKILL_DEFINITIONS}
    selected_courses: Dict[str, Dict] = {}

    # Match real courses per skill using both keyword evidence and TF-IDF similarity so irrelevant courses are excluded.
    for s_idx, skill in enumerate(SKILL_DEFINITIONS):
        kw_pattern = "|".join(re.escape(k) for k in skill["keywords"])
        title_skills_text = (
            courses_df["Course Name"].fillna("") + " " + courses_df["Skills"].fillna("")
        ).str.lower()
        has_kw = title_skills_text.str.contains(kw_pattern, regex=True)

        candidates = []
        for c_idx in np.where(has_kw)[0]:
            sim = float(course_skill_sim[c_idx, s_idx])
            rating = float(courses_df.loc[c_idx, "rating_num"])
            score = sim * 0.7 + (rating / 5.0) * 0.3
            candidates.append((score, c_idx, sim))

        # Fall back to pure TF-IDF similarity only if keyword hits are sparse.
        if len(candidates) < 3:
            top_sim_indices = np.argsort(course_skill_sim[:, s_idx])[::-1][:15]
            existing_idx = {item[1] for item in candidates}
            for c_idx in top_sim_indices:
                if c_idx not in existing_idx and course_skill_sim[c_idx, s_idx] >= 0.08:
                    rating = float(courses_df.loc[c_idx, "rating_num"])
                    score = float(course_skill_sim[c_idx, s_idx]) * 0.7 + (rating / 5.0) * 0.3
                    candidates.append((score, int(c_idx), float(course_skill_sim[c_idx, s_idx])))

        candidates.sort(key=lambda x: -x[0])

        picked_difficulties = set()
        chosen_for_skill = []
        # Prioritize diversity across difficulty levels so the search space contains genuine cost vs time trade-offs.
        for score, c_idx, sim in candidates:
            diff = courses_df.loc[c_idx, "Difficulty Level"]
            if diff not in picked_difficulties:
                chosen_for_skill.append((c_idx, sim))
                picked_difficulties.add(diff)
            if len(chosen_for_skill) >= max_courses_per_skill:
                break

        for score, c_idx, sim in candidates:
            if len(chosen_for_skill) >= max_courses_per_skill:
                break
            if all(existing_idx != c_idx for existing_idx, _ in chosen_for_skill):
                chosen_for_skill.append((c_idx, sim))

        for c_idx, _ in chosen_for_skill:
            row = courses_df.loc[c_idx]
            course_name = str(row["Course Name"]).strip()
            cid = f"crs_{c_idx}_{_slugify(course_name)[:24]}"
            if cid not in selected_courses:
                diff = str(row["Difficulty Level"]).strip()
                tier_label, cost_idx = DIFFICULTY_COST[diff]
                est_hours = _estimate_hours(diff, row["Course Description"])
                rel_dict = {
                    role_ids[r_i]: round(float(course_role_sim[c_idx, r_i]), 4)
                    for r_i in range(len(role_ids))
                }
                selected_courses[cid] = {
                    "id": cid,
                    "name": course_name,
                    "university": str(row["University"]).strip(),
                    "difficulty": diff,
                    "rating": round(float(row["rating_num"]), 2),
                    "url": str(row["Course URL"]).strip(),
                    "description": str(row["Course Description"]).strip()[:420],
                    "add_skills": [skill["id"]],
                    "pre_skills": list(skill["prerequisites"]),
                    "estimated_hours": est_hours,
                    "access_tier": tier_label,
                    "cost_index": cost_idx,
                    "role_relevance": rel_dict,
                }
            else:
                if skill["id"] not in selected_courses[cid]["add_skills"]:
                    selected_courses[cid]["add_skills"].append(skill["id"])

    # Also allow selected courses that clearly span a second canonical skill to carry both skills.
    course_idx_by_id = {}
    for s_idx, skill in enumerate(SKILL_DEFINITIONS):
        kw_pattern = "|".join(re.escape(k) for k in skill["keywords"])
        title_skills_text = (
            courses_df["Course Name"].fillna("") + " " + courses_df["Skills"].fillna("")
        ).str.lower()
        has_kw = title_skills_text.str.contains(kw_pattern, regex=True)
        for cid, cdata in selected_courses.items():
            if len(cdata["add_skills"]) >= 2 or skill["id"] in cdata["add_skills"]:
                continue
            row_idx = int(cid.split("_")[1])
            if bool(has_kw.iloc[row_idx]) and float(course_skill_sim[row_idx, s_idx]) >= 0.14:
                cdata["add_skills"].append(skill["id"])

    # Compute course prerequisites as the union of prerequisites for all skills taught, excluding skills taught by the course itself.
    for cid, cdata in selected_courses.items():
        add_set = set(cdata["add_skills"])
        pre_set = set()
        for sid in cdata["add_skills"]:
            pre_set.update(skill_map[sid]["prerequisites"])
        cdata["pre_skills"] = sorted(pre_set - add_set)

    # Also record secondary skills when a multi-skill course strongly matches additional canonical skills.
    course_list = list(selected_courses.values())
    course_list.sort(key=lambda c: (c["category"] if "category" in c else "", c["id"]))

    roles_output = []
    for r_i, role in enumerate(ROLE_DEFINITIONS):
        cat_count = int((jobs_df["Search"] == role["source_category"]).sum())
        weights = {}
        raw_sims = []
        for sid in role["target_skills"]:
            s_idx = next(i for i, s in enumerate(SKILL_DEFINITIONS) if s["id"] == sid)
            raw_sims.append((sid, float(skill_role_sim[s_idx, r_i])))
        max_sim = max((val for _, val in raw_sims), default=1.0) or 1.0
        for sid, val in raw_sims:
            weights[sid] = round(0.4 + 0.6 * (val / max_sim), 4)
        roles_output.append(
            {
                "id": role["id"],
                "name": role["name"],
                "source_category": role["source_category"],
                "job_count": cat_count,
                "description": role["description"],
                "target_skills": role["target_skills"],
                "skill_weights": weights,
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "skills_taxonomy.json", "w", encoding="utf-8") as f:
        json.dump(SKILL_DEFINITIONS, f, indent=2, ensure_ascii=False)
    with open(out_dir / "courses_catalog.json", "w", encoding="utf-8") as f:
        json.dump(course_list, f, indent=2, ensure_ascii=False)
    with open(out_dir / "role_targets.json", "w", encoding="utf-8") as f:
        json.dump(roles_output, f, indent=2, ensure_ascii=False)

    return {
        "raw_courses_total": int(len(pd.read_csv(raw_dir / "coursera_courses.csv"))),
        "filtered_courses_pool": int(n_courses),
        "raw_jobs_total": int(len(jobs_df)),
        "skills_count": len(SKILL_DEFINITIONS),
        "selected_courses_count": len(course_list),
        "roles_count": len(roles_output),
    }


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    summary = build_knowledge_base(base / "data" / "raw", base / "data" / "processed")
    print(json.dumps(summary, indent=2))
