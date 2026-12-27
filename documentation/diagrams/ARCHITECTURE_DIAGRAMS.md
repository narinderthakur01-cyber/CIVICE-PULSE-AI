# CivicPulse AI — System & Architecture Diagrams

All diagrams below reflect the actual implemented codebase.

## 1. System Architecture
```mermaid
flowchart TB
    Citizen["Citizen User"] --> UI["Streamlit Multipage UI"]
    Admin["Municipal Administrator"] --> UI
    UI --> Auth["Argon2id Auth & RBAC (src/authentication/auth.py)"]
    UI --> Inf["Inference Engine (src/inference/predictor.py)"]
    Inf --> ML["Saved Scikit-learn Pipelines (models/*.joblib)"]
    Inf --> NLP["NLTK & TF-IDF Pipeline (src/nlp/text_pipeline.py)"]
    Inf --> Rules["Rule-Based Priority Scorer (src/inference/priority_rules.py)"]
    UI --> Repo["SQLAlchemy Repository (src/database/repository.py)"]
    Repo --> DB[("PostgreSQL / Neon DB")]
    Offline["Offline Training Pipelines (Phases 1-6)"] --> ML
    Offline --> DL["Keras Models (models/*.keras)"]
    Offline --> Eval["300 DPI Plots & JSON Metrics (documentation/evaluation_results/)"]
```

## 2. Data Flow Diagram — Level 0 (Context)
```mermaid
flowchart LR
    C["Citizen"] -->|"Grievance Text & Location"| CP["CivicPulse AI System"]
    CP -->|"Tracking ID, Category & Est. Duration"| C
    A["Municipal Admin"] -->|"Triage Updates & Overrides"| CP
    CP -->|"Analytics, Hotspots & Queues"| A
    NYC["NYC Open Data (erm2-nwe9)"] -->|"Historical 311 Records"| CP
```

## 3. Data Flow Diagram — Level 1
```mermaid
flowchart TD
    Submit["1.0 Complaint Registration"] --> Clean["2.0 Text & Feature Prep"]
    Clean --> Clf["3.0 Category & Duration Inference"]
    Clf --> Store["4.0 PostgreSQL Persistence"]
    Store --> Track["5.0 Citizen Tracking"]
    Store --> Triage["6.0 Admin Triage & Status History"]
    Hist["Historical 311 Parquet"] --> Cluster["7.0 Hotspot Clustering & Anomaly Detection"]
    Cluster --> Dash["8.0 Urban Intelligence Dashboard"]
```

## 4. Entity-Relationship (ER) Diagram
```mermaid
erDiagram
    USERS ||--o{ COMPLAINTS : submits
    DEPARTMENTS ||--o{ COMPLAINTS : handles
    COMPLAINTS ||--o{ COMPLAINT_STATUS_HISTORY : logs
    COMPLAINTS ||--o{ MODEL_PREDICTIONS : records
    USERS {
        int id PK
        string full_name
        string email UK
        string password_hash
        string role
    }
    DEPARTMENTS {
        int id PK
        string code UK
        string name
    }
    COMPLAINTS {
        int id PK
        string tracking_id UK
        int citizen_id FK
        int department_id FK
        string title
        string predicted_category
        float predicted_duration_hours
        string final_priority
        string status
    }
    COMPLAINT_STATUS_HISTORY {
        int id PK
        int complaint_id FK
        string old_status
        string new_status
        datetime changed_at
    }
    MODEL_PREDICTIONS {
        int id PK
        int complaint_id FK
        string model_name
        float confidence
        string extracted_keywords
    }
```

## 5. ML Training Pipeline
```mermaid
flowchart LR
    Raw["NYC 311 Raw CSV (75k)"] --> Clean["Clean & Validate BBox/Timestamps"]
    Clean --> Feat["Registration-Time Features"]
    Feat --> Split["Stratified 80/20 (Clf) | Temporal 80/20 (Reg)"]
    Split --> Fit["Fit ColumnTransformer + TF-IDF on Train Only"]
    Fit --> Tune["3-Fold Stratified CV + RandomizedSearchCV"]
    Tune --> Eval["Held-Out Test Evaluation"]
    Eval --> Save["Joblib & Keras Artifacts"]
```

## 6. Complaint Lifecycle State Diagram
```mermaid
stateDiagram-v2
    [*] --> PENDING : Citizen Submits
    PENDING --> ASSIGNED : Admin Assigns Dept
    ASSIGNED --> IN_PROGRESS : Field Crew Dispatched
    IN_PROGRESS --> RESOLVED : Issue Fixed & Remarks Logged
    PENDING --> REJECTED : Invalid / Duplicate
    ASSIGNED --> REJECTED : Out of Jurisdiction
    RESOLVED --> [*]
    REJECTED --> [*]
```

## 7. Use Case Diagram
```mermaid
flowchart LR
    Citizen(["Citizen"]) --> UC1["Register / Login"]
    Citizen --> UC2["Submit Grievance + View AI Suggestions"]
    Citizen --> UC3["Track Own Complaint Status"]
    Admin(["Municipal Admin"]) --> UC4["Filter & Search All Complaints"]
    Admin --> UC5["Assign Dept / Override Priority / Update Status"]
    Admin --> UC6["Inspect Urban Hotspots & Anomalies"]
    Admin --> UC7["Export Filtered CSV"]
```

## 8. Deployment Architecture
```mermaid
flowchart LR
    GH["GitHub Repository"] -->|"Auto-Deploy"| SC["Streamlit Community Cloud"]
    SC -->|"SQLAlchemy + SSL"| Neon[("Neon PostgreSQL")]
    SC -->|"Loads Cached Artifacts"| Models["models/*.joblib & *.keras"]
```
