# Heart Rate Recovery and Post-Activity Dynamics in Wearable Sensor Telemetry (BIO-01)

- **Course:** Computer Programming 1 (Academic Year 2026–2027)
- **Institution:** Technological University of the Philippines – Manila (Electronics Engineering Department)
- **Student:** Ayudtud (`TUPM-26-1939`)
- **Assigned Topic ID:** `BIO-01` — Pillar 9: Biomedical and Wearable Systems (Concept 01: Heart Rate Recovery)
- **Repository:** `EDS_TUPM-26-1939_Ayudtud`

---

## 1. Project Overview & Activity 10 Continuity

This full-stack web application extends **Laboratory Activity 10 (Building Web Applications with Flask)** into a modular engineering data analytics platform for Topic **BIO-01**.

### Retained from Laboratory Activity 10
- **Application Factory & Routing (`app.py`):** Flask application structure, Jinja2 template inheritance (`base.html`), flash messaging, and HTTP error handlers (`404.html`, `500.html`).
- **Database & User Persistence (`models.py`):** Flask-SQLAlchemy with SQLite (`instance/app.db`) storing hashed credentials (`werkzeug.security`) in the `User` model alongside a new `AnalysisRun` audit table.
- **Form Validation & CSRF Protection (`forms.py`):** Flask-WTF forms (`RegisterForm`, `LoginForm`, `LogoutForm`, `PipelineRunForm`) with server-side validation and CSRF tokens.
- **Session Access Control:** Flask-Login (`@login_required`) protecting the research dashboard and output endpoints.

### New Final Project Extensions
- **Animated Authentication Interface (`register.html`, `login.html`, `logout.html`, `style.css`):** Custom CSS keyframe animations (`slideFadeIn`, `pulseGlow`) tailored to biomedical telemetry across Sign Up, Sign In, and POST-enforced Sign Out.
- **8-Stage Modular Data Pipeline (`analysis/pipeline.py`):** Decoupled Python engine executing Load, Standardize, Filter, Clean, Analyze (NumPy `ddof=1` sample statistics, IQR outlier detection, Pearson correlation), Visualize (3 static PNG plots + 2 interactive HTML animations), Present, and Export.
- **Protected Output Routes:** Static graphs and playable animations are stored in `outputs/` and served exclusively through `@login_required` Flask endpoints (`/protected-outputs/...`).

---

## 2. Dataset Provenance, Schema & Unique Filter

- **Source:** Kaggle — *Wearable Sensor System for Physical Education* (`https://www.kaggle.com/datasets/ziya07/wearable-sensor-system-for-physical-education`)
- **Local File Path:** `data/raw/bio_01_heart_rate_recovery.csv` (redistribution subject to Kaggle dataset terms; place downloaded CSV at this path if excluded from public git commits).
- **Primary Variables & Units:**
  - `Timestamp` -> standardized to ISO datetime (`timestamp`) and derived `elapsed_recovery_sec` (seconds, $\text{s}$)
  - `Heart Rate (bpm)` -> `heart_rate_bpm` (beats per minute, $\text{bpm}$)
  - `hr_recovery_delta_bpm` -> derived drop from peak heart rate ($\text{bpm}$)
  - `Activity Type` -> `cohort_group` (categorical activity/recovery comparison groups)
  - `Respiration Rate (bpm)` & `Body Temperature (°C)` -> auxiliary physiological telemetry
- **Unique Filter Rule:**
  ```sql
  cohort_group IN ('Walking', 'Running') AND elapsed_recovery_sec BETWEEN 0 AND 300