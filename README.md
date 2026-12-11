# NeoJaundice
### Neonatal Jaundice Screening and Bilirubin Level Estimation Using Smartphone Skin Images

> Research and development project for non-invasive neonatal jaundice screening using computer vision and machine learning.

## Overview

NeoJaundice is an AI-powered research project that investigates whether smartphone skin images can be used to support neonatal jaundice screening and bilirubin level estimation.

The project combines:

- Computer Vision
- Medical Image Processing
- Machine Learning & Deep Learning
- FastAPI Backend
- React Frontend
- MLOps Practices

The primary goal is to explore a low-cost, accessible, and non-invasive approach for early jaundice detection while maintaining transparency about research limitations.

## Important Disclaimer

⚠️ **Research Prototype Only**

This project is intended solely for academic and research purposes.

The model predictions, bilirubin estimates, and classification outputs:

- Are not clinically validated
- Must not be used as a medical diagnosis
- Must not replace professional healthcare advice
- Must not be used for treatment decisions

Always consult qualified healthcare professionals for medical evaluation and diagnosis.

---

## Project Objectives

- Develop an end-to-end neonatal jaundice screening pipeline.
- Investigate color-preserving image preprocessing techniques.
- Extract meaningful skin regions from smartphone images.
- Estimate bilirubin levels using machine learning models.
- Classify jaundice risk based on image-derived features.
- Build a usable web-based screening platform.
- Apply MLOps practices for reproducibility and experiment tracking.
- Evaluate model performance using patient-disjoint validation.

---

## System Architecture

```text
Smartphone Skin Image
          │
          ▼
  Image Quality Check
          │
          ▼
     Preprocessing
          │
          ▼
 Skin Region Extraction
          │
          ▼
 Feature Extraction
 (EfficientNet / CNN)
          │
          ▼
 ┌────────────────────┐
 │ Bilirubin Regression│
 └────────────────────┘
          │
          ▼
 Estimated Bilirubin

 ┌────────────────────┐
 │ Jaundice Detection │
 └────────────────────┘
          │
          ▼
   Risk Classification
```

---

## Tech Stack

### Frontend
- React
- TypeScript
- Vite
- Tailwind CSS

### Backend
- FastAPI
- Pydantic
- Uvicorn

### Machine Learning
- Python
- TensorFlow / Keras
- Scikit-Learn
- OpenCV
- NumPy
- Pandas

### MLOps & DevOps
- Docker
- GitHub Actions
- MLflow
- DVC (planned)
- Prometheus (planned)
- Grafana (planned)

---

## Repository Structure

```text
neojaundice/
│
├── backend/
├── frontend/
├── ml/
├── scripts/
├── notebooks/
├── tests/
├── docs/
├── models/
├── data/
├── docker/
├── experiments/
└── configs/
```

---

## Features

### Current Features

- Modular project structure
- FastAPI backend
- React frontend
- Dockerized deployment
- Configuration management
- Unit testing setup
- GitHub Actions workflow
- Model experimentation framework

### Research Features

- Image preprocessing
- Skin-region analysis
- Bilirubin estimation
- Binary jaundice classification
- Explainability through model visualization
- Patient-level evaluation

---

## Dataset

The project utilizes neonatal skin image datasets paired with bilirubin measurements for model development.

Data privacy and ethical considerations are prioritized throughout the research workflow.

### Data Requirements

- Neonatal skin images
- Bilirubin reference values
- Patient metadata (where permitted)
- Patient-disjoint train/validation/test split

---

## Installation

### Clone Repository

```bash
git clone https://github.com/TheHKJ04/Neonatal-Jaundice-Screening-and-Bilirubin-Level-Estimation-Using-Smartphone-Skin-Images.git

cd Neonatal-Jaundice-Screening-and-Bilirubin-Level-Estimation-Using-Smartphone-Skin-Images
```

### Create Virtual Environment

```bash
python -m venv .venv
```

### Activate Environment

Windows:

```bash
.venv\Scripts\activate
```

Linux/Mac:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Backend

```bash
uvicorn backend.main:app --reload
```

API Documentation:

```text
http://127.0.0.1:8000/docs
```

---

## Running the Frontend

```bash
cd frontend

npm install

npm run dev
```

Frontend URL:

```text
http://localhost:5173
```

---

## Docker Deployment

Build and run services:

```bash
docker compose up --build
```

Stop services:

```bash
docker compose down
```

---

## Evaluation Metrics

### Regression

- MAE
- RMSE
- R² Score
- Pearson Correlation

### Classification

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

---

## Future Enhancements

- Multi-device calibration
- Explainable AI integration
- Clinical dataset expansion
- Mobile application support
- Continuous training pipelines
- Cloud deployment
- Automated monitoring

---

## Research Contributions

This project explores the feasibility of smartphone-assisted neonatal jaundice screening in resource-constrained settings and serves as a platform for experimentation in:

- Medical AI
- Computer Vision
- Healthcare Informatics
- Machine Learning Operations

---

## Author

GitHub: https://github.com/TheHKJ04

---

## License

This project is intended for educational and research purposes.

Please ensure ethical use of healthcare-related datasets and comply with applicable regulations before deploying any medical AI system.
