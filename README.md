# 🌌 ASTRONEX
### AI-Powered Space Weather Monitoring & CME Impact Prediction Platform

**Monitor the Sun. Understand Space Weather. Predict Earth's Risks.**

ASTRONEX is an intelligent space-weather monitoring and prediction platform designed to track solar activity, monitor Coronal Mass Ejections (CMEs), visualize geomagnetic conditions, and explore potential space-weather impacts on Earth.

The platform combines real-time space-weather data from NASA and NOAA with machine-learning-based analysis to provide an interactive dashboard for understanding solar events and their potential effects on Earth's technological infrastructure.

---

## 🚀 Project Overview

Space weather is influenced by solar phenomena such as solar flares, coronal mass ejections, and variations in solar wind. These events can affect satellites, communication systems, navigation infrastructure, power grids, and other technological systems.

ASTRONEX aims to make space-weather information more accessible through a unified monitoring dashboard.

The platform brings together:

- Real-time solar activity monitoring.
- Coronal Mass Ejection (CME) event exploration.
- Geomagnetic activity monitoring.
- Solar wind parameter visualization.
- Machine-learning-based CME impact prediction.
- Experimental Random Forest prediction model.
- India-focused space-weather monitoring indicators.

## ✨ Key Features

### 1. Mission Overview Dashboard
- Centralized space-weather monitoring interface.
- Solar flare activity indicators.
- CME event statistics.
- Solar wind speed monitoring.
- Geomagnetic Kp index visualization.
- Interactive charts and status indicators.

### 2. Solar Activity Monitoring
- Monitor solar flare activity.
- Explore solar event classifications.
- Visualize available solar observations.
- Understand changes in solar activity.

### 3. CME Explorer
- Explore Coronal Mass Ejection events.
- View available CME event information.
- Analyze event characteristics.
- Examine potential CME-related impacts.

### 4. Geomagnetic Monitoring
- Monitor geomagnetic conditions using Kp index data.
- Visualize historical geomagnetic activity.
- Track space-weather conditions.
- Explore potential implications for Earth's infrastructure.

### 5. Experimental AI Prediction – V2
- Experimental Random Forest classification model.
- Machine-learning-based CME impact analysis.
- Feature-based prediction workflow.
- Model training and evaluation utilities.
- Experimental validation and model comparison results.

**Important:** The V2 prediction module is experimental. Its predictions should not be treated as operational space-weather warnings or guaranteed impact forecasts.

### 6. India-Focused Monitoring
- India-oriented monitoring indicators.
- Infrastructure-focused visualization.
- Geographic representation through an interactive India map.
- Space-weather awareness for Indian infrastructure.

### 7. Interactive Space-Themed Interface
- Full-screen animated space video background.
- Transparent glass-style dashboard elements.
- Animated ASTRONEX branding.
- Rotating logo and cinematic splash screen.
- Responsive navigation interface.

---

## 🧠 Artificial Intelligence & Machine Learning

ASTRONEX incorporates a machine-learning-based experimental prediction system.

**Model:** Random Forest Classifier

**Framework:** Scikit-learn

The backend includes:
- Model training scripts.
- Data preprocessing utilities.
- Prediction services.
- Experimental V2 model.
- Training metadata.
- Model comparison and validation utilities.

### Model Evaluation

The experimental V2 model includes Leave-One-Out Cross-Validation (LOOCV) in its training and evaluation workflow.

The current experimental training dataset contains 77 records.

Model evaluation and validation results are maintained in the backend ML results directory.

The model is intended for research and experimentation. Its limited dataset size means that further data collection, independent validation, and scientific evaluation are necessary before real-world operational use.

---

## 🛰️ Data Sources

ASTRONEX integrates publicly available space-weather information from:

| Organization | Purpose |
|---|---|
| NASA DONKI | Solar events and CME information |
| NOAA SWPC | Space-weather monitoring and solar wind information |
| GFZ | Geomagnetic Kp index data |

Data availability depends on the respective external services and their APIs.

---

## 🛠️ Technology Stack

### Frontend
- React.js
- Vite
- JavaScript
- CSS3
- Lucide React
- Recharts

### Backend
- Python
- FastAPI
- Uvicorn
- REST API architecture

### Machine Learning
- Scikit-learn
- Random Forest Classifier
- Pandas
- NumPy
- Joblib

### Data & Visualization
- NASA DONKI API
- NOAA SWPC data services
- GFZ geomagnetic data
- Interactive charts and geographic visualization

### Development Tools
- Visual Studio Code
- Git
- GitHub
- Node.js
- Python virtual environment

---

## 🏗️ Project Architecture

ASTRONEX follows a frontend-backend architecture.

```text
                 ASTRONEX PLATFORM
                         |
             +-----------+-----------+
             |                       |
         FRONTEND                 BACKEND
          React.js                FastAPI
             |                       |
     +-------+-------+       +-------+-------+
     |       |       |       |       |       |
  Overview Solar   CME    NASA    NOAA    ML
  Dashboard Activity Explorer Service Service Engine
     |       |       |       |       |       |
     +-------+-------+       +-------+-------+
             |                       |
       Data Visualization     Data Processing
       and User Interface     and Predictions
             |                       |
             +-----------+-----------+
                         |
                  ASTRONEX OUTPUT
```

---

## 📁 Project Structure

```text
ASTRONEX/
│
├── backend/
│   ├── main.py
│   ├── requirements.txt
│   │
│   ├── routes/
│   │   ├── overview.py
│   │   ├── solar.py
│   │   ├── cme.py
│   │   ├── geomagnetic.py
│   │   └── prediction.py
│   │
│   ├── services/
│   │   ├── nasa_service.py
│   │   ├── noaa_service.py
│   │   └── ml_service.py
│   │
│   └── ml/
│       ├── data/
│       ├── models/
│       ├── results/
│       ├── train.py
│       ├── train_model.py
│       ├── predict.py
│       └── preprocessing.py
│
├── frontend/
│   ├── public/
│   │   └── videos/
│   │       └── space-background.mp4
│   │
│   └── src/
│       ├── components/
│       │   ├── AstronexBrand.jsx
│       │   ├── CMEExplorer.jsx
│       │   ├── IndiaMap.jsx
│       │   ├── SolarActivity.jsx
│       │   ├── V2Prediction.jsx
│       │   └── VideoBackground.jsx
│       │
│       ├── services/
│       │   └── api.js
│       │
│       ├── App.jsx
│       ├── App.css
│       ├── index.css
│       └── main.jsx
│
├── .gitignore
├── README.md
└── LICENSE (planned)
```

---

## ⚙️ Installation & Setup

Follow these instructions to run ASTRONEX locally.

### Prerequisites

Install the following:

- Python 3.10 or later (compatible with the project's dependencies).
- Node.js and npm.
- Git.
- Visual Studio Code (recommended).

### 1. Clone the Repository

```bash
git clone https://github.com/Chiranjib1222/Astronex.git
```

Navigate into the project:

```bash
cd Astronex
```

### 2. Backend Setup

Navigate to the backend directory:

```bash
cd backend
```

Create a Python virtual environment:

```bash
python -m venv venv
```

Activate the environment on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the FastAPI server:

```bash
uvicorn main:app --reload
```

Backend address:

```text
http://127.0.0.1:8000
```

FastAPI interactive documentation:

```text
http://127.0.0.1:8000/docs
```

### 3. Frontend Setup

Open a second terminal and navigate to the frontend:

```bash
cd frontend
```

Install dependencies:

```bash
npm install
```

Start the development server:

```bash
npm run dev
```

Frontend address:

```text
http://localhost:5173
```

### 4. Run the Application

Make sure both servers are running:

| Component | Address |
|---|---|
| React Frontend | http://localhost:5173 |
| FastAPI Backend | http://127.0.0.1:8000 |
| API Documentation | http://127.0.0.1:8000/docs |

Open the frontend address in your browser to access ASTRONEX.

---

## 🔬 Research & Experimental Development

ASTRONEX includes an experimental machine-learning research component.

The backend contains utilities for:

- Training Random Forest models.
- Processing CME-related training data.
- Evaluating model performance.
- Comparing experimental model configurations.
- Investigating time-aware validation.
- Auditing prediction cutoffs and dataset features.

The experimental results are stored under:

```text
backend/ml/results/
```

Training datasets are maintained under:

```text
backend/ml/data/
```

Trained models are maintained under:

```text
backend/ml/models/
```

These components support continued research and development of the prediction system.

---

## 🌍 Potential Applications

ASTRONEX is designed to support exploration and awareness in areas such as:

- Space-weather education and research.
- Solar activity monitoring.
- CME event analysis.
- Satellite and communication infrastructure awareness.
- Geomagnetic storm monitoring.
- Space-weather impact research.
- Machine-learning experimentation in heliophysics.

---

## 🔮 Future Scope

Planned areas for future development include:

1. Improved machine-learning models using larger and more diverse datasets.
2. More rigorous time-based and independent model validation.
3. Advanced CME arrival-time and impact analysis.
4. Enhanced satellite and communication infrastructure monitoring.
5. More detailed India-focused space-weather risk visualization.
6. Historical space-weather event analysis.
7. Live alerts and notifications for significant solar events.
8. Cloud deployment and public access.
9. Enhanced data visualization and interactive scientific analysis.

---

## ⚠️ Limitations & Disclaimer

ASTRONEX is an academic and experimental space-weather monitoring and analysis project.

- Predictions are experimental and may not accurately represent real-world outcomes.
- External API availability can affect the freshness and completeness of displayed data.
- Machine-learning outputs should not be used as the sole basis for operational decisions.
- The platform is not an official warning system.
- Further scientific validation is required before operational deployment.

---

## 👨‍💻 Developer

**Project:** ASTRONEX

**Category:** Space Technology | Artificial Intelligence | Machine Learning | Web Development

**GitHub Repository:**

https://github.com/Chiranjib1222/Astronex

---

## ⭐ Support the Project

If you find ASTRONEX interesting, consider giving the repository a star on GitHub.

Your support helps encourage further development and exploration of AI-powered space-weather monitoring.

**ASTRONEX — Exploring the Sun, Understanding Space, Protecting Earth's Future.** 🌌
