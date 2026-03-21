# The Null Pointer - Groundwater Resource Evaluation

A Django web application for **real-time groundwater monitoring and prediction** across Indian states and districts. Built for Smart India Hackathon (SIH).

## Features

- **Real-time monitoring** - View mean water level, rainfall, pH, hardness, fluctuation, recharge rate, and water quality by district
- **Groundwater prediction** - ML model predicts monthly groundwater level and depletion trends
- **Crop recommendation** - Suggests suitable crops based on location's groundwater and soil conditions
- **Coverage** - Data across 20+ Indian states and hundreds of districts

## Tech Stack

- **Backend:** Django 5.1.7, Django REST Framework
- **ML:** ONNX Runtime (3 pre-trained models)
- **Frontend:** Bootstrap 5.3, Vanilla JS
- **Database:** SQLite

## Getting Started

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
# Clone the repo
git clone https://github.com/pallavdata/thenullpointer.git
cd thenullpointer

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env and set your SECRET_KEY

# Run migrations
python manage.py migrate

# Start the server
python manage.py runserver
```

Then open [http://localhost:8000](http://localhost:8000) in your browser.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/metadata/<state>/<district>/` | Real-time stats for a district |
| POST | `/predict-depletion/` | Predict groundwater level & depletion |
| POST | `/predict-crop/` | Get crop recommendation |
| GET | `/graph/<state>/<district>/` | Historical data graph |

## Project Structure

```
thenullpointer/
├── sih/                - Django project settings and config
├── api/                - REST API app
├── app/
│   ├── Static/         - JSON and CSV data files
│   ├── ml_models/      - Pre-trained ONNX models
│   └── templates/      - HTML templates
└── manage.py
```
