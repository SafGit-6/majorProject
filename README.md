# Predict and Classify Knee Osteoarthritis from X-Ray Imagery

A web application that uses MobileNetV2 (transfer learning) to classify knee X-ray images into 5 severity grades based on the Kellgren-Lawrence (KL) grading scale.

## Features

- **MobileNetV2 Transfer Learning** — Pre-trained on ImageNet, fine-tuned for 5-class knee OA classification
- **5 KL Grades** — Normal, Doubtful, Mild, Moderate, Severe
- **Image Upload** — Drag-and-drop or click to upload X-ray images (PNG, JPG, BMP, TIFF)
- **Per-Class Confidence Bars** — Visual breakdown of all 5 class probabilities
- **Model Comparison** — MobileNetV2 vs Custom CNN vs Random Forest
- **Interactive Dashboard** — Chart.js visualizations with per-class accuracy
- **Color-Coded Grades** — Green (Normal) → Red (Severe) severity indicators
- **Scan History** — Track all past predictions with thumbnails
- **User Authentication** — Secure login/register with password hashing
- **Docker Support** — Containerized deployment

## Tech Stack

- **Backend:** Python, Flask, SQLite, Werkzeug
- **Deep Learning:** PyTorch, TorchVision, MobileNetV2, Transfer Learning
- **Machine Learning:** Scikit-learn (Random Forest)
- **Image Processing:** Pillow (PIL), NumPy
- **Frontend:** Bootstrap 5, Chart.js, Jinja2, Bootstrap Icons

## Installation (Windows)

### Prerequisites
- Python 3.9 or higher
- pip (Python package manager)

### Steps

1. **Clone the repository:**
```bash
git clone <repository-url>
cd code
```

2. **Create a virtual environment (recommended):**
```bash
python -m venv venv
venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

For PyTorch on Windows (CPU only):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

4. **Generate the dataset:**
```bash
python generate_dataset.py
```
Creates 1,500 synthetic knee X-ray images (1,250 train + 250 test) and 10 sample images.

5. **Train the models:**
```bash
python train_model.py
```
Trains MobileNetV2, Custom CNN, and Random Forest. Saves model weights and metrics.

6. **Run the application:**
```bash
python app.py
```
Open http://localhost:5011 in your browser.

7. **Login:**
- Username: `admin`
- Password: `admin123`

## Docker Deployment

```bash
docker build -t knee-oa .
docker run -p 5011:5011 knee-oa
```

## Project Structure

```
code/
├── app.py                  # Flask web application
├── train_model.py          # MobileNetV2 + CNN + RF training
├── generate_dataset.py     # Synthetic knee X-ray generator
├── requirements.txt        # Python dependencies
├── Dockerfile
├── .gitignore
├── .dockerignore
├── templates/              # 8 HTML templates (dark theme)
├── static/
│   ├── uploads/            # User-uploaded images
│   └── test_samples/       # 10 sample images (2 per grade)
├── Dataset/                # Training/test images (generated)
├── knee_mobilenet_model.pth # Trained MobileNetV2 (generated)
├── ml_model.pkl            # Trained Random Forest (generated)
└── models_info.json        # Model metrics (generated)
```

## KL Grading Scale

| Grade | Name | Description |
|-------|------|-------------|
| 0 | Normal | No radiographic features of OA |
| 1 | Doubtful | Possible slight narrowing, minute osteophytes |
| 2 | Mild | Definite osteophytes, possible narrowing |
| 3 | Moderate | Multiple osteophytes, definite narrowing, sclerosis |
| 4 | Severe | Large osteophytes, marked narrowing, bone deformity |

## Model Performance

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| MobileNetV2 | 66.8% | 65.9% | 66.8% | 65.7% |
| Custom CNN | 88.4% | 89.0% | 88.4% | 88.3% |
| Random Forest | 89.2% | 89.6% | 89.2% | 89.3% |

## Test Cases

1. Register a new user → redirect to login page
2. Login as admin/admin123 → redirect to home page
3. Home page shows stats cards with per-grade counts
4. Upload normal X-ray → "Normal (Grade 0)" with confidence
5. Upload doubtful X-ray → "Doubtful (Grade 1)" with confidence
6. Upload mild X-ray → "Mild (Grade 2)" with confidence
7. Upload moderate X-ray → "Moderate (Grade 3)" with confidence
8. Upload severe X-ray → "Severe (Grade 4)" with confidence
9. Prediction shows all 5 class confidence bars
10. History page shows past predictions with color-coded badges
11. Dashboard shows model accuracy comparison bar chart
12. Dashboard shows per-class accuracy chart
13. About page shows KL grading scale and MobileNetV2 architecture
14. Invalid login shows error message
15. Access /predict without login → redirect to login
16. Admin sees system-wide statistics on home page

## Default Credentials

- **Username:** admin
- **Password:** admin123
