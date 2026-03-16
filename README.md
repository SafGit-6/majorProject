# Predict and Classify Knee Osteoarthritis from X-Ray Imagery

A web application that uses MobileNetV2 (transfer learning) to classify knee X-ray images into 5 severity grades based on the Kellgren-Lawrence (KL) grading scale. Trained on real human knee X-ray images with Grad-CAM explainability for clinical reasoning.

## Features

- **MobileNetV2 Transfer Learning** — Pre-trained on ImageNet, fine-tuned for 5-class knee OA classification
- **Real X-Ray Dataset** — Trained on 9,786 real human knee X-ray images from Kaggle
- **Grad-CAM Explainability** — Visual heatmap showing which regions of the X-ray influenced the prediction
- **Clinical Reasoning** — Detailed findings explaining why the model made its prediction (e.g., joint space narrowing, osteophytes, sclerosis)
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
- **Explainability:** Grad-CAM (Gradient-weighted Class Activation Mapping), OpenCV
- **Machine Learning:** Scikit-learn (Random Forest)
- **Image Processing:** Pillow (PIL), OpenCV, NumPy
- **Frontend:** Bootstrap 5, Chart.js, Jinja2, Bootstrap Icons

## Installation (Windows)

### Prerequisites
- Python 3.9 or higher
- pip (Python package manager)
- Kaggle account (for dataset download)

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

4. **Download the real X-ray dataset:**
```bash
python download_dataset.py
```
Downloads 9,786 real knee X-ray images from Kaggle (5,778 train + 4,008 test) organized into 5 KL grades. You may be prompted for Kaggle credentials on first run.

5. **Train the models:**
```bash
python train_model.py
```
Trains MobileNetV2 (with data augmentation), Custom CNN, and Random Forest. Saves model weights and metrics. Training includes learning rate scheduling and best-model checkpointing.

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
├── app.py                  # Flask web application with Grad-CAM
├── train_model.py          # MobileNetV2 + CNN + RF training (with augmentation)
├── download_dataset.py     # Real X-ray dataset downloader from Kaggle
├── generate_dataset.py     # Synthetic knee X-ray generator (legacy)
├── requirements.txt        # Python dependencies
├── Dockerfile
├── .gitignore
├── .dockerignore
├── templates/              # 8 HTML templates (dark theme)
├── static/
│   ├── uploads/            # User-uploaded images
│   ├── gradcam/            # Grad-CAM heatmap overlays (generated)
│   └── test_samples/       # 10 real X-ray sample images (2 per grade)
├── Dataset/                # Training/test images (downloaded)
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

## Model Performance (Real X-Ray Data)

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| MobileNetV2 | 59.71% | 56.10% | 59.71% | 55.53% |
| Custom CNN | 53.14% | 41.42% | 53.14% | 44.95% |
| Random Forest | 41.79% | 34.25% | 41.79% | 33.60% |

**Per-Class Accuracy (MobileNetV2):**
| Grade | Accuracy |
|-------|----------|
| Normal | 87.27% |
| Doubtful | 7.87% |
| Mild | 57.91% |
| Moderate | 47.45% |
| Severe | 81.15% |

> Note: MobileNetV2 outperforms other models on real X-ray data due to transfer learning from ImageNet. The Doubtful grade is hardest to classify — even expert radiologists often disagree on Grade 1 vs Grade 0.

## Grad-CAM Explainability

When a prediction is made, the application generates a **Grad-CAM heatmap** that visually highlights which regions of the X-ray the model focused on:

- **Red/Yellow regions** — Areas with the strongest influence on the prediction (e.g., joint space, osteophytes, bone surfaces)
- **Blue/Green regions** — Areas with less influence

Along with the heatmap, the system provides **clinical findings** explaining the prediction, such as:
- Joint space narrowing indicating cartilage loss
- Osteophytes (bone spurs) at joint margins
- Subchondral sclerosis (increased bone density)
- Bone deformity at femoral condyles or tibial plateau

## Test Cases

1. Register a new user → redirect to login page
2. Login as admin/admin123 → redirect to home page
3. Home page shows stats cards with per-grade counts
4. Upload normal X-ray → "Normal (Grade 0)" with confidence + Grad-CAM heatmap
5. Upload doubtful X-ray → "Doubtful (Grade 1)" with confidence + clinical findings
6. Upload mild X-ray → "Mild (Grade 2)" with confidence + explanation of osteophytes
7. Upload moderate X-ray → "Moderate (Grade 3)" with confidence + sclerosis findings
8. Upload severe X-ray → "Severe (Grade 4)" with confidence + deformity explanation
9. Prediction shows original X-ray and Grad-CAM heatmap side by side
10. Prediction shows clinical findings with checkmark list
11. Prediction shows all 5 class confidence bars
12. History page shows past predictions with color-coded badges
13. Dashboard shows model accuracy comparison bar chart
14. Dashboard shows per-class accuracy chart
15. About page shows KL grading scale and MobileNetV2 architecture
16. Invalid login shows error message
17. Access /predict without login → redirect to login
18. Admin sees system-wide statistics on home page

## Default Credentials

- **Username:** admin
- **Password:** admin123
