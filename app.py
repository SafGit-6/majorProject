"""
Knee Osteoarthritis Classification — Flask Web Application
Upload knee X-ray images for AI-powered KL grade classification using MobileNetV2.
Includes Grad-CAM explainability to show which regions influenced the prediction.
"""

import os
import json
import sqlite3
from datetime import datetime
from functools import wraps

import cv2
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torchvision import transforms, models
from flask import (Flask, render_template, request, redirect, url_for,
                   session, flash, send_from_directory)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = 'knee-oa-classification-secret-2025'

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, 'knee_osteoarthritis.db')
MODEL_PATH = os.path.join(BASE_DIR, 'knee_mobilenet_model.pth')
MODELS_INFO_PATH = os.path.join(BASE_DIR, 'models_info.json')
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
GRADCAM_FOLDER = os.path.join(BASE_DIR, 'static', 'gradcam')
SAMPLES_FOLDER = os.path.join(BASE_DIR, 'static', 'test_samples')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tif', 'tiff'}

CLASS_NAMES = ['Normal', 'Doubtful', 'Mild', 'Moderate', 'Severe']
GRADE_COLORS = {
    'Normal': '#22c55e',
    'Doubtful': '#84cc16',
    'Mild': '#eab308',
    'Moderate': '#f97316',
    'Severe': '#ef4444',
}
NUM_CLASSES = 5

# Clinical explanations for each KL grade
GRADE_EXPLANATIONS = {
    'Normal': {
        'description': 'No radiographic features of osteoarthritis.',
        'findings': [
            'Normal joint space width maintained',
            'Smooth articular bone surfaces',
            'No osteophytes (bone spurs) detected',
            'No subchondral sclerosis or cysts',
            'Normal bone alignment and density',
        ],
    },
    'Doubtful': {
        'description': 'Doubtful narrowing of joint space with possible osteophytic lipping.',
        'findings': [
            'Possible minor joint space narrowing',
            'Minute osteophytes may be present at joint margins',
            'No significant bone surface changes',
            'Early signs that may require follow-up monitoring',
        ],
    },
    'Mild': {
        'description': 'Definite osteophytes and possible narrowing of joint space.',
        'findings': [
            'Definite osteophytes (bone spurs) visible at joint margins',
            'Mild narrowing of the joint space',
            'Early subchondral sclerosis (bone hardening) near joint surface',
            'Slight irregularity of articular bone surfaces',
            'Cartilage thinning beginning to occur',
        ],
    },
    'Moderate': {
        'description': 'Moderate multiple osteophytes, definite narrowing of joint space, some sclerosis and possible deformity of bone ends.',
        'findings': [
            'Multiple prominent osteophytes at joint margins',
            'Significant narrowing of joint space indicating cartilage loss',
            'Subchondral sclerosis — increased bone density near joint',
            'Possible subchondral cysts (fluid-filled cavities in bone)',
            'Early bone deformity at femoral condyles or tibial plateau',
            'Reduced space between femur and tibia bones',
        ],
    },
    'Severe': {
        'description': 'Large osteophytes, marked narrowing of joint space, severe sclerosis and definite deformity of bone ends.',
        'findings': [
            'Large osteophytes causing visible bone protrusions',
            'Severe joint space narrowing — near bone-on-bone contact',
            'Marked subchondral sclerosis with dense bone formation',
            'Subchondral bone cysts present',
            'Definite deformity of femoral condyles and tibial plateau',
            'Possible angular deformity (varus/valgus malalignment)',
            'Extensive cartilage destruction',
        ],
    },
}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(GRADCAM_FOLDER, exist_ok=True)

# Load MobileNetV2 model
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
model = None


def load_model():
    """Load the trained MobileNetV2 model."""
    global model
    m = models.mobilenet_v2(weights=None)
    m.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(1280, NUM_CLASSES)
    )
    if os.path.exists(MODEL_PATH):
        m.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
        m.eval()
        m.to(device)
        model = m
        print(f'MobileNetV2 model loaded from {MODEL_PATH}')
    else:
        print(f'WARNING: Model not found at {MODEL_PATH}. Run train_model.py first.')


load_model()

# Load model metrics
models_info = {}
if os.path.exists(MODELS_INFO_PATH):
    with open(MODELS_INFO_PATH) as f:
        models_info = json.load(f)

# Image transform for prediction
predict_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ─── Grad-CAM ─────────────────────────────────────────────────

class GradCAM:
    """Grad-CAM: Visual Explanations from Deep Networks.
    Generates heatmaps showing which regions of the image influenced the prediction.
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Register hooks
        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, input, output):
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_idx=None):
        """Generate Grad-CAM heatmap for the given input."""
        self.model.eval()
        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        target = output[0, class_idx]
        target.backward()

        # Global average pooling of gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)

        # Weighted sum of activations
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)

        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam


def generate_gradcam_overlay(image_path, save_name):
    """Generate a Grad-CAM heatmap overlay on the original image."""
    if model is None:
        return None

    # Load and preprocess image
    img = Image.open(image_path).convert('RGB')
    img_tensor = predict_transform(img).unsqueeze(0).to(device)

    # Get Grad-CAM from last convolutional layer of MobileNetV2
    target_layer = model.features[-1]
    grad_cam = GradCAM(model, target_layer)
    heatmap = grad_cam.generate(img_tensor)

    # Resize heatmap to match original image
    img_cv = cv2.imread(image_path)
    img_cv = cv2.resize(img_cv, (224, 224))
    heatmap_resized = cv2.resize(heatmap, (224, 224))

    # Apply colormap
    heatmap_colored = cv2.applyColorMap(
        np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET
    )

    # Overlay heatmap on original image
    overlay = cv2.addWeighted(img_cv, 0.6, heatmap_colored, 0.4, 0)

    # Save overlay
    overlay_path = os.path.join(GRADCAM_FOLDER, save_name)
    cv2.imwrite(overlay_path, overlay)

    return f'static/gradcam/{save_name}'


# ─── Database ──────────────────────────────────────────────────

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        name TEXT NOT NULL,
        role TEXT DEFAULT 'user'
    )''')
    conn.execute('''CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        image_path TEXT NOT NULL,
        prediction TEXT NOT NULL,
        confidence REAL NOT NULL,
        all_confidences TEXT,
        gradcam_path TEXT,
        explanation TEXT,
        scan_date TEXT NOT NULL,
        FOREIGN KEY (user_id) REFERENCES users(id)
    )''')

    # Add new columns if upgrading from old schema
    try:
        conn.execute('ALTER TABLE predictions ADD COLUMN gradcam_path TEXT')
    except sqlite3.OperationalError:
        pass
    try:
        conn.execute('ALTER TABLE predictions ADD COLUMN explanation TEXT')
    except sqlite3.OperationalError:
        pass

    existing = conn.execute('SELECT id FROM users WHERE username = ?', ('admin',)).fetchone()
    if not existing:
        conn.execute(
            'INSERT INTO users (username, password, name, role) VALUES (?, ?, ?, ?)',
            ('admin', generate_password_hash('admin123'), 'Administrator', 'admin')
        )
        print('Admin user created (admin / admin123)')

    conn.commit()
    conn.close()


def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_image(image_path):
    """Run MobileNetV2 prediction on a knee X-ray image."""
    img = Image.open(image_path).convert('RGB')
    img_tensor = predict_transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    probs = probabilities.cpu().numpy()
    predicted_class = int(probs.argmax())
    confidence = round(float(probs[predicted_class]) * 100, 2)

    all_conf = {CLASS_NAMES[i]: round(float(probs[i]) * 100, 2) for i in range(NUM_CLASSES)}

    return CLASS_NAMES[predicted_class], confidence, all_conf


# ─── Routes ───────────────────────────────────────────────────

@app.route('/')
def index():
    if 'user_id' in session:
        return redirect(url_for('home'))
    return redirect(url_for('login'))


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')

        if not name or not username or not password:
            flash('All fields are required.', 'danger')
            return redirect(url_for('register'))

        conn = get_db()
        existing = conn.execute('SELECT id FROM users WHERE username = ?', (username,)).fetchone()
        if existing:
            conn.close()
            flash('Username already exists.', 'danger')
            return redirect(url_for('register'))

        conn.execute(
            'INSERT INTO users (username, password, name) VALUES (?, ?, ?)',
            (username, generate_password_hash(password), name)
        )
        conn.commit()
        conn.close()
        flash('Registration successful! Please log in.', 'success')
        return redirect(url_for('login'))

    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')

        conn = get_db()
        user = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
        conn.close()

        if user and check_password_hash(user['password'], password):
            session['user_id'] = user['id']
            session['username'] = user['username']
            session['name'] = user['name']
            session['role'] = user['role']
            flash('Login successful!', 'success')
            return redirect(url_for('home'))

        flash('Invalid username or password.', 'danger')
        return redirect(url_for('login'))

    return render_template('login.html')


@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully.', 'info')
    return redirect(url_for('login'))


@app.route('/home')
@login_required
def home():
    conn = get_db()
    user_id = session['user_id']

    total_scans = conn.execute(
        'SELECT COUNT(*) FROM predictions WHERE user_id = ?', (user_id,)
    ).fetchone()[0]

    # Per-grade counts
    grade_counts = {}
    for grade in CLASS_NAMES:
        count = conn.execute(
            'SELECT COUNT(*) FROM predictions WHERE user_id = ? AND prediction = ?',
            (user_id, grade)
        ).fetchone()[0]
        grade_counts[grade] = count

    recent = conn.execute(
        'SELECT * FROM predictions WHERE user_id = ? ORDER BY id DESC LIMIT 5',
        (user_id,)
    ).fetchall()

    admin_stats = None
    if session.get('role') == 'admin':
        total_users = conn.execute('SELECT COUNT(*) FROM users').fetchone()[0]
        total_all = conn.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]
        admin_stats = {'total_users': total_users, 'total_scans': total_all}

    conn.close()

    samples = []
    if os.path.exists(SAMPLES_FOLDER):
        samples = sorted([f for f in os.listdir(SAMPLES_FOLDER) if f.endswith('.png')])

    return render_template('home.html',
                           total_scans=total_scans,
                           grade_counts=grade_counts,
                           grade_colors=GRADE_COLORS,
                           recent=recent,
                           admin_stats=admin_stats,
                           samples=samples)


@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    result = None

    if request.method == 'POST':
        if 'xray_image' not in request.files:
            flash('No file selected.', 'danger')
            return redirect(url_for('predict'))

        file = request.files['xray_image']
        if file.filename == '':
            flash('No file selected.', 'danger')
            return redirect(url_for('predict'))

        if not allowed_file(file.filename):
            flash('Invalid file type. Please upload PNG, JPG, BMP, or TIFF.', 'danger')
            return redirect(url_for('predict'))

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = secure_filename(file.filename)
        save_name = f'{session["user_id"]}_{timestamp}_{filename}'
        filepath = os.path.join(UPLOAD_FOLDER, save_name)
        file.save(filepath)

        prediction, confidence, all_conf = predict_image(filepath)
        scan_date = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        # Generate Grad-CAM heatmap
        gradcam_name = f'gradcam_{save_name}'
        gradcam_path = generate_gradcam_overlay(filepath, gradcam_name)

        # Get clinical explanation
        explanation = GRADE_EXPLANATIONS.get(prediction, {})

        image_path = f'static/uploads/{save_name}'
        conn = get_db()
        conn.execute(
            'INSERT INTO predictions (user_id, image_path, prediction, confidence, '
            'all_confidences, gradcam_path, explanation, scan_date) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
            (session['user_id'], image_path, prediction, confidence,
             json.dumps(all_conf), gradcam_path, json.dumps(explanation), scan_date)
        )
        conn.commit()
        conn.close()

        result = {
            'prediction': prediction,
            'confidence': confidence,
            'all_confidences': all_conf,
            'image_path': image_path,
            'gradcam_path': gradcam_path,
            'explanation': explanation,
            'scan_date': scan_date,
            'grade_color': GRADE_COLORS.get(prediction, '#3b82f6'),
        }

    return render_template('predict.html', result=result,
                           grade_colors=GRADE_COLORS, class_names=CLASS_NAMES)


@app.route('/history')
@login_required
def history():
    conn = get_db()
    scans = conn.execute(
        'SELECT * FROM predictions WHERE user_id = ? ORDER BY id DESC',
        (session['user_id'],)
    ).fetchall()
    conn.close()
    return render_template('history.html', scans=scans, grade_colors=GRADE_COLORS)


@app.route('/dashboard')
@login_required
def dashboard():
    conn = get_db()
    user_id = session['user_id']

    grade_counts = {}
    for grade in CLASS_NAMES:
        count = conn.execute(
            'SELECT COUNT(*) FROM predictions WHERE user_id = ? AND prediction = ?',
            (user_id, grade)
        ).fetchone()[0]
        grade_counts[grade] = count

    conn.close()

    return render_template('dashboard.html',
                           models_info=json.dumps(models_info),
                           grade_counts=json.dumps(grade_counts),
                           grade_colors=json.dumps(GRADE_COLORS),
                           class_names=json.dumps(CLASS_NAMES))


@app.route('/about')
@login_required
def about():
    return render_template('about.html')


@app.route('/download_sample/<filename>')
@login_required
def download_sample(filename):
    return send_from_directory(SAMPLES_FOLDER, filename, as_attachment=True)


if __name__ == '__main__':
    init_db()
    app.run(debug=True, host='0.0.0.0', port=5011)
