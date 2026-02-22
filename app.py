"""
Knee Osteoarthritis Classification — Flask Web Application
Upload knee X-ray images for AI-powered KL grade classification using MobileNetV2.
"""

import os
import json
import sqlite3
from datetime import datetime
from functools import wraps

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

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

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
        scan_date TEXT NOT NULL,
        FOREIGN KEY (user_id) REFERENCES users(id)
    )''')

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

        image_path = f'static/uploads/{save_name}'
        conn = get_db()
        conn.execute(
            'INSERT INTO predictions (user_id, image_path, prediction, confidence, all_confidences, scan_date) '
            'VALUES (?, ?, ?, ?, ?, ?)',
            (session['user_id'], image_path, prediction, confidence, json.dumps(all_conf), scan_date)
        )
        conn.commit()
        conn.close()

        result = {
            'prediction': prediction,
            'confidence': confidence,
            'all_confidences': all_conf,
            'image_path': image_path,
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
