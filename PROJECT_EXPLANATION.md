# Project Explanation — Knee Osteoarthritis Classification Using Deep Learning

## What Does This Project Do?

Imagine you go to the doctor because your knee hurts. The doctor takes an X-ray picture of your knee and needs to figure out how bad the damage is. Is your knee perfectly healthy, or is there some wear and tear? If there is damage, is it just beginning, or is it really serious?

This project is like a smart computer assistant that looks at knee X-ray pictures and tells the doctor exactly how damaged the knee is, using a rating scale from 0 (perfectly normal) to 4 (very serious). It uses something called **deep learning** — a type of artificial intelligence that learns to recognize patterns in images, just like how you learned to tell the difference between a cat and a dog.

But it doesn't just give a grade — it also **explains why** it made that decision. It highlights the specific areas of the X-ray it focused on (using a colored heatmap) and lists the clinical findings that support the prediction, such as "joint space narrowing" or "osteophytes detected at joint margins."

---

## What Is Knee Osteoarthritis?

**Osteoarthritis (OA)** is the most common type of arthritis — a disease that affects your joints (the places where two bones meet, like your knee). Think of your knee joint like a door hinge:

- In a healthy knee, the bones have a smooth, slippery coating called **cartilage** that lets them glide past each other easily (like butter on a pan)
- With osteoarthritis, this cartilage slowly wears away, like how the rubber on your shoes wears down over time
- Without cartilage, the bones rub directly against each other, causing pain, swelling, and stiffness
- Over time, the bones can change shape and develop sharp bumps called **osteophytes** (bone spurs)

**Who gets it?** Over 300 million people worldwide! It's more common in people over 50, but can happen earlier due to injuries or genetics.

---

## The Kellgren-Lawrence (KL) Grading Scale

Doctors use a standard rating system called the **KL scale** to measure how bad osteoarthritis is. Think of it like grades on a school report card:

### Grade 0 — Normal (A+)
- Your knee is perfectly healthy
- Wide space between the bones (lots of cartilage)
- Smooth, round bone edges
- No bone spurs

### Grade 1 — Doubtful (B+)
- Hmm, might be something there, might not
- Possibly very slightly narrower space between bones
- Maybe a tiny bump at the edge of the bone
- This is the hardest grade to detect — even doctors sometimes disagree

### Grade 2 — Mild (B-)
- Definitely some changes now
- The space between bones is noticeably narrower (cartilage is thinning)
- Small bone spurs visible at the joint edges
- The bone near the joint looks slightly brighter (called **sclerosis** — the bone is getting denser because it's under more stress)

### Grade 3 — Moderate (C)
- Things are getting serious
- The space between bones is much narrower
- Multiple bone spurs, some quite large
- Bright bone at the joint line (lots of sclerosis)
- Small dark holes might appear in the bone (**cysts** — filled with fluid)

### Grade 4 — Severe (D)
- Advanced damage
- Almost no space left between bones (they're nearly touching)
- Very large bone spurs
- The bone shape has changed (deformity)
- Surgery (knee replacement) might be needed

---

## How Does the AI Classify Knee X-Rays?

### The Model: MobileNetV2 (Transfer Learning)

Instead of building an AI brain from scratch (which would need millions of images), we use a trick called **transfer learning**:

1. **Start with a pre-trained brain:** MobileNetV2 was already trained to recognize objects in 1.4 million everyday photos (cats, cars, flowers, etc.). It already knows how to find edges, textures, shapes, and patterns in images.

2. **Freeze the knowledge:** We keep all this learned knowledge locked in — the AI doesn't forget what it already knows about images.

3. **Add a new "decision layer":** We attach a small new section at the end that learns specifically about knee X-rays. This part learns to say "these patterns mean Grade 2" or "these patterns mean Grade 4."

It's like hiring an experienced art critic (who already knows about colors, shapes, and composition) and just teaching them the specific differences between five types of knee X-rays — much faster than training someone from scratch!

### Step-by-Step Process

**Step 1: Upload the X-Ray**
The doctor uploads a knee X-ray image through the web application.

**Step 2: Prepare the Image**
- Resize to 224 x 224 pixels (the size MobileNetV2 expects)
- Convert to RGB color format
- Normalize the pixel values (adjust brightness/contrast to match what the model was trained on)

**Step 3: Extract Features**
MobileNetV2's 19 layers examine the image and produce 1,280 numbers that describe what it "sees" — things like:
- Edge patterns and bone contours
- Texture differences between healthy and damaged areas
- The width of the joint space
- The presence of bright spots (sclerosis) or bumps (osteophytes)

**Step 4: Classify**
The final layer takes those 1,280 numbers and produces 5 probabilities — one for each KL grade. For example:
- Normal: 5%
- Doubtful: 8%
- Mild: 12%
- Moderate: 65%
- Severe: 10%

The highest probability wins — in this case, "Moderate (Grade 3)" with 65% confidence.

**Step 5: Explain the Prediction (Grad-CAM)**
After classification, the system generates a **Grad-CAM (Gradient-weighted Class Activation Mapping)** heatmap that shows exactly which parts of the X-ray the AI focused on when making its decision. This is crucial for medical applications — doctors need to understand *why* the AI made a particular prediction, not just trust a number.

**Step 6: Provide Clinical Reasoning**
Based on the predicted grade, the system displays relevant clinical findings that explain the prediction:
- For **Normal**: "Normal joint space width maintained", "Smooth articular bone surfaces"
- For **Mild**: "Definite osteophytes visible at joint margins", "Mild narrowing of joint space"
- For **Severe**: "Severe joint space narrowing — near bone-on-bone contact", "Definite deformity of femoral condyles and tibial plateau"

---

## Grad-CAM Explainability — How It Works

### What Is Grad-CAM?

Grad-CAM stands for **Gradient-weighted Class Activation Mapping**. It's a technique that makes the AI's decision-making process visible. Think of it like a "spotlight" that shows where the AI was looking when it made its prediction.

### How Does It Work?

1. **Forward Pass:** The X-ray image passes through all layers of MobileNetV2, producing the classification prediction.

2. **Backward Pass:** We ask the model "which parts of the image were most important for predicting this grade?" by computing gradients (mathematical signals that flow backward through the network).

3. **Activation Maps:** The last convolutional layer of MobileNetV2 contains feature maps — like a set of filtered versions of the original image, each highlighting different patterns (edges, textures, bone structures).

4. **Weighted Combination:** The gradients tell us how important each feature map is. We multiply each feature map by its importance and sum them up, creating a single heatmap.

5. **Overlay:** The heatmap is colored (blue = low importance, red = high importance) and overlaid on the original X-ray image.

### What Do the Colors Mean?

- **Red/Yellow regions:** Areas with the strongest influence on the prediction. For knee OA, this typically includes:
  - The joint space between femur and tibia
  - Bone edges where osteophytes form
  - Areas of sclerosis (dense bone)
- **Blue/Green regions:** Areas with less influence on the prediction
- **Dark/No color:** Areas the model largely ignored (e.g., background soft tissue)

### Why Is Explainability Important?

In medical AI, it's not enough to just say "this knee is Grade 3." Doctors need to:
- **Verify** the AI's reasoning matches what they see in the X-ray
- **Trust** the prediction by seeing it focused on medically relevant areas
- **Catch errors** if the AI is looking at the wrong part of the image
- **Learn** from cases where the AI notices subtle features they might have missed

---

## Why Are There Three Models?

We train three different models to compare them:

### MobileNetV2 (Transfer Learning)
The star of the show — uses knowledge from millions of photos. Best for real-world X-rays because ImageNet pre-training gives it a strong foundation for understanding image features. Achieves the highest accuracy (59.71%) on the real X-ray dataset.

### Custom CNN (Convolutional Neural Network)
A simpler model built from scratch with 4 layers (with batch normalization for better training stability). Achieves 53.14% accuracy — decent but lower than MobileNetV2 since it lacks pre-trained knowledge.

### Random Forest
Not a deep learning model at all! It creates 100 "decision trees" that each look at different pixel patterns and vote on the grade. Simple baseline for comparison — achieves 41.79% on real data, showing that deep learning significantly outperforms traditional ML for medical image classification.

---

## The Dataset

### Real Knee X-Ray Images

This project uses the **Knee Osteoarthritis Dataset with Severity Grading** from Kaggle, containing **9,786 real human knee X-ray images** labeled by medical professionals according to the KL grading scale.

### Dataset Numbers
- **Training:** 5,778 images
- **Testing:** 4,008 images
- **Samples:** 10 images (2 per class) for quick testing
- **Total:** 9,786 real X-ray images

### Class Distribution
| Grade | Train | Test |
|-------|-------|------|
| Normal (Grade 0) | 2,286 | 1,571 |
| Doubtful (Grade 1) | 1,046 | 724 |
| Mild (Grade 2) | 1,516 | 1,062 |
| Moderate (Grade 3) | 757 | 529 |
| Severe (Grade 4) | 173 | 122 |

> Note: The dataset is imbalanced — Normal cases are most common, Severe cases are rare. This reflects real-world clinical distribution.

### Data Augmentation

To improve model robustness and prevent overfitting, the training pipeline applies these augmentations:
- **Random Crop** — Resize to 256×256, then randomly crop to 224×224
- **Random Horizontal Flip** — Mirror the image with 50% probability
- **Random Rotation** — Rotate up to ±10 degrees
- **Color Jitter** — Slight variations in brightness and contrast
- **ImageNet Normalization** — Standard normalization for MobileNetV2 compatibility

---

## The Web Application

### Pages

1. **Login/Register** — Create an account or log in (default: admin/admin123)

2. **Home** — Shows your statistics (total scans, count per grade), quick action buttons, sample image downloads, and recent scan results

3. **Predict** — The main page! Upload a knee X-ray by dragging or clicking. The AI classifies it and shows:
   - The predicted KL grade with color-coded badge
   - **Original X-ray and Grad-CAM heatmap side by side** — see exactly where the model looked
   - **Clinical findings and reasoning** — detailed explanation of why the model predicted this grade
   - Confidence percentage
   - Bar charts showing probability for ALL 5 classes (so you can see how close other grades were)

4. **History** — Table of all your past scans with thumbnails, grade badges, confidence scores, and dates

5. **Dashboard** — Charts showing:
   - Model accuracy comparison (MobileNetV2 vs CNN vs RF)
   - F1 score comparison
   - Per-class accuracy for MobileNetV2 (shows which grades are easiest/hardest to detect)
   - Your personal prediction distribution (how many of each grade you've scanned)

6. **About** — Explains the KL grading scale with color-coded cards, shows the MobileNetV2 architecture, and lists all technologies used

---

## Running the Project

### Quick Start

```
python download_dataset.py   # Download 9,786 real knee X-ray images from Kaggle
python train_model.py        # Train MobileNetV2, CNN, and Random Forest
python app.py                # Start web server on port 5011
```

Then open http://localhost:5011, log in as admin/admin123, and upload a sample image!

### Docker

```
docker build -t knee-oa .
docker run -p 5011:5011 knee-oa
```

---

## Important Disclaimer

This is an educational project. While it is trained on real X-ray data, it is NOT intended for real medical diagnosis. Always consult qualified medical professionals for actual knee osteoarthritis assessment. Real clinical systems undergo rigorous validation, regulatory approval, and clinical trials before deployment.
