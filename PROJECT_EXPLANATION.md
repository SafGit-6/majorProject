# Project Explanation — Knee Osteoarthritis Classification Using Deep Learning

## What Does This Project Do?

Imagine you go to the doctor because your knee hurts. The doctor takes an X-ray picture of your knee and needs to figure out how bad the damage is. Is your knee perfectly healthy, or is there some wear and tear? If there is damage, is it just beginning, or is it really serious?

This project is like a smart computer assistant that looks at knee X-ray pictures and tells the doctor exactly how damaged the knee is, using a rating scale from 0 (perfectly normal) to 4 (very serious). It uses something called **deep learning** — a type of artificial intelligence that learns to recognize patterns in images, just like how you learned to tell the difference between a cat and a dog.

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

---

## Why Are There Three Models?

We train three different models to compare them:

### MobileNetV2 (Transfer Learning)
The star of the show — uses knowledge from millions of photos. Best for real-world X-rays but may underperform on synthetic data since ImageNet contains everyday objects, not medical images.

### Custom CNN (Convolutional Neural Network)
A simpler model built from scratch with 4 layers specifically designed for our images. Actually performs better on our synthetic dataset because it learns patterns specific to our generated images.

### Random Forest
Not a deep learning model at all! It creates 100 "decision trees" that each look at different pixel patterns and vote on the grade. Simple but effective — good baseline for comparison.

---

## The Dataset

### Why Synthetic Images?

Real patient X-rays are protected by privacy laws (HIPAA), expensive to collect, and require expert radiologists to label. So we generate **synthetic** (computer-made) images that mimic the key features doctors look for:

**Normal Knee X-Ray:**
- Gray background (soft tissue around the knee)
- Two bright shapes (femur bone above, tibia bone below) — bones appear bright white on X-rays because they're dense
- A dark gap between them (joint space — filled with cartilage, which appears dark)

**Osteoarthritis Features (added progressively for each grade):**
- **Narrower gap** — As cartilage wears away, the space between bones gets smaller
- **Osteophytes** — Small bumps added at the edges of the joint (bone spurs growing where they shouldn't)
- **Sclerosis** — Bright white band at the joint line (bone getting denser from stress)
- **Bone cysts** — Small dark spots near the joint (fluid-filled holes)
- **Deformity** — Angular changes in bone shape (in severe cases)

### Dataset Numbers
- **Training:** 1,250 images (250 per class)
- **Testing:** 250 images (50 per class)
- **Samples:** 10 images (2 per class) for quick testing
- **Total:** 1,510 images

---

## The Web Application

### Pages

1. **Login/Register** — Create an account or log in (default: admin/admin123)

2. **Home** — Shows your statistics (total scans, count per grade), quick action buttons, sample image downloads, and recent scan results

3. **Predict** — The main page! Upload a knee X-ray by dragging or clicking. The AI classifies it and shows:
   - The predicted KL grade with color-coded badge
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
python generate_dataset.py    # Create 1,500 knee X-ray images
python train_model.py         # Train MobileNetV2, CNN, and Random Forest
python app.py                 # Start web server on port 5011
```

Then open http://localhost:5011, log in as admin/admin123, and upload a sample image!

### Docker

```
docker build -t knee-oa .
docker run -p 5011:5011 knee-oa
```

---

## Important Disclaimer

This is an educational project using synthetic data. It is NOT intended for real medical diagnosis. Always consult qualified medical professionals for actual knee osteoarthritis assessment. Real clinical systems use thousands of expertly-labeled patient X-rays and undergo rigorous validation.
