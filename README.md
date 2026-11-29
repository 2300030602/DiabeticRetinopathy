# Diabetic Retinopathy Screening for Rural Eye Care Camps

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Offline%20Clinical%20UI-FF4B4B.svg)](https://streamlit.io/)
[![AUC-ROC](https://img.shields.io/badge/Referral%20AUC--ROC-0.9865-success.svg)](#experimental-results)
[![Sensitivity](https://img.shields.io/badge/Referral%20Sensitivity-95.52%25-brightgreen.svg)](#clinical-referral-triage--grade-2)

An **offline-capable, interpretable clinical decision-support system** built to automate **5-grade International Clinical Diabetic Retinopathy (ICDR)** grading and **high-sensitivity clinical referral triage** in resource-constrained rural eye-care camps.

By fusing a high-resolution ($456 \times 456$) **Dual-Stream EfficientNet-B5** ensemble (combining standard RGB fundus imagery with a custom 3-channel **GLPCSI** medical enhancement pipeline), **6-Fold Dihedral Test-Time Augmentation (TTA)**, and **Grad-CAM** lesion explainability inside a local Streamlit web application, the system operates **100% offline** with zero cloud latency or recurring API costs.

---

## Key Highlights & Performance ($N = 550$ Held-Out Test Set)

* **84.36% 5-Grade ICDR Accuracy** (`464 / 550` exact matches) and **0.9081 Quadratic Weighted Kappa (QWK)**—a **+7.27%** accuracy improvement over the best single-stream model.
* **95.52% Referral Sensitivity ($\ge$ Grade 2)** (`213 / 223` sight-threatening cases caught), **92.35% Specificity**, **96.79% Negative Predictive Value (NPV)**, and **0.9865 AUC-ROC**.
* **Early Lesion Sensitivity (+10.78% F1 on Mild DR):** Custom **GLPCSI** preprocessing boosts Grade 1 Mild F1 from `0.5714` (RGB) to `0.6792` by isolating subtle microaneurysms and dot hemorrhages.
* **100% Offline Execution & Visual Explainability:** Runs locally on standard camp laptops with real-time **Grad-CAM** lesion attention overlays to verify microaneurysms, hemorrhages, and hard exudates on the spot.

---

## System Architecture

```text
                       ┌──────────────────────────────────────────┐
                       │     Raw Retinal Fundus Image (APTOS)     │
                       └────────────────────┬─────────────────────┘
                                            │
                       ┌────────────────────▼─────────────────────┐
                       │   Deterministic Circular ROI Cropping    │
                       │       & Resizing to 456 × 456 px         │
                       └──────────┬────────────────────┬──────────┘
                                  │                    │
                 ┌────────────────▼──┐              ┌──▼────────────────┐
                 │  Stream A: RGB    │              │ Stream B: GLPCSI  │
                 │  (Natural Color   │              │  • L* CLAHE       │
                 │   & Exudates)     │              │  • Stretched G    │
                 └────────┬──────────┘              │  • Black Top-Hat  │
                          │                         └──┬────────────────┘
                 ┌────────▼──────────┐              ┌──▼────────────────┐
                 │  EfficientNet-B5  │              │  EfficientNet-B5  │
                 │  (Fine-Tuned)     │              │  (Fine-Tuned)     │
                 └────────┬──────────┘              └──┬────────────────┘
                          │                            │
                 ┌────────▼──────────┐              ┌──▼────────────────┐
                 │ 6-Fold Dihedral   │              │ 6-Fold Dihedral   │
                 │ TTA Probabilities │              │ TTA Probabilities │
                 │     (1 × 5)       │              │     (1 × 5)       │
                 └────────┬──────────┘              └──┬────────────────┘
                          └─────────────┬──────────────┘
                                        │ Concatenate (1 × 10 Meta-Features)
                          ┌─────────────▼──────────────┐
                          │   Multinomial Logistic     │
                          │ Regression Meta-Classifier │
                          └─────────────┬──────────────┘
                                        │
        ┌───────────────────────────────┼───────────────────────────────┐
        ▼                               ▼                               ▼
┌───────────────────┐         ┌───────────────────┐         ┌───────────────────┐
│  5-Grade ICDR     │         │  Clinical Triage  │         │     Grad-CAM      │
│ Severity (0 – 4)  │         │  (≥ Grade 2 Flag) │         │ Lesion Heatmaps   │
└───────────────────┘         └───────────────────┘         └───────────────────┘
```

### Why Dual-Stream Fusion (RGB + GLPCSI)?
1. **Stream A — Cropped RGB ($456 \times 456$):** Preserves natural chromatic cues essential for identifying bright yellow hard exudates, cotton-wool spots, and neovascularization in advanced Proliferative DR (Grade 4).
2. **Stream B — GLPCSI Feature Composite ($456 \times 456$):** A domain-specific 3-channel medical representation engineered to overcome uneven camera illumination and low red-lesion contrast:
   * **Channel 1 — CLAHE Lightness ($L^*$ in CIELAB):** Normalizes uneven illumination and peripheral vignetting across portable fundus cameras.
   * **Channel 2 — Contrast-Stretched Green Channel:** Maximizes blood vessel and red-lesion contrast where hemoglobin absorption peaks.
   * **Channel 3 — Black Top-Hat Morphological Transform:** Suppresses smooth background illumination to isolate tiny dark microaneurysms and dot hemorrhages.

---

## Dataset & Leak-Free Partitioning

Evaluated on the **APTOS 2019 Blindness Detection** dataset (`3,662` retinal fundus photographs graded on the 5-stage ICDR scale), partitioned using stratified, leak-free splits saved in `data/aptos2019/splits/`:

| ICDR Grade | Clinical Severity | Train (70%) | Validation (15%) | Held-Out Test (15%) | Total |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **Grade 0** | No Diabetic Retinopathy | 1,263 | 271 | 271 | 1,805 |
| **Grade 1** | Mild Non-Proliferative DR | 259 | 55 | 56 | 370 |
| **Grade 2** | Moderate Non-Proliferative DR | 699 | 150 | 150 | 999 |
| **Grade 3** | Severe Non-Proliferative DR | 135 | 29 | 29 | 193 |
| **Grade 4** | Proliferative DR (PDR) | 207 | 44 | 44 | 295 |
| **Total** | **All Classes** | **2,563** | **549** | **550** | **3,662** |

---

## Experimental Results

### 1. Progressive Architecture & Ablation Benchmark ($N = 550$ Test Set)

| Model Architecture | Input Stream | Resolution | Accuracy | QWK | Macro F1 | Key Findings |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| ResNet50 Baseline | RGB | $224 \times 224$ | 73.27% | — | 0.3236 | Collapsed on minority classes (0% F1 on Grades 1, 3, 4) |
| EfficientNet-B3 Transfer | RGB | $224 \times 224$ | 71.64% | — | 0.3220 | Missed Severe and Proliferative DR completely |
| EfficientNet-B5 Baseline | RGB | $224 \times 224$ | 71.09% | — | 0.4372 | Highest minority recall at low resolution |
| EfficientNet-B5 (Stream A) | RGB | $456 \times 456$ | 77.09% | 0.9095 | 0.6133 | High resolution lifted QWK > 0.90; strong Grade 4 F1 (`0.5205`) |
| EfficientNet-B5 (Stream B) | GLPCSI | $456 \times 456$ | 76.55% | 0.9085 | 0.6175 | **+10.78% F1 boost on Grade 1 Mild** (`0.6792` vs `0.5714`) |
| **Dual-Stream Stacking (6x TTA)** | **RGB + GLPCSI** | **$456 \times 456$** | **84.36%** | **0.9081** | **0.6762** | **+7.27% accuracy gain** over best single-stream model |

### 2. Clinical Referral Triage ($\ge$ Grade 2)

For rural screening camps, grades are mapped to an actionable binary referral decision (**Non-Referable:** Grades 0–1 vs. **Referable DR:** Grades 2–4):

| Clinical Metric | Score | Clinical Interpretation |
| :--- | :---: | :--- |
| **Sensitivity (Recall)** | **95.52%** | Correctly flags `213 / 223` referable patients for specialist care |
| **Specificity** | **92.35%** | Safely clears `302 / 327` healthy/mild patients without false alarm |
| **Negative Predictive Value (NPV)** | **96.79%** | High confidence when clearing non-referable patients |
| **Positive Predictive Value (PPV)** | **89.50%** | High precision among flagged specialist referrals |
| **AUC-ROC** | **0.9865** | Near-ceiling discriminative separation across thresholds |

---

## Repository Structure

```text
DiabeticRetinopathy/
├── app.py                              # Offline Streamlit clinical screening web app
├── main.py                             # Application entry point
├── requirements.txt                    # Python package dependencies
├── checkpoints/
│   ├── stacking_meta_clf.joblib        # Trained Multinomial Logistic Regression meta-classifier
│   └── ... (*.pth weights hosted via GitHub Releases)
├── data/
│   └── aptos2019/
│       ├── splits/                     # Leak-free train.csv, validation.csv, test.csv
│       └── sample_submission.csv
├── results/
│   ├── baseline/                       # ResNet50 224×224 metrics & confusion matrix
│   ├── efficientnet_b3_transfer/       # EfficientNet-B3 metrics & training history
│   ├── efficientnet_b5/                # Stream A (RGB 456×456) evaluation outputs
│   ├── efficientnet_b5_baseline/       # EfficientNet-B5 224×224 baseline outputs
│   ├── efficientnet_b5_glpcsi/         # Stream B (GLPCSI 456×456) evaluation outputs
│   ├── ensemble_improved/              # Clinical triage ROC curve & Grad-CAM comparisons
│   ├── final_stacking/                 # Final 84.36% stacking confusion matrix & metrics
│   ├── model_comparison/               # Cross-model benchmark plots
│   ├── transfer_learning/              # ResNet50 transfer learning outputs
│   └── visualizations/                 # GLPCSI channel decomposition & augmentation grids
└── src/
    ├── data_pipeline/                  # ROI cropping, GLPCSI transforms, dataset loaders
    ├── evaluation/                     # 6x TTA inference, stacking, triage metrics, Grad-CAM
    ├── models/                         # ResNet50, EfficientNet-B3, and EfficientNet-B5 definitions
    ├── training/                       # Training loops, focal/weighted loss, optimizers
    └── utils/                          # Environment-agnostic path configurations
```

---

## Local Installation & Offline Usage

### 1. Clone the Repository & Install Dependencies
```bash
git clone https://github.com/2300030602/DiabeticRetinopathy.git
cd DiabeticRetinopathy

python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download Trained Model Checkpoints
Because PyTorch `.pth` weight files exceed GitHub's 100 MB standard file limit, download the pretrained weights from the **[v1.0.0 Release](https://github.com/2300030602/DiabeticRetinopathy/releases/tag/v1.0.0)** of this repository and place them in their respective folders:
* `checkpoints/efficientnet_b5/best_efficientnet_b5.pth` *(Stream A — RGB 456×456)*
* `checkpoints/efficientnet_b5_glpcsi/best_efficientnet_b5.pth` *(Stream B — GLPCSI 456×456)*

*(Note: `checkpoints/stacking_meta_clf.joblib` is already included in the repository.)*

### 3. Launch the Offline Screening Application
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser. Once installed, the application runs **100% offline**—patient retinal images are processed locally without any internet connection.

---

## Reproducing Training & Evaluation

1. **Preprocess Images (RGB & GLPCSI at $456 \times 456$):**
   ```bash
   python src/data_pipeline/new_kaggle_preprocess.py
   ```
2. **Train Dual-Stream EfficientNet-B5 Models:**
   ```bash
   python src/training/train_efficientnet_b5.py
   ```
3. **Run 6-Fold Dihedral TTA, Stacking & Clinical Referral Evaluation:**
   ```bash
   python src/evaluation/export_final_stacking_results.py
   python src/evaluation/compute_clinical_referral.py
   ```
4. **Generate Grad-CAM Lesion Attention Maps:**
   ```bash
   python src/evaluation/generate_gradcam.py
   ```

---

## Team & Acknowledgments

* **Project Title:** Diabetic Retinopathy Screening for Rural Eye Care Camps
* **Project ID / Batch:** `AIML-02` | `BATCH01`
* **Department:** Department of Computer Science & Engineering (AIML), Koneru Lakshmaiah Education Foundation (KL University)
* **Dataset Attribution:** [APTOS 2019 Blindness Detection Dataset](https://www.kaggle.com/c/aptos2019-blindness-detection) (Asia Pacific Tele-Ophthalmology Society)