<div align="center">
  <img src="hero-image.png" alt="SynthIQ AI Chemistry Laboratory" width="800"/>

  # ⚗️ SynthIQ

  **An advanced Machine Learning Chemistry Dashboard designed to predict complex reaction outcomes instantly.**

  [![Accuracy](https://img.shields.io/badge/Model_Accuracy-~80%25-brightgreen.svg)](#)
  [![Reactions](https://img.shields.io/badge/Trained_On-6324_Reactions-blue.svg)](#)
  [![UI](https://img.shields.io/badge/UI-Vanilla_JS/CSS-purple.svg)](#)
  [![ML](https://img.shields.io/badge/Core-RandomForest_Classifier-orange.svg)](#)
</div>

---

## 🔬 Overview

**SynthIQ** bridges the gap between computational machine learning and interactive web applications. It utilizes a robust **Random Forest Classifier** trained on over 6,300 real experimental reactions to accurately predict 8 key parameters for both Organic and Inorganic reactions.

Gone are the days of manual lookup tables—SynthIQ provides a stunning, high-performance web dashboard (featuring pure Vanilla JavaScript and CSS glassmorphism) that brings your AI chemistry models to life in a browser.

---

## ✨ Extraordinary Features

*   **🔒 Intelligent Authentication:** Premium glassmorphic role-based login system for students, PIs, and researchers.
*   **⚡ Instantaneous Predictions:** Select your reactants and get an optimized prediction instantly—no backend server delays!
*   **📊 8 Feature-Engineered Outputs:**
    *   🧫 **Substrate Product**
    *   🔗 **Optimal Ligand**
    *   🧪 **Solvent Selection**
    *   🧬 **Reagent**
    *   🌡️ **Temperature Range** (Low / Medium / High)
    *   🔵 **Pressure Range** (Low / Medium / High)
    *   ⚗️ **pH Nature** (Acidic / Neutral / Basic)
    *   📈 **Optimized Yield** (≥ 80%)
*   **🤖 ChemBot Integration:** A built-in AI chatbot widget to assist users with domain knowledge, how-tos, and model specifications.
*   **🌊 Fluid UX/UI:** Staggered entrance animations, seamless page sliding, dynamic micro-interactions, and beautiful particle background effects.

---

## 🧬 Chemistry Domains Supported

### 1. Organic Reactions (`Organic_dataset.xlsx`)
Trained on **5,760 Suzuki Cross-Coupling reactions**. Predicts optimal phosphine ligands (like P(tBu)₃, AmPhos), bases, solvents, and optimal heating parameters for joining aryl halides with boronic acids via Pd(OAc)₂ catalysis.

### 2. Inorganic Reactions (`inorganic_dataset.xlsx`)
Trained on **564 Ionic Exchange reactions**. Accurately maps optimal catalysts (Pt, Fe), bases, and aqueous/alcoholic solvent systems for metal-halide ionic exchanges.

---

## 🚀 How to Run

Because the application logic, prediction engine, and datasets have been elegantly compiled into a pure client-side architecture, **no backend setup is required!**

1. Clone or download the repository.
2. Navigate to the project directory.
3. Simply double-click `index.html` to launch SynthIQ in your web browser.

---

## 📂 Project Structure

```text
Synth_IQ-main/
│
├── index.html                  # Main application entry (Login, Dashboard, Predictor)
├── css/
│   └── styles.css              # Custom styling, animations, and glassmorphism UI
├── js/
│   ├── app.js                  # App state, animations, chatbot, and UI logic
│   └── data.js                 # Refactored ML prediction lookup engine
│
├── hero-image.png              # AI-generated premium dashboard background graphic
│
├── ML_project_organic.ipynb    # Original Jupyter Notebook (RandomForest training)
├── ML_project_inorganic.ipynb  # Original Jupyter Notebook (RandomForest training)
├── Organic_dataset.xlsx        # Raw Organic reaction training data
└── inorganic_dataset.xlsx      # Raw Inorganic reaction training data
```

---

## 🧠 The Machine Learning Pipeline

The prediction logic powering `data.js` originates directly from the Python Jupyter notebooks included in this repository. The pipeline:
1. Processed raw `.xlsx` datasets.
2. Engineered features (categorizing continuous variables like Temperature into Low/Medium/High).
3. Trained a `RandomForestClassifier` targeting ~80% validation accuracy.
4. Exported mapping logic directly into JavaScript for lightning-fast client-side execution.

---

<div align="center">
  <i>"Predict Chemical Reactions Instantly."</i><br>
  <b>Built for the Future of Computational Chemistry.</b>
</div>
