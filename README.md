# Ahmed Abdelkader

**Data Scientist & AI Developer** — building end-to-end machine learning pipelines across computer vision, NLP, speech recognition, and predictive modeling.

🔗 [github.com/Ahmedsolia](https://github.com/Ahmedsolia/) &nbsp;|&nbsp; 📧 ahmedabdelkadersolia@gmail.com &nbsp;|&nbsp; 💼 [linkedin.com/in/ahmedsolia](https://www.linkedin.com/in/ahmedsolia/)

---

## Professional Summary

I am a Computer Science undergraduate at Egypt-Japan University of Science & Technology (E-JUST), specializing in Data Science and AI. My work spans the full ML lifecycle — from raw data preprocessing and feature engineering through model architecture design, rigorous evaluation, and deployment. I focus on applying deep learning, classical ML, and signal processing to real-world problems in medical imaging, speech recognition, and environmental forecasting, with a strong emphasis on reproducibility, quantified outcomes, and clean engineering.

---

## Projects

---

🔹 **Arabic Speech Recognition System — Fine-tuned Whisper**

**The Objective:**
Fine-tune a pre-trained transformer-based ASR model on Arabic speech data to produce a deployable, high-accuracy transcription system capable of handling dialectal variation and noisy audio.

**Tech Stack:**
Python, PyTorch, HuggingFace Transformers, Whisper-small, Seq2SeqTrainer, SpecAugment, Streamlit, Arabic Speech Corpus

**My Approach:**
- Fine-tuned OpenAI Whisper-small with full weight unfreezing, gradient checkpointing, cosine learning rate scheduling, and early stopping; optimized directly against WER and CER as primary training metrics.
- Engineered a comprehensive Arabic text normalization pipeline: Buckwalter-to-Arabic script conversion, diacritics removal, alif/ya/ta-marbuta normalization, and SpecAugment-based audio augmentation to improve robustness across dialectal variation and recording conditions.
- Deployed the trained model as an interactive Streamlit application supporting real-time transcription from both live microphone input and uploaded audio files.

**Key Outcomes:**
- **WER: 10.1%** and **CER: 3.2%** on the Arabic Speech Corpus test set.
- Fully deployed end-to-end transcription interface accessible via Streamlit.

---

🔹 **Brain Tumor MRI Classification — Hybrid CV Pipeline**

**The Objective:**
Develop a robust, multi-class MRI classification system to distinguish between four brain tumor categories — Glioma, Meningioma, Pituitary, and No Tumor — using a hybrid feature fusion strategy combining deep CNN embeddings with handcrafted texture descriptors.

**Tech Stack:**
Python, PyTorch, Scikit-learn, VGG16, ResNet50, SVM, GLCM, PCA, OpenCV, CLAHE, Butterworth Filter, Median Filter

**My Approach:**
- Benchmarked VGG16 and ResNet50 as frozen feature extractors; fused ResNet50 deep features with GLCM texture descriptors (capturing contrast, correlation, energy, and homogeneity), then applied PCA for dimensionality reduction before training a final SVM classifier.
- Implemented a multi-stage MRI preprocessing pipeline: Median Filtering for speckle noise removal, linear Contrast Stretching to expand the 8-bit dynamic range, CLAHE (8×8 tiles, clipLimit=2.0) for local contrast enhancement, and a Butterworth Low-Pass Filter for frequency-domain smoothing.
- Performed systematic ablation across feature combinations (deep-only, GLCM-only, fused) to confirm that ResNet50 + GLCM + PCA consistently outperformed all single-source baselines.

**Key Outcomes:**
- **Accuracy: 87.06%** across all four tumor classes.
- **Cohen's Kappa: 0.8275** — indicating strong agreement beyond chance on a clinically meaningful classification task.

---

🔹 **Solar PV Power Forecasting — Aswan, Egypt**

**The Objective:**
Build a data-driven predictive model for solar photovoltaic power output using meteorological sensor data from Aswan, Egypt, addressing the challenge of climate-change-driven concept drift in historical weather-to-power correlations.

**Tech Stack:**
Python, Scikit-learn, Pandas, NumPy, SciPy, Decision Tree, KNN, Naive Bayes, PCA, SVD, LDA, Matplotlib, Seaborn

**My Approach:**
- Developed parallel regression and classification pipelines (Decision Tree, KNN, Naive Bayes) on 398 meteorological records (temperature, dew point, humidity, wind, pressure); applied temperature and solar output binning to enable both continuous forecasting and categorical output level prediction.
- Applied three dimensionality reduction techniques — PCA (79.75% variance retained), SVD (94.58% variance retained), and LDA (~79.7% class-discriminatory variance captured) — and validated feature significance using one-way ANOVA F-tests and Chi-Square association analysis (p < 0.05).
- Structured the study around the concept drift problem in Egypt's evolving climate, providing a reproducible data science lifecycle from statistical EDA through model validation.

**Key Outcomes:**
- **Best Regressor (Decision Tree): R² = 0.79** on held-out test data.
- **Best Classifier (Decision Tree): 61% accuracy** on categorical solar output levels.
- Statistically confirmed significant association between temperature category and solar output category (Chi-Square, p < 0.05).

---

🔹 **Diabetes Prediction Model**

**The Objective:**
Build an accurate, reproducible diabetes prediction pipeline on a large-scale clinical dataset, identifying the highest-impact health indicators and delivering a well-tuned classification model with strong generalization.

**Tech Stack:**
Python, Scikit-learn, Pandas, NumPy, Logistic Regression, Ensemble Methods, GridSearchCV, Matplotlib, Seaborn

**My Approach:**
- Conducted thorough EDA and feature selection on ~100,000 samples (15 features) from the Pima Indians Diabetes Dataset, identifying the most predictive clinical indicators prior to modeling.
- Applied GridSearchCV to systematically optimize key hyperparameters — `max_depth`, `n_estimators`, and `learning_rate` — across ensemble model configurations using cross-validated performance.
- Delivered a clean, end-to-end reproducible workflow: data cleaning, EDA, Logistic Regression baseline, ensemble model training, hyperparameter tuning, and full performance reporting.

**Key Outcomes:**
- **Accuracy: 85%** on the held-out test set after hyperparameter tuning.
- **F1-Score: 0.84** — demonstrating strong precision-recall balance on an imbalanced clinical dataset.

---

🔹 **Data-Driven Financial Sales Analysis**

**The Objective:**
Perform a comprehensive exploratory analysis on a large global financial sales dataset to surface actionable pricing, discount, and regional strategy insights from raw transactional data.

**Tech Stack:**
Python, Pandas, Matplotlib, Seaborn, Plotly, Feature Engineering, EDA

**My Approach:**
- Conducted end-to-end EDA on 5,000+ global financial sales records: data cleaning, type normalization, and feature engineering to derive profitability and discount-sensitivity metrics.
- Built multi-dimensional visualizations using Matplotlib, Seaborn, and Plotly to map revenue seasonality, regional performance distribution, and the relationship between discount depth and profit margin.
- Isolated the key drivers of profitability through segmented analysis across time, region, and discount tier.

**Key Outcomes:**
- Identified strong **seasonal revenue peaks in October–December** as the highest-performing sales window.
- Demonstrated a **~15% profitability increase** in low/no-discount pricing scenarios — directly actionable for pricing strategy optimization.
- Flagged **France and Germany** as the top-performing markets, providing a data-backed foundation for regional sales allocation decisions.

---

🔹 **Multi-Model Epileptic Seizure Prediction** *(In Progress)*

**The Objective:**
Develop a robust, multi-architecture seizure prediction pipeline on clinical EEG data, enabling systematic comparison of deeply learned feature representations across six distinct neural network models.

**Tech Stack:**
Python, PyTorch, CNN, LSTM, Conformer, SVM, CHB-MIT EEG Dataset, EEG+ECG Fusion, Signal Processing, Bandpass Filtering

**My Approach:**
- Structured raw EEG signals from the CHB-MIT dataset across 5 standard frequency bands (Delta, Theta, Alpha, Beta, Gamma) and developed two parallel dataset variants: EEG-only and fused EEG+ECG, enabling controlled multi-modal experimentation.
- Implementing 6 distinct neural network architectures, including a Complex Hybrid (CNN + LSTM + Conformer) designed to simultaneously capture local frequency patterns (CNN), long-term temporal dependencies (LSTM), and global sequence context (Conformer).
- Architecting a downstream SVM validation stage fed by penultimate dense-layer embeddings extracted from each trained network — stripping classification probabilities to isolate and compare the quality of learned feature representations across all model variants.

**Key Outcomes:**
- *(In Progress)* — dual-modality dataset pipeline and model architectures under active development; final WER, F1, and cross-model SVM classification benchmarks pending completion.

---

## Experience

### AI & Data Science Intern — Digital Egypt Pioneers Initiative (DEPI)
*Jun 2025 – Dec 2025 | Remote*

A 6-month intensive industry program with a primary focus on **Data Engineering and Exploratory Data Analysis**. Key contributions included:

- Designed and automated data cleaning, preprocessing, and validation pipelines in Python and SQL, ensuring high-quality structured datasets for downstream ML workflows.
- Performed comprehensive EDA on the graduation project dataset, applying statistical analysis and feature engineering to surface actionable insights from raw data.
- Built interactive visualizations using Matplotlib, Seaborn, and Power BI to communicate key KPIs and analytical findings to stakeholders.

### Machine Learning Intern — GTC
*2025*

- Implemented and evaluated supervised and unsupervised ML models using Scikit-learn across classification and regression tasks, reinforcing practical understanding of algorithm selection, training pipeline design, and model evaluation.

---

## Education

**Egypt-Japan University of Science & Technology (E-JUST)**
B.Sc. in Computer Science | GPA: 3.34 / 4.0 | Sept 2023 – Present

*Relevant Coursework: Intelligent Systems, Mathematics of Data Science, Probability & Statistics, Data Structures & Algorithms, Signal Processing, Software Engineering*

---

## Technical Skills

| Category | Skills |
|---|---|
| **Languages** | Python, C++, SQL |
| **ML / DL Frameworks** | Scikit-learn, PyTorch, TensorFlow, Keras |
| **Deep Learning** | CNNs, RNNs, LSTMs, Transformers, VGG16, ResNet50, Whisper, Transfer Learning |
| **NLP & Speech** | ASR, Fine-tuning, Text Normalization, WER/CER Evaluation, Seq2Seq Training |
| **Computer Vision** | Image Classification, Segmentation (CLAHE/Otsu), Medical Imaging, Feature Fusion |
| **Data Science** | Pandas, NumPy, SciPy, Feature Engineering, PCA, SVD, LDA, GridSearchCV, Statistical Analysis |
| **Visualization & Tools** | Matplotlib, Seaborn, Plotly, Power BI, Git, Streamlit, HuggingFace Hub, Google Colab |

---

*Last updated: 2025*
