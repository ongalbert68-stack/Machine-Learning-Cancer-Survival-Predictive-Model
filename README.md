# 🫀 Heart Disease Classification & Risk Prediction

An end-to-end Machine Learning project implemented in Python to analyze medical data and predict the presence of heart disease in patients based on clinical features.

---

## 📌 Project Overview
Heart disease is one of the leading causes of morbidity globally. Early detection through predictive analytics can assist medical professionals in making timely clinical decisions. 

This project explores clinical parameters (such as age, chest pain type, blood pressure, cholesterol, and maximum heart rate) to train and evaluate supervised Machine Learning classifiers—specifically **Support Vector Machines (SVM)**, **Naive Bayes (GaussianNB)**, and **K-Nearest Neighbors (KNN)**—to predict patient heart disease outcomes.

---

## 📊 Dataset Description
The dataset contains **303 patient records** with **14 key clinical features**:

| Feature | Description |
| :--- | :--- |
| `age` | Age of the patient in years |
| `sex` | Sex (1 = male, 0 = female) |
| `cp` | Chest pain type (0–3) |
| `trestbps` | Resting blood pressure (in mm Hg on admission to the hospital) |
| `chol` | Serum cholesterol in mg/dl |
| `fbs` | Fasting blood sugar > 120 mg/dl (1 = true; 0 = false) |
| `restecg` | Resting electrocardiographic results (0–2) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (1 = yes; 0 = no) |
| `oldpeak` | ST depression induced by exercise relative to rest |
| `slope` | The slope of the peak exercise ST segment (0–2) |
| `ca` | Number of major vessels (0–4) colored by flourosopy |
| `thal` | Thalassemia type (0 = null, 1 = fixed defect, 2 = normal, 3 = reversible defect) |
| **`target`** | **Diagnosis of heart disease (1 = presence, 0 = absence)** |

---

## 🔄 Workflow & Pipeline

1. **Exploratory Data Analysis (EDA):**
   * Examined data shape, data types, missing values, and unique feature distributions.
   * Visualized feature distributions and identified statistical outliers using `matplotlib` boxplots.
   * Computed correlation matrices to quantify relationships between clinical features and the target variable.

2. **Data Cleaning & Preprocessing:**
   * Handled duplicate entries.
   * Implemented custom IQR-based functions to evaluate and filter statistical outliers across clinical features.
   * Feature scaling using `StandardScaler` to normalize feature ranges for distance-sensitive algorithms.

3. **Feature Selection:**
   * Utilized `SelectKBest` with ANOVA F-test (`f_classif`) to rank and extract the top predictive features (e.g., `exang`, `cp`, `oldpeak`, `thalach`, `ca`).

4. **Model Training & Hyperparameter Tuning:**
   * Evaluated multiple split ratios (80/20 and 70/30 train-test splits).
   * Applied `GridSearchCV` across 5-fold cross-validation to tune hyperparameters for:
     * **Support Vector Classifier (SVC)** (kernel, $C$, $\gamma$)
     * **Gaussian Naive Bayes** (`var_smoothing`)
     * **K-Nearest Neighbors (KNN)** ($n$-neighbors, weight functions, distance metrics)

---

## 📈 Model Performance & Results

Comparing model accuracy across top selected features (80/20 train-test split):

| Model | Top Features ($k$) | Test Accuracy |
| :--- | :---: | :---: |
| **Support Vector Machine (SVM)** | **8** | **~88.5%** |
| **Naive Bayes (GaussianNB)** | **8** | **~86.8%** |
| **K-Nearest Neighbors (KNN)** | **8** | **~85.2%** |

*Key Insights:*
* **SVM** achieved the highest overall accuracy and balanced precision/recall metrics when optimized with RBF kernel and scaled 8-feature subsets.
* Features like exercise-induced angina (`exang`), chest pain type (`cp`), and ST depression (`oldpeak`) proved to be among the strongest statistical predictors of heart disease presence.

---

## 🛠️ Tech Stack & Dependencies

* **Language:** Python 3.10+
* **Data Manipulation & Analysis:** `pandas`, `numpy`
* **Visualization:** `matplotlib`
* **Machine Learning & Preprocessing:** `scikit-learn` (`StandardScaler`, `SelectKBest`, `GridSearchCV`, `SVC`, `GaussianNB`, `KNeighborsClassifier`)

---

## 🚀 How to Run

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/heart-disease-prediction.git](https://github.com/your-username/heart-disease-prediction.git)
   cd heart-disease-prediction
