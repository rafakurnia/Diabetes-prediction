# Diabetes Prediction - Machine Learning Project

## 📋 Daftar Isi
- [Overview](#overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Contact](#contact)

---

## 📌 Overview

Diabetes Prediction adalah proyek machine learning untuk memprediksi risiko diabetes berdasarkan data kesehatan pasien. Model ini dilatih menggunakan PIMA Indian Diabetes Dataset dengan tujuan memberikan early screening tool yang dapat diakses oleh publik.

Key Features
- ✅ 12 algoritma ML ditest dan dibandingkan
- ✅ Hyperparameter tuning dengan GridSearch & Optuna
- ✅ Handling class imbalance dengan SMOTE
- ✅ Interactive Streamlit web application
- ✅ Comprehensive evaluation & validation

Disclaimer ⚠️ Model ini hanya untuk tujuan skriningedukasi. BUKAN untuk diagnosis klinis. Selalu konsultasikan dengan profesional kesehatan.

---

## 📊 Dataset

Sumber PIMA Indian Diabetes Dataset (UCI Machine Learning Repository)

Statistik
 Aspek  Detail 
---------------
 Total Samples  768 
 Total Features  8 
 Target Classes  2 (Diabetes  No Diabetes) 
 Class Distribution  65% No Diabetes, 35% Diabetes 
 Missing Values  0 (tapi ada suspicious 0 values) 
 Train-Test Split  70% train, 30% test 

Features
1. Pregnancies - Jumlah kehamilan
2. Glucose - Konsentrasi glukosa plasma (mgdL)
3. BloodPressure - Tekanan darah diastolik (mm Hg)
4. SkinThickness - Ketebalan lipatan kulit trisep (mm)
5. Insulin - Tingkat insulin serum (mu Uml)
6. BMI - Body Mass Index
7. DiabetesPedigreeFunction - Riwayat keluarga diabetes
8. Age - Usia pasien (tahun)

---

## 🔬 Methodology

### 1. Data Preprocessing
```
Raw Data (768 samples)
    ↓
Imputation (handle 0 values dengan median)
    ↓
Outlier Treatment (IQR method)
    ↓
SMOTE (balance class 65-35 → 50-50)
    ↓
Feature Scaling (StandardScaler)
    ↓
Train-Test Split (70-30, stratified)
    ↓
Ready for Modeling
```

Teknik yang digunakan
- Missing Values Median imputation untuk zero values
- Outliers IQR method untuk cap extreme values
- Class Imbalance SMOTE (Synthetic Minority Over-sampling Technique)
- Scaling StandardScaler untuk normalize features

### 2. Model Development

12 Algoritma Ditest
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting
5. XGBoost
6. LightGBM
7. SVM (Support Vector Machine)
8. KNeighbors Classifier
9. Naive Bayes
10. AdaBoost ⭐ BEST MODEL
11. Neural Network (MLP)
12. Deep Neural Network

### 3. Hyperparameter Tuning

Teknik
- GridSearchCV 192 kombinasi, 10-fold cross-validation
- Optuna 50 trials, Bayesian optimization
- Metrics F1-Score (balanced metric untuk imbalanced data)

Best Parameters (AdaBoost)
```python
{
    'n_estimators' 200,
    'learning_rate' 1.0,
    'max_depth' 4,
    'min_samples_split' 5
}
```

### 4. Model Evaluation

Cross-Validation 10-fold CV untuk ensure model stability
Metrics Accuracy, Precision, Recall, F1-Score, AUC-ROC
Validation Train vs Test comparison untuk detect overfitting

---

## 📈 Results

### Final Model Performance

AdaBoost (Optuna Tuned)
 Metric  Value 
---------------
 Accuracy  75.32% 
 Precision  65.79% 
 Recall  61.73% 
 F1-Score  0.6369 
 AUC-ROC  79.90% 

### Confusion Matrix
```
                    Predicted Negative  Predicted Positive
Actual Negative            124                    26
Actual Positive             31                    50
```

Interpretasi
- ✅ True Negatives 124 (correctly identified non-diabetes)
- ⚠️ False Positives 26 (unnecessary alarms)
- ❌ False Negatives 31 (MISSED CASES - High Risk!)
- ✅ True Positives 50 (correctly identified diabetes)

### Model Comparison

Top 5 Models
 Rank  Model  Accuracy  F1-Score 
---------------------------------
 1  AdaBoost  76.19%  0.6259 
 2  SVM  75.32%  0.6069 
 3  KNN  74.89%  0.6133 
 4  Neural Network  74.89%  0.6463 
 5  XGBoost  74.46%  0.6040 

---



## 🚀 Usage

### Run Streamlit Application (Recommended)

```bash
streamlit run deploy_streamlitapp.py
```

Akses `httplocalhost8501`

Features
- 🔮 Tab Prediksi - Input data pasien & dapatkan prediksi
- 📊 Tab Info Model - Lihat detail model & metrics
- 📚 Tab Bantuan - FAQ & disclaimer

### Run FastAPI Server (Alternative)

```bash
python deploy_fastapimain.py
```

Akses `httplocalhost8000docs`

API Endpoints
- `GET ` - Info API
- `GET health` - Health check
- `POST predict` - Single prediction
- `POST batch_predict` - Multiple predictions

---


## 📊 Model Usage Example

```python
import joblib
import numpy as np

# Load model
model_package = joblib.load('modelsdiabetes_model_package.pkl')
model = model_package['model']
scaler = model_package['scaler']

# Prepare data
features = np.array([[
    6,      # Pregnancies
    148,    # Glucose
    72,     # BloodPressure
    35,     # SkinThickness
    0,      # Insulin
    33.6,   # BMI
    0.627,  # DiabetesPedigreeFunction
    50      # Age
]])

# Scale & predict
features_scaled = scaler.transform(features)
probability = model.predict_proba(features_scaled)[0]

print(fNo Diabetes {probability[0].2%})
print(fDiabetes {probability[1].2%})
```

---

## ⚠️ Limitations

### Known Issues
1. High False Negative Rate 31 kasus diabetes terlewat di test set
2. Low Probability Output Model sering output probability rendah (0.1-0.3)
3. Moderate Accuracy 75% accuracy tidak sempurna
4. Class Imbalance Effect Meski pakai SMOTE, model masih bias

### Important Disclaimers
- ❌ NOT for clinical diagnosis
- ❌ NOT a substitute for professional medical advice
- ⚠️ Use only for screeningawareness purposes
- ⚠️ Always consult healthcare professionals
- ⚠️ High false negative risk - cannot rely on negative predictions

---

## 🎓 Key Learnings

1. Class Imbalance Challenge
   - SMOTE membantu tapi bukan silver bullet
   - Perlu careful threshold adjustment

2. Hyperparameter Tuning
   - GridSearch vs Optuna trade-off
   - Diminishing returns after certain point

3. Production Considerations
   - Train vs Test gap penting diperhatikan
   - Model uncertainty perlu ditangani dengan baik

4. Healthcare ML Challenges
   - False negatives lebih berbahaya dari false positives
   - Perlu domain expert validation

5. Model Evaluation
   - Single metric (accuracy) tidak cukup
   - Perlu multiple metrics untuk comprehensive evaluation

---

## 🚀 Future Improvements

### Short Term
- [ ] Try Neural Networks (target 85%+ accuracy)
- [ ] Ensemble multiple models
- [ ] Cost-sensitive learning (penalize false negatives)
- [ ] Advanced feature engineering

### Medium Term
- [ ] Collect more diverserecent data
- [ ] Domain expert consultation
- [ ] Real-world validation
- [ ] Mobile app development

### Long Term
- [ ] Integration dengan healthcare systems
- [ ] Continuous model monitoring
- [ ] Privacy & security enhancements
- [ ] Production deployment

---

## 📚 References

- Dataset [PIMA Indian Diabetes Dataset - Kaggle](httpswww.kaggle.comucimlpima-indians-diabetes-database)
- Framework 
  - [Scikit-learn](httpsscikit-learn.org)
  - [Streamlit](httpsstreamlit.io)
  - [Optuna](httpsoptuna.org)
- Libraries NumPy, Pandas, Plotly, imbalanced-learn

---

## 👨‍💻 Author

[Nama Anda]
- GitHub [@rafakurnia](https://github.com/rafakurnia)
- LinkedIn [Muhammad Rafa Kurnia](https://www.linkedin.com/in/rafakrn)
- Email rafakurnia2006@gmail.com

---


## ⭐ Show Your Support

If this project helped you, please consider giving it a star! ⭐

---

Last Updated January 2025  
Status ✅ Completed (Educational Project)
