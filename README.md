Heart Failure Mortality Prediction:
- A machine learning classification model that predicts patient mortality risk based on clinical features from heart failure patients.

Overview:
- This project uses Logistic Regression to predict the likelihood of mortality in heart failure patients based on 12 clinical features. The model helps identify high-risk patients who may require additional medical intervention.
 
Dataset:
Source: Heart Failure Clinical Records Dataset
Size: 299 patient records
Features: 12 clinical variables including:
- Age
- Anaemia
- Creatinine phosphokinase
- Diabetes
- Ejection fraction
- High blood pressure
- Platelets
- Serum creatinine
- Serum sodium
- Sex
- Smoking status
- Time (follow-up period)
- Target Variable: DEATH_EVENT (binary: 0 = survived, 1 = deceased)

Methodology:
- Data Preprocessing
- No missing values detected in the dataset
- No duplicate records found
- Feature scaling applied using StandardScaler
- Scaler fitted only on training data to prevent data leakage
- Same scaler transformation applied to test data
- Stratified train-test split (80/20) to maintain class distribution
  
Model Training:
- Algorithm: Logistic Regression
- Max iterations: 1000
- Train-Test Split: 80/20 with stratification
- Scaling: StandardScaler for feature normalization
  
Results:
- Accuracy: 81.7%
- Precision (Mortality class): 79%
- Recall (Mortality class): 58%
  
Confusion Matrix:
Predicted
              Survive  Death
Actual Survive    38      3
       Death       8     11
       
Interpretation:
- True Negatives (38): Correctly predicted survivors
- False Positives (3): Predicted death but patient survived
- False Negatives (8): Predicted survival but patient died
- True Positives (11): Correctly predicted mortality
- The model correctly identifies 81.7% of cases overall. However, it has 58% recall for the mortality class, meaning it detects approximately 58% of patients who ultimately experience mortality.
  
Key Findings:
- Feature importance analysis (based on logistic regression coefficients) reveals which clinical factors have the strongest association with mortality outcomes. The model identifies patients at elevated risk, though the 58% recall
  suggests room for improvement in catching all high-risk cases.
  
Limitations & Important Notes:
- ⚠️ This model is for educational/research purposes only and is NOT suitable for clinical deployment.

Dataset Limitations:
- Small sample size (299 patients)
- Single-center data may not generalize to broader populations
- Temporal factors and treatment interventions not fully captured
  
Model Limitations:
- 58% recall means the model misses 42% of actual mortality cases
- In clinical settings, missing high-risk patients (false negatives) could have serious consequences
- Would require extensive validation, regulatory approval, and integration with clinical workflows before any real-world application
  
Ethical Considerations:
- Healthcare predictions require careful consideration of bias, fairness, and clinical context
- This model should never replace clinical judgment or be used in isolation for medical decisions
  
Future Improvements:
- Class balancing techniques (SMOTE, class weights) to improve recall for minority class
- Threshold tuning to optimize trade-off between precision and recall based on clinical priorities
- Ensemble methods (Random Forest, XGBoost) for potentially better performance
- Feature engineering to capture interactions between clinical variables
- Cross-validation for more robust performance estimation
- External validation on independent datasets
  
Technologies Used:
- Python
- pandas, numpy
- scikit-learn
- matplotlib, seaborn

Visualizations:
- Feature importance (logistic regression coefficients)
- Confusion matrix heatmap
  
How to Run:
- pip install pandas numpy scikit-learn matplotlib seaborn
- python heart_failure_prediction.py

Acknowledgments:
- Dataset source: [UCI Machine Learning Repository / Kaggle - Heart Failure Clinical Records]
- Disclaimer: This project demonstrates machine learning classification techniques for educational purposes. It is not intended for, nor should it be used in, actual clinical decision-making.
