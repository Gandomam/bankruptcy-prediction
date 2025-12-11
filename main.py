import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from src.preprocessing import DataPreprocessor
from src.model import build_model
from src.evaluation import plot_confusion_matrix, plot_roc_curve, plot_feature_importance
import os

os.chdir(r'C:\Users\Gandom\bankruptcy-prediction')

DATA_PATH = 'data/raw/data.csv' 
TARGET_COL = 'Bankrupt?'

def main():
    print(" Starting Bankruptcy Prediction Pipeline...")
    
    # 1. Load Data
    try:
        df = pd.read_csv(DATA_PATH)
        print(f" Data loaded successfully. Shape: {df.shape}")
    except FileNotFoundError:
        print(" Error: Data file not found. Please verify the path in README.")
        return

    # 2. Split Data
    X = df.drop(TARGET_COL, axis=1)
    y = df[TARGET_COL]
    
    # Cleaning column names 
    X.columns = X.columns.str.strip()
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 3. Preprocessing & Resampling
    preprocessor = DataPreprocessor(handle_imbalance=True)
    
    preprocessor.fit(X_train)
    X_train_processed = preprocessor.transform(X_train)
    
    # Apply SMOTE only on training data
    X_train_resampled, y_train_resampled = preprocessor.fit_resample(X_train_processed, y_train)
    
    # Transform test data (Do NOT resample test data)
    X_test_processed = preprocessor.transform(X_test)
    
    # 4. Model Training
    print(" Training the XGBoost model...")
    model = build_model(model_type='xgboost')
    model.fit(X_train_resampled, y_train_resampled)
    
    # 5. Evaluation
    print(" Evaluating model performance...")
    y_pred = model.predict(X_test_processed)
    y_prob = model.predict_proba(X_test_processed)[:, 1]
    
    print("\n" + "="*40)
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")
    print("="*40)

# Generate Visual Reports
    try:
        # Create reports folder if it doesn't exist
        if not os.path.exists('reports'):
            os.makedirs('reports')
            
        plot_confusion_matrix(y_test, y_pred)
        print(" Confusion Matrix plot saved to reports/confusion_matrix.png")
        
        plot_roc_curve(y_test, y_prob)
        print(" ROC Curve plot saved to reports/roc_curve.png")

        plot_feature_importance(model, X.columns.tolist(), top_n=10)
        print(" Feature Importance plot saved to reports/feature_importance.png")
        
    except Exception as e:
        print(f" Warning: Could not generate plots. Ensure 'matplotlib' and 'seaborn' are installed.")
if __name__ == "__main__":
    main()


    