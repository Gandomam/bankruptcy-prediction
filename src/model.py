from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV

def build_model(model_type: str = 'xgboost'):
  
    if model_type == 'rf':
        return RandomForestClassifier(
            n_estimators=200, 
            max_depth=10, 
            class_weight='balanced', 
            random_state=42
        )
    elif model_type == 'xgboost':
        # scale_pos_weight is crucial for imbalanced datasets
        return XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            eval_metric='logloss',
            scale_pos_weight=10, 
            use_label_encoder=False,
            random_state=42
        )
    else:
        raise ValueError("Invalid model type. Choose 'xgboost' or 'rf'.")