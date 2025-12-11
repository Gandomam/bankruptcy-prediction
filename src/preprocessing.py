import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

class DataPreprocessor(BaseEstimator, TransformerMixin):
    """
    A class to handle missing values, scaling, and handling class imbalance.
    """
    def __init__(self, handle_imbalance= True):
        self.imputer = SimpleImputer(strategy='median')
        self.scaler = StandardScaler()
        self.handle_imbalance = handle_imbalance
        
    def fit(self, X):
        """Fits the imputer and scaler to the data."""
        self.imputer.fit(X)
        self.scaler.fit(X)
        return self

    def transform(self, X) :
        """Applies transformations to the data."""
        X_imputed = self.imputer.transform(X)
        X_scaled = self.scaler.transform(X_imputed)
        return X_scaled

    def fit_resample(self, X):
        """
        Applies SMOTE to handle class imbalance strictly on training data.
        Returns resampled X and y.
        """
        if self.handle_imbalance:
            # Using SMOTE (Synthetic Minority Over-sampling Technique)
            smote = SMOTE(random_state=42)
            X_res, y_res = smote.fit_resample(X, y)
            return X_res, y_res
        return X, y