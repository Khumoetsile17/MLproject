import os
import sys
import pickle

from sklearn.metrics import r2_score
from src.exception import CustomException
from src.logger import logging

import numpy as np
import pandas as pd

def save_object(file_path, obj):
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)

    except Exception as e:
        raise CustomException(e, sys)

def evaluate_model(X_train, y_train, X_test, y_test, models):
    try:
        report = {}

        for model_name, model in models.items():

            # Train the model
            model.fit(X_train, y_train)

            # Predict training and testing data
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)

            # Calculate R2 scores
            train_model_score = r2_score(y_train, y_train_pred)
            test_model_score = r2_score(y_test, y_test_pred)

            # Log both scores
            logging.info(
                f"{model_name} | "
                f"Training R2: {train_model_score:.4f} | "
                f"Testing R2: {test_model_score:.4f}"
            )

            # Store testing R2 for model selection
            report[model_name] = test_model_score

        return report

    except Exception as e:
        raise CustomException(e, sys)