import os
import sys
import pickle

from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV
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

def evaluate_model(X_train, y_train, X_test, y_test, models,param):
    try:
        report = {}

        for model_name, model in models.items():

            para = param[model_name]
           # gs = GridSearchCV(model, para, cv=3)
            gs = GridSearchCV(
                estimator=model,
                param_grid=para,
                cv=3,
                scoring='r2',
                error_score='raise'
            )   
            gs.fit(X_train, y_train)  


            model.set_params(**gs.best_params_)  # Set the model's parameters to the best found by GridSearchCV
            model.fit(X_train, y_train)  # Fit the model with the best parameters on the training data


            # Train the model
            # model.fit(X_train, y_train)

            # Predict training and testing data
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)

            # Calculate R2 scores
            train_model_score = r2_score(y_train, y_train_pred)
            test_model_score = r2_score(y_test, y_test_pred)

            # Log both R2 scores
            logging.info(
                f"{model_name} | "
                f"Training R2: {train_model_score:.4f} | "
                f"Testing R2: {test_model_score:.4f}"
            )


            #log the best hyperparameters
            logging.info(
                f"{model_name} | "
                f"Best Parameters: {gs.best_params_} | "
                f"Best CV R2: {gs.best_score_:.4f} | "
                f"Training R2: {train_model_score:.4f} | "
                f"Testing R2: {test_model_score:.4f}"
            )



            # Store testing R2 for model selection
            # report[model_name] = test_model_score

            #Since now im using cross-validation, it's better to select the best model using cross-validation R², then evaluate it on the testing dataset.
            report[model_name] = gs.best_score_


        return report

    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path):
    try:
        with open(file_path, "rb") as file_obj:
            return pickle.load(file_obj)

    except Exception as e:
        raise CustomException(e, sys)