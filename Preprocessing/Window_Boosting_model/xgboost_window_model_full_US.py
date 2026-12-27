# The nationwide window (glass type) classifier: trained on every RECS 2020 home (without n/a values in train set (80%))
import pandas as pd
import numpy as np
import os
import time
import xgboost
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
OUTPUT_FILE_PATH = "/project/bii_nssac/EnergyModelling/HeatPump/Energy_Model_Complete/python_v2_model/python_v2_model/nssac_original/Complete_Updated_HVAC_Electricity_Model/Preprocessing/Other_Inputs_Preprocessing/gradient_boosting_model_windows_full_US.json"
SEED = 100
RECS_FILE = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/recs2020_public_v7.csv'
np.random.seed(SEED)

start_time = time.perf_counter()
print("The Script has has started.")

recs_df = pd.read_csv(RECS_FILE)

urban_rural_mapping = {'C': 1, 'U': 1, 'R': 0}
recs_df['UATYP10'] = recs_df['UATYP10'].map(urban_rural_mapping) #mapping urban to 1 and rural to 0
recs_df = recs_df[recs_df['FUELHEAT'] > -1 ] 

features = ['TYPEHUQ', 'KOWNRENT','YEARMADERANGE','BEDROOMS',
            'MONEYPY','NHSLDMEM', 'UATYP10',
            'HDD30YR_PUB','CDD30YR_PUB','HOUSEHOLDER_RACE','FUELHEAT']


categorical_features = ['TYPEHUQ', 'KOWNRENT', 'UATYP10','HOUSEHOLDER_RACE', 'FUELHEAT'] #one-hot encode these - no natural ordering

#Check if there are a lot of N/A Values
neg_two_counts = (recs_df[features] == -2).sum()
print(f"The total number of N/A values is: {(-1 * neg_two_counts)/2}") 

recs_df = pd.get_dummies(recs_df, columns=categorical_features, drop_first = True)

#non-dummy variables 

other_x_features = [
    'YEARMADERANGE',
    'BEDROOMS',
    'NHSLDMEM',
    'HDD30YR_PUB',
    'CDD30YR_PUB',
    'MONEYPY',
]

#categorical_features whose dummies should feed into X_features 
dummy_source_features = ['TYPEHUQ', 'KOWNRENT', 'UATYP10', 'HOUSEHOLDER_RACE', 'FUELHEAT']


#auto-detect the dummy columns
dummy_x_features = [
    col for col in recs_df.columns
    if any(col.startswith(f"{prefix}_") for prefix in dummy_source_features)
]

X_features = other_x_features + dummy_x_features

recs_df = recs_df[recs_df['TYPEGLASS'] > -1]

X = recs_df[X_features]
y = recs_df['TYPEGLASS']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify = y) 
y_train = y_train  - 1
y_test = y_test - 1

print("Preprocessing done")

param_grid = {
    "xgb__max_depth": [3, 5, 7],
    "xgb__learning_rate": [0.01, 0.1, 0.2],
    "xgb__n_estimators": [50, 100, 200, 400, 600, 800, 900, 1000, 1500],
    "xgb__subsample": [0.6, 0.8, 1.0],
}

pipeline = Pipeline(
    [("xgb", xgboost.XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=1))]
)

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    verbose=1,
    n_jobs=20,
)
grid_search.fit(X_train, y_train)

print(f"Best Parameters: {grid_search.best_params_}")
print(f"Best CV Score: {grid_search.best_score_:.4f}")
test_accuracy = grid_search.score(X_test, y_test)
print(f"Test Accuracy: {test_accuracy:.4f}")

xgb = grid_search.best_estimator_.named_steps['xgb']
y_pred_xgb = xgb.predict(X_test)
print(accuracy_score(y_test, y_pred_xgb))
print(confusion_matrix(y_test, y_pred_xgb))
print(classification_report(y_test, y_pred_xgb))

xgb.save_model(OUTPUT_FILE_PATH)
end_time = time.perf_counter()
print("Running this script took ", end_time - start_time, " Seconds")
