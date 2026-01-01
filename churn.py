import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import recall_score
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from xgboost import XGBClassifier 

# Load data

data=pd.read_csv("C:\\Users\\ASHTAMI\\Downloads\\WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Preprocess categorical variables

cols = ["Partner", "Dependents", "PhoneService", "Churn","PaperlessBilling"]
for col in cols:
    data[col] = data[col].replace({"Yes": 1, "No":0})
data["gender"] = data["gender"].replace({"Male":1, "Female":0})

data = data.drop(data[data["TotalCharges"]==' '].index)
data["TotalCharges"] = data["TotalCharges"].astype(float)

col_trf1 = ColumnTransformer(
    transformers=[
        (
            "internet_services",
            OrdinalEncoder(
                categories=[['No internet service', 'No', 'Yes']] * 6
            ),
            ['OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies'
            ]
        ),

        (
            "multiple_lines",
            OrdinalEncoder(
                categories=[['No phone service', 'No', 'Yes']]
            ),
            ['MultipleLines']
        ),

        (
            "contract",
            OrdinalEncoder(
                categories=[['Month-to-month', 'One year', 'Two year']]
            ),
            ['Contract']
        ),

        (
            "onehot",
            OneHotEncoder(
                handle_unknown='ignore',
                sparse_output=False,
                drop='first',
                dtype=np.int64
            ),
            ['InternetService', 'PaymentMethod']
        )
    ],
    remainder='passthrough'
)


# select features and target

X = data.drop(columns=['customerID', 'Churn'])
y = data['Churn']

# Split data into training and validation sets

X_train, X_valid, y_train, y_valid = train_test_split(X, y, train_size=0.8, test_size=0.2,random_state=0)

# Identify columns with missing values

cols_with_missing = []
for col in X_train.columns:
    if X_train[col].isnull().any():
        cols_with_missing.append(col)
        
reduced_X_train = X_train.drop(cols_with_missing, axis=1)
reduced_X_valid= X_valid.drop(cols_with_missing, axis=1)

X_train_transformed = col_trf1.fit_transform(reduced_X_train)
X_valid_transformed = col_trf1.transform(reduced_X_valid)

# Train XGBoost model

model = XGBClassifier(
    n_estimators=500,
    learning_rate=0.03,
    random_state=0
)

model.fit(X_train_transformed, y_train)

# Make predictions and evaluate recall

y_prob = model.predict_proba(X_valid_transformed)[:, 1]
y_pred = (y_prob >= 0.2).astype(int)

recall = recall_score(y_valid, y_pred)

print("Recall:", recall)




