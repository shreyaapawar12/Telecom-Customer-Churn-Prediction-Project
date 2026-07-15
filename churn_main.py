import pandas as pd 
import numpy as np 
import seaborn as sns
import matplotlib.pyplot as plt 
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn import metrics
from joblib import dump 

telecom_cust = pd.read_csv('Telco_Customer_Churn.csv')
telecom_cust.TotalCharges = pd.to_numeric(telecom_cust.TotalCharges, errors='coerce')

telecom_cust = telecom_cust.dropna()
df2 = telecom_cust.drop(['customerID'], axis=1)

df2['Churn'].replace({'Yes':1, 'No':0}, inplace=True)

df_dummies = pd.get_dummies(df2)

X = df_dummies.drop('Churn', axis=1)
y = df_dummies['Churn'].values

features = X.columns.values
scaler = MinMaxScaler(feature_range=(0, 1))
scaler.fit(X)
X = pd.DataFrame(scaler.transform(X), columns=features)

X = X.fillna(0)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=101)

rf_model = RandomForestClassifier(n_estimators=1000, random_state=101, oob_score=True, n_jobs=-1, max_leaf_nodes=50)
rf_model.fit(X_train, y_train)

train_pred = rf_model.predict(X_train)
test_pred = rf_model.predict(X_test)

print("Train Accuracy:", metrics.accuracy_score(y_train, train_pred))
print("Test Accuracy:", metrics.accuracy_score(y_test, test_pred))

dump(rf_model, 'model_random_forest.joblib')
dump(scaler, 'scaler.joblib')
dump(features, 'feature_columns.joblib')