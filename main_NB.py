import pandas as pd
import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle
import warnings
warnings.filterwarnings('ignore')


# LOAD DATASET

df = pd.read_csv('heart.csv')


# LABEL ENCODING (ONLY CATEGORICAL TEXT COLUMNS)
# Dataset values:
# Sex -> M / F
# ExerciseAngina -> Y / N

encoders = {}
categorical_cols = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# FEATURES & TARGET

X = df.drop(columns=['HeartDisease'])
y = df['HeartDisease']


# TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# NAIVE BAYES MODEL

nb = GaussianNB()
nb.fit(X_train, y_train)
y_pred_nb = nb.predict(X_test)


# KNN MODEL

knn = KNeighborsClassifier()
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_test)


# EVALUATION

print("Naive Bayes ACCURACY:", accuracy_score(y_test, y_pred_nb))
print("KNN ACCURACY:", accuracy_score(y_test, y_pred_knn))

cm = confusion_matrix(y_test, y_pred_nb)
print("Confusion Matrix:\n", cm)
print("Precision:", precision_score(y_test, y_pred_nb))
print("Recall:", recall_score(y_test, y_pred_nb))
print("F1 Score:", f1_score(y_test, y_pred_nb))


# USER INPUT PREDICTION

def predict_from_user():
    # User-friendly mappings
    sex_map = {'Male': 'M', 'Female': 'F', 'M': 'M', 'F': 'F'}
    exang_map = {'Yes': 'Y', 'No': 'N', 'Y': 'Y', 'N': 'N'}

    try:
        age = int(input("Enter Age: "))
        sex = sex_map[input("Enter Gender (Male/Female): ")]
        cp = input("Chest Pain Type (TA/ATA/NAP/ASY): ")
        restbp = int(input("Resting Blood Pressure: "))
        chol = int(input("Cholesterol Level: "))
        fbs = int(input("Fasting Blood Sugar >120 (1/0): "))
        restecg = input("Resting ECG (Normal/ST): ")
        maxhr = int(input("Max Heart Rate: "))
        exang = exang_map[input("Exercise Angina (Yes/No): ")]
        oldpeak = float(input("Oldpeak value: "))
        slope = input("ST Slope (Up/Flat/Down): ")

        # Encode categorical values
        sex = encoders['Sex'].transform([sex])[0]
        cp = encoders['ChestPainType'].transform([cp])[0]
        restecg = encoders['RestingECG'].transform([restecg])[0]
        exang = encoders['ExerciseAngina'].transform([exang])[0]
        slope = encoders['ST_Slope'].transform([slope])[0]

        user_data = [[age, sex, cp, restbp, chol, fbs,
                      restecg, maxhr, exang, oldpeak, slope]]

        prediction = nb.predict(user_data)

        if prediction[0] == 1:
            print(" Heart Disease Detected. Please consult a doctor.")
        else:
            print(" No Heart Disease Detected.")

    except Exception as e:
        print(" Input Error:", e)


# RUN USER PREDICTION

choice = input("\nDo you want to predict using your own input? (yes/no): ").lower()
if choice == 'yes':
    predict_from_user()


nb.fit(X_train, y_train)















