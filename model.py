from scipy.io import arff
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

data_train, meta_train = arff.loadarff("BinaryHeartbeat_TRAIN.arff")
df_train = pd.DataFrame(data_train)

data_test, meta_test = arff.loadarff("BinaryHeartbeat_TEST.arff")
df_test = pd.DataFrame(data_test)


df_train['target'] = df_train[df_train.columns[-1]].apply(lambda x: x.decode("utf-8"))
df_test['target'] = df_test[df_test.columns[-1]].apply(lambda x: x.decode("utf-8"))


X_train = df_train.iloc[:, :-1]
y_train = df_train['target']

X_test = df_test.iloc[:, :-1]
y_test = df_test['target']


scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print(f"Akurasi Test: {acc:.4f}")

joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model dan scaler berhasil disimpan sebagai 'model.pkl' dan 'scaler.pkl'")
