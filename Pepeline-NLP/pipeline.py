import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR, SVC
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
	mean_absolute_error,
	mean_squared_error,
	r2_score,
	accuracy_score,
	precision_score,
	recall_score,
	f1_score,
	confusion_matrix,
	ConfusionMatrixDisplay,
)

# ---------------------------------------------------
# 1. Preparación de carpetas
# ---------------------------------------------------
os.makedirs("outputs", exist_ok=True)
os.makedirs("data", exist_ok=True)

# ---------------------------------------------------
# 2. Generación de dataset sintético
# ---------------------------------------------------
np.random.seed(42)
n_samples = 1200

area = np.random.uniform(45, 320, n_samples)
rooms = np.random.randint(1, 7, n_samples)
bathrooms = np.random.randint(1, 5, n_samples)
age = np.random.randint(0, 35, n_samples)
garage = np.random.randint(0, 2, n_samples)
zone_score = np.random.uniform(1, 10, n_samples)
distance_center = np.random.uniform(0.5, 25, n_samples)

price = (
	25000
	+ area * 850
	+ rooms * 12000
	+ bathrooms * 9000
	+ garage * 7000
	+ zone_score * 15000
	- age * 1800
	- distance_center * 2500
	+ np.random.normal(0, 12000, n_samples)
)

df = pd.DataFrame(
	{
		"area": area,
		"rooms": rooms,
		"bathrooms": bathrooms,
		"age": age,
		"garage": garage,
		"zone_score": zone_score,
		"distance_center": distance_center,
		"price": price,
	}
)

df["price_category"] = pd.qcut(
	df["price"],
	q=3,
	labels=["bajo", "medio", "alto"],
)

df.to_csv("data/housing_synthetic.csv", index=False)

print("Dataset generado correctamente.")
print(df.head())

# ---------------------------------------------------
# 3. Preparación de variables
# ---------------------------------------------------
X = df.drop(columns=["price", "price_category"])
y_reg = df["price"]
y_clf = df["price_category"]

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
	X,
	y_reg,
	test_size=0.2,
	random_state=42,
)

X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
	X,
	y_clf,
	test_size=0.2,
	random_state=42,
	stratify=y_clf,
)

scaler_reg = StandardScaler()
X_train_reg_scaled = scaler_reg.fit_transform(X_train_reg)
X_test_reg_scaled = scaler_reg.transform(X_test_reg)

scaler_clf = StandardScaler()
X_train_clf_scaled = scaler_clf.fit_transform(X_train_clf)
X_test_clf_scaled = scaler_clf.transform(X_test_clf)

# ---------------------------------------------------
# 4. Modelos de regresión
# ---------------------------------------------------
reg_models = {
	"Linear Regression": LinearRegression(),
	"SVR": SVR(kernel="rbf", C=10, epsilon=0.1),
	"Random Forest Regressor": RandomForestRegressor(
		n_estimators=200,
		max_depth=12,
		random_state=42,
	),
}

reg_results = []
reg_predictions = {}

for name, model in reg_models.items():
	if name == "SVR":
		model.fit(X_train_reg_scaled, y_train_reg)
		y_pred = model.predict(X_test_reg_scaled)
	else:
		model.fit(X_train_reg, y_train_reg)
		y_pred = model.predict(X_test_reg)

	mae = mean_absolute_error(y_test_reg, y_pred)
	mse = mean_squared_error(y_test_reg, y_pred)
	rmse = np.sqrt(mse)
	r2 = r2_score(y_test_reg, y_pred)

	reg_results.append(
		{
			"Modelo": name,
			"MAE": mae,
			"MSE": mse,
			"RMSE": rmse,
			"R2": r2,
		}
	)

	reg_predictions[name] = y_pred

reg_results_df = pd.DataFrame(reg_results).sort_values(by="R2", ascending=False)
reg_results_df.to_csv("outputs/regression_metrics.csv", index=False)

print("\n=== Resultados de Regresión ===")
print(reg_results_df)

# ---------------------------------------------------
# 5. Modelos de clasificación
# ---------------------------------------------------
clf_models = {
	"SVC": SVC(kernel="rbf", C=10, gamma="scale"),
	"Random Forest Classifier": RandomForestClassifier(
		n_estimators=200,
		max_depth=12,
		random_state=42,
	),
}

try:
	from xgboost import XGBClassifier

	clf_models["XGBoost Classifier"] = XGBClassifier(
		n_estimators=200,
		learning_rate=0.05,
		max_depth=6,
		subsample=0.9,
		colsample_bytree=0.9,
		random_state=42,
		eval_metric="mlogloss",
	)
except Exception as e:
	print("\nXGBoost no se pudo cargar. Se continuará sin XGBoost.")
	print("Detalle:", e)

clf_results = []
clf_predictions = {}

label_map = {"bajo": 0, "medio": 1, "alto": 2}
y_train_clf_num = y_train_clf.map(label_map)
reverse_label_map = {0: "bajo", 1: "medio", 2: "alto"}

for name, model in clf_models.items():
	if name == "SVC":
		model.fit(X_train_clf_scaled, y_train_clf)
		y_pred = model.predict(X_test_clf_scaled)

	elif name == "XGBoost Classifier":
		model.fit(X_train_clf, y_train_clf_num)
		y_pred_num = model.predict(X_test_clf)
		y_pred = pd.Series(y_pred_num).map(reverse_label_map).values

	else:
		model.fit(X_train_clf, y_train_clf)
		y_pred = model.predict(X_test_clf)

	acc = accuracy_score(y_test_clf, y_pred)
	prec = precision_score(y_test_clf, y_pred, average="weighted")
	rec = recall_score(y_test_clf, y_pred, average="weighted")
	f1 = f1_score(y_test_clf, y_pred, average="weighted")

	clf_results.append(
		{
			"Modelo": name,
			"Accuracy": acc,
			"Precision": prec,
			"Recall": rec,
			"F1-Score": f1,
		}
	)

	clf_predictions[name] = y_pred

clf_results_df = pd.DataFrame(clf_results).sort_values(by="F1-Score", ascending=False)
clf_results_df.to_csv("outputs/classification_metrics.csv", index=False)

print("\n=== Resultados de Clasificación ===")
print(clf_results_df)

# ---------------------------------------------------
# 6. Gráfico: mejor modelo de regresión
# ---------------------------------------------------
best_reg_model_name = reg_results_df.iloc[0]["Modelo"]
best_reg_pred = reg_predictions[best_reg_model_name]

plt.figure(figsize=(8, 6))
plt.scatter(y_test_reg, best_reg_pred, alpha=0.7)
plt.xlabel("Valores reales")
plt.ylabel("Valores predichos")
plt.title(f"Regresión: reales vs predichos ({best_reg_model_name})")
plt.tight_layout()
plt.savefig("outputs/prediccion_vs_real.png", dpi=300)
plt.close()

# ---------------------------------------------------
# 7. Gráfico: matriz de confusión del mejor clasificador
# ---------------------------------------------------
best_clf_model_name = clf_results_df.iloc[0]["Modelo"]
best_clf_pred = clf_predictions[best_clf_model_name]

cm = confusion_matrix(y_test_clf, best_clf_pred, labels=["bajo", "medio", "alto"])
disp = ConfusionMatrixDisplay(
	confusion_matrix=cm,
	display_labels=["bajo", "medio", "alto"],
)

fig, ax = plt.subplots(figsize=(6, 6))
disp.plot(ax=ax)
plt.title(f"Matriz de confusión ({best_clf_model_name})")
plt.tight_layout()
plt.savefig("outputs/matriz_confusion.png", dpi=300)
plt.close()

print("\nArchivos generados en /outputs:")
print("- regression_metrics.csv")
print("- classification_metrics.csv")
print("- prediccion_vs_real.png")
print("- matriz_confusion.png")