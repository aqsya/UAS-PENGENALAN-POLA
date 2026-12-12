import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load dataset hasil ekstraksi
df = pd.read_csv("fitur_rimpang.csv")
FEATURE_COLS = [
    "H_mean", "H_std", "S_mean", "S_std", "V_mean", "V_std",
    "GLCM_contrast", "GLCM_correlation", "GLCM_energy", "GLCM_homogeneity",
    "Metric", "Eccentricity"
]
X = df[FEATURE_COLS]
y = df["label"]

k_list = [3, 5, 7, 9]
splits = {"70:30": 0.3, "80:20": 0.2}

# 2. Evaluasi Stratified Train-Test Split (70:30 & 80:20)
acc_table = {k: {} for k in k_list}
for split_name, test_sz in splits.items():
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_sz, random_state=42, stratify=y
    )
    scaler = MinMaxScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    for k in k_list:
        knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
        knn.fit(X_train_sc, y_train)
        y_pred = knn.predict(X_test_sc)
        acc_table[k][split_name] = round(accuracy_score(y_test, y_pred) * 100, 2)

df_acc = pd.DataFrame(acc_table).T
df_acc.index.name = "K"
print("=== RINGKASAN AKURASI KNN TRAIN-TEST SPLIT (EUCLIDEAN) ===")
print(df_acc)

# 3. Evaluasi Stratified 5-Fold Cross Validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {
    "acc": "accuracy",
    "prec": "precision_macro",
    "rec": "recall_macro",
    "f1": "f1_macro"
}

cv_rows = []
for k in k_list:
    pipe = make_pipeline(
        MinMaxScaler(),
        KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    )
    res = cross_validate(pipe, X, y, cv=skf, scoring=scoring)
    fold_accs = [round(s * 100, 2) for s in res["test_acc"]]
    cv_rows.append({
        "K": k,
        "Mean_Acc (%)": round(res["test_acc"].mean() * 100, 2),
        "Std_Acc (%)": round(res["test_acc"].std() * 100, 2),
        "Mean_Prec (%)": round(res["test_prec"].mean() * 100, 2),
        "Mean_Rec (%)": round(res["test_rec"].mean() * 100, 2),
        "Mean_F1 (%)": round(res["test_f1"].mean() * 100, 2),
        "Akurasi_per_Fold": fold_accs
    })

df_cv = pd.DataFrame(cv_rows)
print("\n=== RINGKASAN STRATIFIED 5-FOLD CROSS VALIDATION ===")
print(df_cv.to_string(index=False))

# 4. Detail Model Terbaik (Split 80:20, K = 3)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = MinMaxScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

knn_best = KNeighborsClassifier(n_neighbors=3, metric="euclidean")
knn_best.fit(X_train_sc, y_train)
y_pred_best = knn_best.predict(X_test_sc)

print("\n=== MODEL TERBAIK: Split 80:20 & 5-Fold CV | K = 3 | Akurasi = 100.00% ===")
print("\nClassification Report (Split 80:20, K = 3):")
print(classification_report(y_test, y_pred_best, digits=4))