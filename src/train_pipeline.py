import os
import json
import time
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Backend no interactivo para guardar PNG sin bloquear VS Code
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from preprocessing import load_spectra_from_zip, apply_snv

# Configuración de rutas
ZIP_PATH = "data/Espectros.zip" if os.path.exists("data/Espectros.zip") else "Espectros.zip"
MODELS_DIR = "models"
OUTPUTS_DIR = "outputs"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

PALETTE_VAR = {
    "TYPICA": "#B22222",
    "GEISHA": "#00CED1",
    "CATURRA": "#6A1B9A",
    "BOURBON_CUSCO": "#00C853",
    "BOURBON_JAEN": "#BDB76B",
    "BOURBON_PUNO": "#2E7D6F",
    "MARSELLESA": "#76FF03",
}


def run_training():
    t_global = time.time()
    print("=== 1. INGESTA DE DATOS NIR ===")
    df, wl_cols, wavelengths, n_files = load_spectra_from_zip(ZIP_PATH)
    X_raw = df[wl_cols].values
    y_labels = df["Variedad"].values

    print(f"Archivos Excel consolidados : {n_files}")
    print(f"Total registros válidos     : {len(df):,}")
    print(f"Rango espectral             : {wavelengths.min()} - {wavelengths.max()} nm ({len(wl_cols)} bandas)")
    print(f"Valores nulos               : {df.isna().sum().sum()}")

    # 2. Preprocesamiento SNV (fila por fila -> sin data leakage)
    print("\n=== 2. PREPROCESAMIENTO SNV ===")
    X_snv = apply_snv(X_raw)

    # Gráficas exploratorias guardadas en outputs/
    if "BOURBON_JAEN" in y_labels:
        mask_bj = y_labels == "BOURBON_JAEN"
        idx_sample = np.linspace(0, mask_bj.sum() - 1, min(300, mask_bj.sum()), dtype=int)
        X_bj_raw = X_raw[mask_bj][idx_sample]
        X_bj_snv = X_snv[mask_bj][idx_sample]
        cmap = plt.cm.viridis(np.linspace(0.1, 0.9, len(X_bj_raw)))

        for data, title, ylabel, fname in [
            (X_bj_raw, "Absorbance Spectra: BOURBON_JAEN (Datos Crudos)", "Absorbance (A.U.)", "01_espectros_crudos.png"),
            (X_bj_snv, "Absorbance Spectra (SNV): BOURBON_JAEN", "Absorbance (SNV)", "02_espectros_snv.png"),
        ]:
            fig, ax = plt.subplots(figsize=(10, 4.2), dpi=120)
            for i in range(len(data)):
                ax.plot(wavelengths, data[i], color=cmap[i], alpha=0.25, linewidth=0.8)
            ax.set_title(title, fontsize=12)
            ax.set_xlabel("Wavelength (nm)")
            ax.set_ylabel(ylabel)
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUTS_DIR, fname))
            plt.close()

    # Curvas medias SNV
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=120)
    for var in np.unique(y_labels):
        mean_curve = X_snv[y_labels == var].mean(axis=0)
        ax.plot(wavelengths, mean_curve, label=var, color=PALETTE_VAR.get(var, None), linewidth=1.8)
    ax.set_title("Mean SNV-Processed Absorbance Spectra by Coffee Variety", fontsize=12)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Absorbance (SNV)")
    ax.legend(title="Variedad", loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "03_curvas_medias_snv.png"))
    plt.close()

    # 3. División Train / Test ANTES de PCA (CERO DATA LEAKAGE)
    print("\n=== 3. SPLIT ESTRATIFICADO (70/30) Y PCA SIN DATA LEAKAGE ===")
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_labels)
    class_names = le.classes_

    X_snv_train, X_snv_test, y_train, y_test = train_test_split(
        X_snv, y_encoded, test_size=0.30, stratify=y_encoded, random_state=42
    )

    pca = PCA(n_components=3, random_state=42)
    X_train = pca.fit_transform(X_snv_train)   # Ajustado SOLO en train
    X_test = pca.transform(X_snv_test)         # Aplicado a test

    var_exp = pca.explained_variance_ratio_ * 100
    print(f"Varianza PCA (Train) -> PC1: {var_exp[0]:.2f}% | PC2: {var_exp[1]:.2f}% | PC3: {var_exp[2]:.2f}% | Total: {var_exp.sum():.2f}%")

    # Gráfico PCA PC1 vs PC2 (sobre muestra estratificada de train para legibilidad)
    df_pca = pd.DataFrame(X_train, columns=["PC1", "PC2", "PC3"])
    df_pca["Variedad"] = le.inverse_transform(y_train)
    df_pca_plot = df_pca.groupby("Variedad", group_keys=False).apply(lambda g: g.sample(min(len(g), 350), random_state=42))

    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=120)
    for var in class_names:
        sub = df_pca_plot[df_pca_plot["Variedad"] == var]
        ax.scatter(sub["PC1"], sub["PC2"], label=var, color=PALETTE_VAR.get(var, None), alpha=0.65, s=18, edgecolors="white", linewidth=0.3)
    ax.set_title(f"PCA Scores Plot (PC1: {var_exp[0]:.2f}%, PC2: {var_exp[1]:.2f}%)", fontsize=12)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(title="Variedad", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "04_pca_pc1_pc2.png"))
    plt.close()

    # Proyección t-SNE exploratoria
    X_tsne_in = df_pca_plot[["PC1", "PC2", "PC3"]].values
    y_tsne_in = df_pca_plot["Variedad"].values
    tsne = TSNE(n_components=2, perplexity=35, random_state=42, init="pca", learning_rate="auto")
    X_tsne = tsne.fit_transform(X_tsne_in)

    fig, ax = plt.subplots(figsize=(9.0, 5.2), dpi=120)
    for var in class_names:
        m = y_tsne_in == var
        ax.scatter(X_tsne[m, 0], X_tsne[m, 1], label=var, color=PALETTE_VAR.get(var, None), alpha=0.72, s=20, edgecolors="white", linewidth=0.3)
    ax.set_title("t-SNE Projection of Spectral Samples (tras PCA)", fontsize=12)
    ax.set_xlabel("t-SNE1")
    ax.set_ylabel("t-SNE2")
    ax.legend(title="Variedad", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "05_tsne_proyeccion.png"))
    plt.close()

    # 4. Entrenamiento de las 4 arquitecturas Stacking Ensemble
    print("\n=== 4. ENTRENAMIENTO STACKING ENSEMBLE (1-4) ===")
    cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    stacking_models = {
        "Stacking 1": StackingClassifier(
            estimators=[
                ("lda", LinearDiscriminantAnalysis()),
                ("svm", SVC(kernel="rbf", C=5.0, probability=True, random_state=42)),
                ("dnn", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=250, random_state=42)),
                ("rf", RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)),
            ],
            final_estimator=XGBClassifier(n_estimators=120, learning_rate=0.05, max_depth=4, eval_metric="mlogloss", random_state=42),
            cv=cv_strat, n_jobs=-1,
        ),
        "Stacking 2": StackingClassifier(
            estimators=[
                ("lda", LinearDiscriminantAnalysis()),
                ("svm", SVC(kernel="rbf", C=5.0, probability=True, random_state=42)),
                ("rf", RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)),
            ],
            final_estimator=LGBMClassifier(n_estimators=120, learning_rate=0.05, random_state=42, verbose=-1),
            cv=cv_strat, n_jobs=-1,
        ),
        "Stacking 3": StackingClassifier(
            estimators=[
                ("lda", LinearDiscriminantAnalysis()),
                ("svm", SVC(kernel="rbf", C=2.0, probability=True, random_state=42)),
                ("rf", RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)),
            ],
            final_estimator=XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, eval_metric="mlogloss", random_state=42),
            cv=cv_strat, n_jobs=-1,
        ),
        "Stacking 4": StackingClassifier(
            estimators=[
                ("lda", LinearDiscriminantAnalysis()),
                ("rf", RandomForestClassifier(n_estimators=180, random_state=42, n_jobs=-1)),
                ("dnn", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=250, random_state=42)),
            ],
            final_estimator=LGBMClassifier(n_estimators=150, learning_rate=0.04, random_state=42, verbose=-1),
            cv=cv_strat, n_jobs=-1,
        ),
    }

    resultados = []
    predicciones = {}
    modelos_entrenados = {}

    for nombre, modelo in stacking_models.items():
        t0 = time.time()
        modelo.fit(X_train, y_train)
        t_train = time.time() - t0

        t1 = time.time()
        y_pred = modelo.predict(X_test)
        t_inf_lote = time.time() - t1

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro")
        rec = recall_score(y_test, y_pred, average="macro")
        f1 = f1_score(y_test, y_pred, average="macro")

        modelos_entrenados[nombre] = modelo
        predicciones[nombre] = y_pred
        resultados.append({
            "Modelo": nombre,
            "Accuracy": round(acc, 4),
            "Precision (macro)": round(prec, 4),
            "Recall (macro)": round(rec, 4),
            "F1-score (macro)": round(f1, 4),
            "Tiempo Entrenamiento (s)": round(t_train, 2),
            "Tiempo Inferencia Lote (s)": round(t_inf_lote, 4),
        })
        print(f"{nombre} -> Acc: {acc*100:.2f}% | Prec: {prec*100:.2f}% | Rec: {rec*100:.2f}% | F1: {f1*100:.2f}% ({t_train:.1f}s)")

    df_resultados = pd.DataFrame(resultados)
    df_resultados.to_csv(os.path.join(OUTPUTS_DIR, "resultados_stacking.csv"), index=False)

    # Matrices de confusión
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), dpi=120)
    axes = axes.ravel()
    for idx, (nombre, y_pred) in enumerate(predicciones.items()):
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", cbar=True, xticklabels=class_names, yticklabels=class_names, ax=axes[idx])
        axes[idx].set_title(f"Confusion Matrix - {nombre}", fontsize=11, fontweight="bold")
        axes[idx].set_xlabel("Predicción")
        axes[idx].set_ylabel("Real")
        axes[idx].tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "06_matrices_confusion.png"))
    plt.close()

    # Selección del mejor modelo y medición de latencia individual real
    best_name = df_resultados.sort_values("F1-score (macro)", ascending=False).iloc[0]["Modelo"]
    best_model = modelos_entrenados[best_name]

    latencias = []
    for i in range(min(50, len(X_snv_test))):
        ts = time.time()
        _ = best_model.predict_proba(pca.transform(apply_snv(X_raw[i:i + 1])))
        latencias.append(time.time() - ts)
    latencia_media_ind = float(np.mean(latencias))

    report_str = classification_report(y_test, predicciones[best_name], target_names=class_names, digits=4)
    print(f"\n=== MEJOR MODELO: {best_name} | Latencia individual media: {latencia_media_ind:.4f} s ===")
    print(report_str)

    # 5. Guardar artefactos serializados para el Sistema Web
    joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.joblib"))
    joblib.dump(pca, os.path.join(MODELS_DIR, "pca.joblib"))
    joblib.dump(le, os.path.join(MODELS_DIR, "label_encoder.joblib"))

    metadata = {
        "best_model_name": best_name,
        "wl_cols": wl_cols,
        "wavelengths": wavelengths.tolist(),
        "class_names": class_names.tolist(),
        "n_files": n_files,
        "n_total": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "pca_variance_pct": [round(float(v), 2) for v in var_exp],
        "pca_total_variance_pct": round(float(var_exp.sum()), 2),
        "total_train_time_s": round(time.time() - t_global, 2),
        "avg_single_inference_s": round(latencia_media_ind, 4),
        "classification_report": report_str,
    }
    with open(os.path.join(MODELS_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"\nArtefactos guardados en '{MODELS_DIR}/' y gráficos en '{OUTPUTS_DIR}/'. Listo para ejecutar app.py.")


if __name__ == "__main__":
    run_training()