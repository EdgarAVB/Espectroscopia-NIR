import io
import os
import json
import time
import zipfile
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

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

# ==============================================================================
# CONFIGURACIÓN DE PÁGINA Y CARPETAS
# ==============================================================================
st.set_page_config(
    page_title="Sistema Web NIR - Clasificación de Café Peruano",
    page_icon="☕",
    layout="wide",
)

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


# ==============================================================================
# FUNCIONES QUIMIOMÉTRICAS Y DE INGESTA
# ==============================================================================
def apply_snv(spectra_matrix: np.ndarray) -> np.ndarray:
    """Aplica Standard Normal Variate (SNV) fila por fila (media=0, std=1)."""
    spectra_matrix = np.asarray(spectra_matrix, dtype=np.float64)
    if spectra_matrix.ndim == 1:
        spectra_matrix = spectra_matrix.reshape(1, -1)
    mean = np.mean(spectra_matrix, axis=1, keepdims=True)
    std = np.std(spectra_matrix, axis=1, keepdims=True, ddof=1)
    return (spectra_matrix - mean) / np.where(std == 0, 1e-8, std)


def validate_ph(valor_ph):
    """Valida pH en rango fisicoquímico del café [4.0 - 6.5]."""
    if valor_ph is None or str(valor_ph).strip() == "":
        return None
    ph = float(valor_ph)
    if not (4.0 <= ph <= 6.5):
        raise ValueError("El valor de pH debe estar entre 4.0 y 6.5.")
    return ph


def load_uploaded_data(uploaded_files):
    """Lee un archivo .zip con Excels NIR o múltiples .xlsx cargados desde la web."""
    df_list = []
    n_files = 0

    for up in uploaded_files:
        fname = up.name.lower()
        if fname.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(up.getvalue()), "r") as z:
                xlsx_names = sorted(
                    m for m in z.namelist()
                    if m.lower().endswith(".xlsx")
                    and not os.path.basename(m).startswith("~$")
                    and "__MACOSX" not in m
                )
                for member in xlsx_names:
                    with z.open(member) as f:
                        df_list.append(pd.read_excel(io.BytesIO(f.read())))
                        n_files += 1
        elif fname.endswith(".xlsx"):
            df_list.append(pd.read_excel(io.BytesIO(up.getvalue())))
            n_files += 1

    if not df_list:
        raise ValueError("No se encontraron archivos .xlsx válidos en la carga.")

    df = pd.concat(df_list, ignore_index=True)
    wl_cols = [c for c in df.columns if str(c).strip().endswith("nm")]
    if not wl_cols:
        raise ValueError("No se encontraron columnas espectrales terminadas en 'nm'.")

    wl_cols = sorted(wl_cols, key=lambda c: int(str(c).replace("nm", "").strip()))
    wavelengths = np.array([int(str(c).replace("nm", "").strip()) for c in wl_cols])
    return df, wl_cols, wavelengths, n_files


def load_saved_artifacts():
    """Carga el último modelo entrenado si ya existe en disco."""
    model_path = os.path.join(MODELS_DIR, "best_model.joblib")
    meta_path = os.path.join(MODELS_DIR, "metadata.json")
    res_path = os.path.join(OUTPUTS_DIR, "resultados_stacking.csv")
    if not (os.path.exists(model_path) and os.path.exists(meta_path) and os.path.exists(res_path)):
        return None
    model = joblib.load(model_path)
    pca = joblib.load(os.path.join(MODELS_DIR, "pca.joblib"))
    le = joblib.load(os.path.join(MODELS_DIR, "label_encoder.joblib"))
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    df_res = pd.read_csv(res_path)
    return model, pca, le, meta, df_res


# ==============================================================================
# PIPELINE COMPLETO CRISP-DM (EJECUTADO DESDE LA WEB)
# ==============================================================================
def run_full_colab_pipeline(df, wl_cols, wavelengths, n_files, progress_bar, status_text):
    t_global = time.time()

    if "Variedad" not in df.columns:
        raise ValueError("El dataset debe contener la columna 'Variedad'.")

    X_raw = df[wl_cols].values
    y_labels = df["Variedad"].astype(str).values
    unique_classes = np.unique(y_labels)
    if len(unique_classes) < 2:
        raise ValueError(f"Se detectó solo {len(unique_classes)} variedad ({unique_classes}). Sube al menos 2 variedades para entrenar.")

    # 1. Preprocesamiento SNV
    status_text.info("Fase 1/5: Aplicando preprocesamiento quimiométrico SNV y generando espectros...")
    progress_bar.progress(15)
    X_snv = apply_snv(X_raw)
    snv_mean = float(X_snv.mean(axis=1).mean())
    snv_std = float(X_snv.std(axis=1, ddof=1).mean())

    ref_var = "BOURBON_JAEN" if "BOURBON_JAEN" in unique_classes else unique_classes[0]
    mask_ref = y_labels == ref_var
    idx_sub = np.linspace(0, mask_ref.sum() - 1, min(300, mask_ref.sum()), dtype=int)
    X_ref_raw = X_raw[mask_ref][idx_sub]
    X_ref_snv = X_snv[mask_ref][idx_sub]
    cmap = plt.cm.viridis(np.linspace(0.1, 0.9, len(X_ref_raw)))

    for data, title, ylabel, fname in [
        (X_ref_raw, f"Absorbance Spectra: {ref_var} (Datos Crudos)", "Absorbance (A.U.)", "01_espectros_crudos.png"),
        (X_ref_snv, f"Absorbance Spectra (SNV): {ref_var}", "Absorbance (SNV)", "02_espectros_snv.png"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 4.0), dpi=120)
        for i in range(len(data)):
            ax.plot(wavelengths, data[i], color=cmap[i], alpha=0.25, linewidth=0.8)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel(ylabel)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUTS_DIR, fname))
        plt.close()

    # Curvas medias SNV
    fig, ax = plt.subplots(figsize=(10, 4.0), dpi=120)
    for var in unique_classes:
        ax.plot(wavelengths, X_snv[y_labels == var].mean(axis=0), label=var, color=PALETTE_VAR.get(var, None), linewidth=1.8)
    ax.set_title("Mean SNV-Processed Absorbance Spectra by Coffee Variety", fontsize=12)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Absorbance (SNV)")
    ax.legend(title="Variedad", loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "03_curvas_medias_snv.png"))
    plt.close()

    # Histograma SNV
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=120)
    ax.hist(X_snv.ravel(), bins=45, color="#F5A623", edgecolor="black", alpha=0.85)
    ax.set_title("Distribución de Datos Normalizados (SNV)", fontsize=12)
    ax.set_xlabel("Valor Normalizado")
    ax.set_ylabel("Frecuencia")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "04_histograma_snv.png"))
    plt.close()

    # 2. Split 70/30 ANTES de PCA (Eliminación total de Data Leakage)
    status_text.info("Fase 2/5: División estratificada (70/30) y PCA sin data leakage...")
    progress_bar.progress(30)
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_labels)
    class_names = le.classes_

    X_snv_train, X_snv_test, y_train, y_test = train_test_split(
        X_snv, y_encoded, test_size=0.30, stratify=y_encoded, random_state=42
    )

    pca = PCA(n_components=3, random_state=42)
    X_train = pca.fit_transform(X_snv_train)  # Ajustado SOLO en Train
    X_test = pca.transform(X_snv_test)        # Aplicado en Test
    var_exp = pca.explained_variance_ratio_ * 100

    # Gráficos PCA (PC1-PC2, PC2-PC3, PC1-PC3) sobre muestra estratificada de Train
    df_pca = pd.DataFrame(X_train, columns=["PC1", "PC2", "PC3"])
    df_pca["Variedad"] = le.inverse_transform(y_train)
    df_pca_plot = pd.concat(
        [g.sample(min(len(g), 350), random_state=42) for _, g in df_pca.groupby("Variedad")],
        ignore_index=True,
    )

    pares = [
        ("PC1", "PC2", var_exp[0], var_exp[1], "05_pca_pc1_pc2.png"),
        ("PC2", "PC3", var_exp[1], var_exp[2], "06_pca_pc2_pc3.png"),
        ("PC1", "PC3", var_exp[0], var_exp[2], "07_pca_pc1_pc3.png"),
    ]
    for cx, cy, vx, vy, fname in pares:
        fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=120)
        for var in class_names:
            sub = df_pca_plot[df_pca_plot["Variedad"] == var]
            ax.scatter(sub[cx], sub[cy], label=var, color=PALETTE_VAR.get(var, None), alpha=0.65, s=18, edgecolors="white", linewidth=0.3)
        ax.set_title(f"PCA Scores Plot ({cx}: {vx:.2f}%, {cy}: {vy:.2f}%)", fontsize=12)
        ax.set_xlabel(cx)
        ax.set_ylabel(cy)
        ax.legend(title="Variedad", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUTS_DIR, fname))
        plt.close()

    # 3. Proyección t-SNE
    status_text.info("Fase 3/5: Calculando proyección no lineal t-SNE...")
    progress_bar.progress(45)
    X_tsne_in = df_pca_plot[["PC1", "PC2", "PC3"]].values
    y_tsne_in = df_pca_plot["Variedad"].values
    perplexity_val = min(35, max(5, len(X_tsne_in) // 10))
    tsne = TSNE(n_components=2, perplexity=perplexity_val, random_state=42, init="pca", learning_rate="auto")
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
    plt.savefig(os.path.join(OUTPUTS_DIR, "08_tsne_proyeccion.png"))
    plt.close()

    # 4. Entrenamiento de las 4 Arquitecturas Stacking Ensemble
    status_text.info("Fase 4/5: Entrenando arquitecturas Stacking Ensemble 1, 2, 3 y 4...")
    progress_bar.progress(55)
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

    for i, (nombre, modelo) in enumerate(stacking_models.items()):
        status_text.info(f"Fase 4/5: Entrenando {nombre} ({i + 1}/4)...")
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
        progress_bar.progress(55 + (i + 1) * 9)

    df_resultados = pd.DataFrame(resultados)
    df_resultados.to_csv(os.path.join(OUTPUTS_DIR, "resultados_stacking.csv"), index=False)

    # 5. Matrices de confusión y gráfico comparativo
    status_text.info("Fase 5/5: Generando matrices de confusión, métricas y guardando modelo desplegado...")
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
    plt.savefig(os.path.join(OUTPUTS_DIR, "09_matrices_confusion.png"))
    plt.close()

    metric_cols = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1-score (macro)"]
    bar_colors = ["#B22222", "#00E5FF", "#6A1B9A", "#00C853"]
    x = np.arange(len(df_resultados))
    width = 0.18
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
    for i, (m_col, col_hex) in enumerate(zip(metric_cols, bar_colors)):
        ax.bar(x + (i - 1.5) * width, df_resultados[m_col], width, label=m_col, color=col_hex)
    ax.set_title("Comparison of metrics by Stacking model", fontsize=12)
    ax.set_xlabel("Modelo")
    ax.set_ylabel("Valor")
    ax.set_xticks(x)
    ax.set_xticklabels(df_resultados["Modelo"])
    ax.set_ylim(max(0.5, df_resultados[metric_cols].values.min() - 0.05), 1.0)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "10_comparativa_metricas.png"))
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
    total_time = round(time.time() - t_global, 2)

    # Distribución por variedad y región
    if "Region" in df.columns:
        dist_df = df.groupby(["Variedad", "Region"]).size().reset_index(name="N_Espectros")
    else:
        dist_df = df.groupby(["Variedad"]).size().reset_index(name="N_Espectros")
# Exportar los 3 datasets consolidados en outputs/
    meta_cols = [c for c in ["Sample_ID", "Variedad", "Region"] if c in df.columns]
    df.to_csv(os.path.join(OUTPUTS_DIR, "dataset_consolidado_crudo.csv"), index=False)

    df_snv_out = pd.concat(
        [df[meta_cols].reset_index(drop=True), pd.DataFrame(X_snv, columns=wl_cols)],
        axis=1,
    )
    df_snv_out.to_csv(os.path.join(OUTPUTS_DIR, "dataset_preprocesado_snv.csv"), index=False)

    df_pca_out = pd.concat(
        [df[meta_cols].reset_index(drop=True), pd.DataFrame(pca.transform(X_snv), columns=["PC1", "PC2", "PC3"])],
        axis=1,
    )
    df_pca_out.to_csv(os.path.join(OUTPUTS_DIR, "dataset_pca_3comp.csv"), index=False)
    # Guardar artefactos en disco
    joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.joblib"))
    joblib.dump(pca, os.path.join(MODELS_DIR, "pca.joblib"))
    joblib.dump(le, os.path.join(MODELS_DIR, "label_encoder.joblib"))

    metadata = {
        "best_model_name": best_name,
        "wl_cols": wl_cols,
        "wavelengths": wavelengths.tolist(),
        "class_names": class_names.tolist(),
        "n_files": int(n_files),
        "n_total": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "snv_mean": round(snv_mean, 6),
        "snv_std": round(snv_std, 6),
        "pca_variance_pct": [round(float(v), 2) for v in var_exp],
        "pca_total_variance_pct": round(float(var_exp.sum()), 2),
        "total_train_time_s": total_time,
        "avg_single_inference_s": round(latencia_media_ind, 4),
        "classification_report": report_str,
        "distribution": dist_df.to_dict(orient="records"),
    }
    with open(os.path.join(MODELS_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    progress_bar.progress(100)
    status_text.success(f"Pipeline CRISP-DM completado en {total_time} s. Mejor modelo desplegado: {best_name}")
    return best_model, pca, le, metadata, df_resultados


# ==============================================================================
# INTERFAZ WEB PRINCIPAL
# ==============================================================================
st.title("☕ Sistema Web de Clasificación Multivarietal de Café Peruano")
st.caption("Espectroscopía NIR (900–1700 nm) + Preprocesamiento SNV + PCA (sin data leakage) + Stacking Ensemble (CRISP-DM)")

artifacts = load_saved_artifacts()

with st.sidebar:
    st.header("Panel de Control")
    if artifacts:
        _, _, _, meta_sb, _ = artifacts
        st.success("Modelo entrenado listo")
        st.metric("Mejor Modelo", meta_sb["best_model_name"])
        st.metric("Varianza PCA (3 comp.)", f"{meta_sb['pca_total_variance_pct']}%")
        st.metric("Latencia Individual", f"{meta_sb['avg_single_inference_s']} s")
        st.divider()
        st.write(f"**Archivos consolidados:** {meta_sb['n_files']}")
        st.write(f"**Registros totales:** {meta_sb['n_total']:,}")
        st.write(f"**Train (70%):** {meta_sb['n_train']:,}")
        st.write(f"**Test (30%):** {meta_sb['n_test']:,}")
    else:
        st.warning("Sin modelo entrenado aún.")
        st.info("Sube tu `Espectros.zip` en la pestaña 1 y presiona **Ejecutar Pipeline**.")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Ingesta y Entrenamiento (CRISP-DM)",
    "2. Análisis Espectral (SNV / PCA / t-SNE)",
    "3. Evaluación Stacking (1–4) y Reporte",
    "4. Clasificador en Tiempo Real",
])

# --- PESTAÑA 1: INGESTA Y ENTRENAMIENTO ---
with tab1:
    st.subheader("Carga del Dataset NIR y Ejecución del Pipeline Completo")
    uploaded_train = st.file_uploader(
        "Arrastra aquí tu archivo `Espectros.zip` (o selecciona múltiples archivos `.xlsx`)",
        type=["zip", "xlsx"],
        accept_multiple_files=True,
        key="train_uploader",
    )

    if uploaded_train:
        if st.button("🚀 Ejecutar Pipeline Completo (SNV + PCA + t-SNE + Stacking 1–4)", type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            try:
                status_text.info("Leyendo y consolidando archivos Excel NIR...")
                df_loaded, wl_cols, wavelengths, n_files = load_uploaded_data(uploaded_train)
                progress_bar.progress(10)
                run_full_colab_pipeline(df_loaded, wl_cols, wavelengths, n_files, progress_bar, status_text)
                st.rerun()
            except Exception as e:
                status_text.error(f"Error en el pipeline: {e}")

    if artifacts:
        _, _, _, meta, _ = artifacts
        st.divider()
        st.markdown("### Resumen del Dataset Consolidado")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Archivos Excel", meta["n_files"])
        c2.metric("Total Espectros", f"{meta['n_total']:,}")
        c3.metric("Bandas NIR", f"{len(meta['wl_cols'])} ({min(meta['wavelengths'])}–{max(meta['wavelengths'])} nm)")
        c4.metric("Tiempo Entrenamiento", f"{meta['total_train_time_s']} s")

        st.dataframe(pd.DataFrame(meta["distribution"]), use_container_width=True)
        st.markdown("### Descargar Dataset Consolidado (.csv)")
        d1, d2, d3 = st.columns(3)
        for col_btn, fname, label in [
            (d1, "dataset_consolidado_crudo.csv", "⬇️ Dataset Crudo (4,000 x 164)"),
            (d2, "dataset_preprocesado_snv.csv", "⬇️ Dataset Preprocesado SNV"),
            (d3, "dataset_pca_3comp.csv", "⬇️ Dataset Reducido PCA (3 comp.)"),
        ]:
            fpath = os.path.join(OUTPUTS_DIR, fname)
            if os.path.exists(fpath):
                with open(fpath, "rb") as f:
                    col_btn.download_button(label, f.read(), file_name=fname, mime="text/csv")
        

# --- PESTAÑA 2: ANÁLISIS ESPECTRAL ---
with tab2:
    if not artifacts:
        st.info("Ejecuta primero el pipeline en la pestaña 1 para visualizar las gráficas espectrales.")
    else:
        st.subheader("Preprocesamiento Quimiométrico SNV")
        c1, c2 = st.columns(2)
        for col, fname, cap in [
            (c1, "01_espectros_crudos.png", "Espectros Crudos (Absorbancia NIR)"),
            (c2, "02_espectros_snv.png", "Espectros Normalizados mediante SNV"),
            (c1, "03_curvas_medias_snv.png", "Curvas Medias SNV por Variedad"),
            (c2, "04_histograma_snv.png", "Histograma de Distribución SNV"),
        ]:
            p = os.path.join(OUTPUTS_DIR, fname)
            if os.path.exists(p):
                col.image(p, caption=cap, use_container_width=True)

        st.divider()
        st.subheader("Reducción de Dimensionalidad (PCA sin Data Leakage y t-SNE)")
        c3, c4 = st.columns(2)
        for col, fname, cap in [
            (c3, "05_pca_pc1_pc2.png", "PCA Scores Plot: PC1 vs PC2"),
            (c4, "06_pca_pc2_pc3.png", "PCA Scores Plot: PC2 vs PC3"),
            (c3, "07_pca_pc1_pc3.png", "PCA Scores Plot: PC1 vs PC3"),
            (c4, "08_tsne_proyeccion.png", "Proyección No Lineal t-SNE (tras PCA)"),
        ]:
            p = os.path.join(OUTPUTS_DIR, fname)
            if os.path.exists(p):
                col.image(p, caption=cap, use_container_width=True)

# --- PESTAÑA 3: EVALUACIÓN STACKING ---
with tab3:
    if not artifacts:
        st.info("Ejecuta primero el pipeline en la pestaña 1 para ver los resultados de evaluación.")
    else:
        _, _, _, meta, df_res = artifacts
        st.subheader("Tabla Comparativa de Modelos Stacking Ensemble (1–4)")
        st.dataframe(df_res, use_container_width=True)

        p_bar = os.path.join(OUTPUTS_DIR, "10_comparativa_metricas.png")
        if os.path.exists(p_bar):
            st.image(p_bar, caption="Comparación de Métricas por Modelo Stacking", use_container_width=True)

        p_cm = os.path.join(OUTPUTS_DIR, "09_matrices_confusion.png")
        if os.path.exists(p_cm):
            st.image(p_cm, caption="Matrices de Confusión sobre el Conjunto de Prueba (30%)", use_container_width=True)

        st.subheader(f"Reporte por Clase — Mejor Modelo ({meta['best_model_name']})")
        st.code(meta["classification_report"], language="text")

        with st.expander("📋 Copiar Resumen Numérico Exacto (Fuente Única de Verdad para el Informe)"):
            resumen_txt = (
                f"Archivos: {meta['n_files']} | Total: {meta['n_total']} | Train: {meta['n_train']} | Test: {meta['n_test']}\n"
                f"PCA Train -> PC1: {meta['pca_variance_pct'][0]}%, PC2: {meta['pca_variance_pct'][1]}%, PC3: {meta['pca_variance_pct'][2]}% | Total: {meta['pca_total_variance_pct']}%\n"
                f"Tiempo total entrenamiento: {meta['total_train_time_s']} s | Latencia individual media: {meta['avg_single_inference_s']} s\n\n"
                f"{df_res.to_string(index=False)}\n\n"
                f"{meta['classification_report']}"
            )
            st.code(resumen_txt, language="text")

# --- PESTAÑA 4: CLASIFICADOR EN TIEMPO REAL ---
with tab4:
    if not artifacts:
        st.info("Entrena el modelo en la pestaña 1 para activar el clasificador en tiempo real.")
    else:
        model, pca, le, meta, _ = artifacts
        st.subheader("Simulador de Clasificación de Nuevas Muestras NIR")
        col1, col2 = st.columns([2, 1])
        with col1:
            sample_file = st.file_uploader("Sube un archivo `.xlsx` con muestras NIR a clasificar", type=["xlsx"], key="infer_uploader")
        with col2:
            ph_text = st.text_input("Valor de pH (opcional, 4.0–6.5)", placeholder="Vacío = Modo solo-NIR")

        if sample_file is not None:
            try:
                ph_val = validate_ph(ph_text)
                df_new = pd.read_excel(io.BytesIO(sample_file.getvalue()))
                missing = [c for c in meta["wl_cols"] if c not in df_new.columns]
                if missing:
                    st.error(f"Faltan {len(missing)} columnas espectrales (ej: {missing[:5]}).")
                else:
                    t0 = time.time()
                    X_new_raw = df_new[meta["wl_cols"]].values
                    X_new_snv = apply_snv(X_new_raw)
                    X_new_pca = pca.transform(X_new_snv)
                    probs = model.predict_proba(X_new_pca)
                    pred_idx = np.argmax(probs, axis=1)
                    preds = le.inverse_transform(pred_idx)
                    confs = probs[np.arange(len(probs)), pred_idx] * 100
                    elapsed = time.time() - t0

                    st.success(f"{len(df_new)} muestra(s) clasificadas en {elapsed:.4f} s | Estado pH: {'Pendiente (Solo-NIR)' if ph_val is None else ph_val}")

                    df_out = pd.DataFrame({
                        "Fila": np.arange(len(df_new)),
                        "Variedad_Predicha": preds,
                        "Confianza (%)": np.round(confs, 2),
                    })
                    if "Sample_ID" in df_new.columns:
                        df_out.insert(1, "Sample_ID", df_new["Sample_ID"].values)
                    if "Variedad" in df_new.columns:
                        df_out["Variedad_Real"] = df_new["Variedad"].values

                    c_left, c_right = st.columns([1.2, 1])
                    with c_left:
                        st.dataframe(df_out, use_container_width=True, height=300)
                        st.download_button("Descargar predicciones (.csv)", df_out.to_csv(index=False).encode("utf-8"), "predicciones_nir.csv", "text/csv")
                    with c_right:
                        idx_sel = st.number_input("Inspeccionar fila", min_value=0, max_value=len(df_new) - 1, value=0, step=1)
                        st.metric("Predicción", preds[idx_sel], f"Confianza: {confs[idx_sel]:.2f}%")
                        prob_df = pd.DataFrame({
                            "Variedad": meta["class_names"],
                            "Probabilidad (%)": np.round(probs[idx_sel] * 100, 2),
                        }).set_index("Variedad")
                        st.bar_chart(prob_df)

                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.4), dpi=110)
                    wls = np.array(meta["wavelengths"])
                    ax1.plot(wls, X_new_raw[idx_sel], color="#1f77b4")
                    ax1.set_title(f"Espectro Crudo (Fila {idx_sel})")
                    ax1.set_xlabel("Wavelength (nm)")
                    ax1.set_ylabel("Absorbance (A.U.)")
                    ax2.plot(wls, X_new_snv[idx_sel], color="#2ca02c")
                    ax2.set_title(f"Espectro SNV (Fila {idx_sel})")
                    ax2.set_xlabel("Wavelength (nm)")
                    ax2.set_ylabel("Absorbance (SNV)")
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
            except ValueError as ve:
                st.warning(str(ve))
            except Exception as e:
                st.error(f"Error al clasificar: {e}")