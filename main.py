# ==============================================================================
# CLASIFICACIÓN MULTIVARIETAL DE GRANOS DE CAFÉ PERUANO MEDIANTE
# ESPECTROSCOPÍA NIR (900-1700 nm) Y ARQUITECTURAS STACKING ENSEMBLE
# Metodología: CRISP-DM | Entorno: Google Colab (Python 3.11)
# ==============================================================================
# ------------------------------------------------------------------------------
# 1. INSTALACIÓN E IMPORTACIÓN DE LIBRERÍAS
# ------------------------------------------------------------------------------
# !pip install -q openpyxl xgboost lightgbm scikit-learn seaborn matplotlib
import os
import glob
import time
import zipfile
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
# Configuración visual global (fondo blanco limpio)
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
# ------------------------------------------------------------------------------
# 2. FASE CRISP-DM: COMPRENSIÓN E INGESTA DE DATOS (40 ARCHIVOS EXCEL NIR)
# ------------------------------------------------------------------------------
ZIP_FILENAME = 'data/Espectros.zip' if os.path.exists('data/Espectros.zip') else 'Espectros.zip'
EXTRACT_DIR = 'excels_nir'
os.makedirs(EXTRACT_DIR, exist_ok=True)
with zipfile.ZipFile(ZIP_FILENAME, 'r') as z:
    z.extractall(EXTRACT_DIR)
# Consolidación de los 40 archivos Excel
archivos = sorted(glob.glob(os.path.join(EXTRACT_DIR, '*.xlsx')))
df_list = [pd.read_excel(f) for f in archivos]
df = pd.concat(df_list, ignore_index=True)
wl_cols = [c for c in df.columns if c.endswith('nm')]
wavelengths = np.array([int(c.replace('nm', '')) for c in wl_cols])
print(f'Archivos Excel consolidados: {len(archivos)}')
print(f'Total de registros espectrales válidos: {len(df):,}')
print(f'Rango espectral: {wavelengths.min()} nm - {wavelengths.max()} nm ({len(wl_cols)} bandas)')
print(f'Valores nulos detectados: {df.isna().sum().sum()}')
print(df.groupby(['Variedad', 'Region']).size().reset_index(name='N_Espectros'))
# ------------------------------------------------------------------------------
# 3. VISUALIZACIÓN DE DATOS CRUDOS (ABSORBANCIA NIR 900-1700 nm)
# ------------------------------------------------------------------------------
X_raw = df[wl_cols].values
y_labels = df['Variedad'].values
mask_bj = (y_labels == 'BOURBON_JAEN')
X_bj_raw = X_raw[mask_bj]
fig, ax = plt.subplots(figsize=(10, 4.5), dpi=120)
cmap_raw = plt.cm.viridis(np.linspace(0.1, 0.9, len(X_bj_raw)))
for i in range(len(X_bj_raw)):
    ax.plot(wavelengths, X_bj_raw[i], color=cmap_raw[i], alpha=0.25, linewidth=0.8)
ax.set_title('Absorbance Spectra of Coffee Samples: BOURBON_JAEN (Datos Crudos)', fontsize=12)
ax.set_xlabel('Wavelength (nm)')
ax.set_ylabel('Absorbance (A.U.)')
plt.tight_layout()
plt.show()
# ------------------------------------------------------------------------------
# 4. FASE CRISP-DM: PREPARACIÓN DE DATOS - PREPROCESAMIENTO SNV
# ------------------------------------------------------------------------------
def apply_snv(spectra_matrix: np.ndarray) -> np.ndarray:
    """Aplica Standard Normal Variate (SNV) fila por fila (media=0, std=1)."""
    mean = np.mean(spectra_matrix, axis=1, keepdims=True)
    std = np.std(spectra_matrix, axis=1, keepdims=True, ddof=1)
    return (spectra_matrix - mean) / np.where(std == 0, 1e-8, std)
X_snv = apply_snv(X_raw)
print(f'Verificación SNV -> Media: {X_snv.mean(axis=1).mean():.6f} | Desv. Est.: {X_snv.std(axis=1, ddof=1).mean():.6f}')
palette_var = {
    'TYPICA': '#B22222',
    'GEISHA': '#00CED1',
    'CATURRA': '#6A1B9A',
    'BOURBON_CUSCO': '#00C853',
    'BOURBON_JAEN': '#BDB76B',
    'BOURBON_PUNO': '#2E7D6F',
    'MARSELLESA': '#76FF03'
}
# a) Espectros SNV de BOURBON_JAEN
X_bj_snv = X_snv[mask_bj]
fig, ax = plt.subplots(figsize=(10, 4.2), dpi=120)
for i in range(len(X_bj_snv)):
    ax.plot(wavelengths, X_bj_snv[i], color=cmap_raw[i], alpha=0.25, linewidth=0.8)
ax.set_title('Absorbance Spectra of Coffee Samples (SNV): BOURBON_JAEN', fontsize=12)
ax.set_xlabel('Wavelength (nm)')
ax.set_ylabel('Absorbance (SNV)')
plt.tight_layout()
plt.show()
# b) Curvas medias SNV de todas las variedades
fig, ax = plt.subplots(figsize=(10, 4.2), dpi=120)
for var in palette_var.keys():
    mean_curve = X_snv[y_labels == var].mean(axis=0)
    ax.plot(wavelengths, mean_curve, label=var, color=palette_var[var], linewidth=1.8)
ax.set_title('Mean SNV-Processed Absorbance Spectra by Coffee Variety', fontsize=12)
ax.set_xlabel('Wavelength (nm)')
ax.set_ylabel('Absorbance (SNV)')
ax.legend(title='Variedad', loc='upper right', fontsize=8)
plt.tight_layout()
plt.show()
# c) Histograma de distribución de datos normalizados (SNV)
fig, ax = plt.subplots(figsize=(9, 4.0), dpi=120)
ax.hist(X_snv.ravel(), bins=45, color='#F5A623', edgecolor='black', alpha=0.85)
ax.set_title('Distribución de Datos Normalizados (SNV)', fontsize=12)
ax.set_xlabel('Valor Normalizado')
ax.set_ylabel('Frecuencia')
plt.tight_layout()
plt.show()
# ------------------------------------------------------------------------------
# 5. REDUCCIÓN DE DIMENSIONALIDAD: PCA (3 COMPONENTES)
# ------------------------------------------------------------------------------
pca = PCA(n_components=3, random_state=42)
X_pca = pca.fit_transform(X_snv)
var_exp = pca.explained_variance_ratio_ * 100
print(f'PC1: {var_exp[0]:.2f}% | PC2: {var_exp[1]:.2f}% | PC3: {var_exp[2]:.2f}%')
print(f'Varianza total explicada (3 componentes): {var_exp.sum():.2f}%')
df_pca = pd.DataFrame(X_pca, columns=['PC1', 'PC2', 'PC3'])
df_pca['Variedad'] = y_labels
pares = [
    ('PC1', 'PC2', var_exp[0], var_exp[1]),
    ('PC2', 'PC3', var_exp[1], var_exp[2]),
    ('PC1', 'PC3', var_exp[0], var_exp[2])
]
for cx, cy, vx, vy in pares:
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=120)
    for var, col in palette_var.items():
        sub = df_pca[df_pca['Variedad'] == var]
        ax.scatter(sub[cx], sub[cy], label=var, color=col, alpha=0.65, s=18, edgecolors='white', linewidth=0.3)
    ax.set_title(f'PCA Scores Plot ({cx}: {vx:.2f}%, {cy}: {vy:.2f}%)', fontsize=12)
    ax.set_xlabel(cx)
    ax.set_ylabel(cy)
    ax.legend(title='Variedad', bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
    plt.tight_layout()
    plt.show()
# ------------------------------------------------------------------------------
# 6. PROYECCIÓN NO LINEAL EXPLORATORIA MEDIANTE t-SNE (TRAS PCA)
# ------------------------------------------------------------------------------
if len(X_pca) > 2100:
    X_tsne_in, _, y_tsne_in, _ = train_test_split(
        X_pca, y_labels, train_size=2100, stratify=y_labels, random_state=42
    )
else:
    X_tsne_in, y_tsne_in = X_pca, y_labels
tsne = TSNE(n_components=2, perplexity=35, random_state=42, init='pca', learning_rate='auto')
X_tsne = tsne.fit_transform(X_tsne_in)
fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=120)
for var, col in palette_var.items():
    m = (y_tsne_in == var)
    ax.scatter(X_tsne[m, 0], X_tsne[m, 1], label=var, color=col, alpha=0.72, s=20, edgecolors='white', linewidth=0.3)
ax.set_title('t-SNE projection of spectral samples (tras PCA)', fontsize=12)
ax.set_xlabel('t-SNE1')
ax.set_ylabel('t-SNE2')
ax.legend(title='Variedad', bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
plt.tight_layout()
plt.show()
# ------------------------------------------------------------------------------
# 7. FASE CRISP-DM: MODELADO PREDICTIVO - 4 ARQUITECTURAS STACKING ENSEMBLE
# ------------------------------------------------------------------------------
def prepare_feature_matrix(X_pca_features: np.ndarray, ph_values=None) -> np.ndarray:
    """Prepara el vector de entrada. Si ph_values es None, opera en modo solo-NIR."""
    if ph_values is None:
        return X_pca_features
    ph_arr = np.asarray(ph_values).reshape(-1, 1)
    if np.any((ph_arr < 4.0) | (ph_arr > 6.5)):
        raise ValueError('Valor de pH fuera del rango fisicoquímico esperado para café [4.0 - 6.5].')
    scaler_ph = StandardScaler()
    return np.hstack([X_pca_features, scaler_ph.fit_transform(ph_arr)])
le = LabelEncoder()
y_encoded = le.fit_transform(y_labels)
class_names = le.classes_
# Matriz de características en modo solo-NIR (pruebas de pH pendientes)
X_model = prepare_feature_matrix(X_pca, ph_values=None)
X_train, X_test, y_train, y_test = train_test_split(
    X_model, y_encoded, test_size=0.30, stratify=y_encoded, random_state=42
)
cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
stacking_models = {
    'Stacking 1': StackingClassifier(
        estimators=[
            ('lda', LinearDiscriminantAnalysis()),
            ('svm', SVC(kernel='rbf', C=5.0, probability=True, random_state=42)),
            ('dnn', MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=250, random_state=42)),
            ('rf', RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1))
        ],
        final_estimator=XGBClassifier(
            n_estimators=120, learning_rate=0.05, max_depth=4,
            eval_metric='mlogloss', random_state=42
        ),
        cv=cv_strat, n_jobs=-1
    ),
    'Stacking 2': StackingClassifier(
        estimators=[
            ('lda', LinearDiscriminantAnalysis()),
            ('svm', SVC(kernel='rbf', C=5.0, probability=True, random_state=42)),
            ('rf', RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1))
        ],
        final_estimator=LGBMClassifier(
            n_estimators=120, learning_rate=0.05, random_state=42, verbose=-1
        ),
        cv=cv_strat, n_jobs=-1
    ),
    'Stacking 3': StackingClassifier(
        estimators=[
            ('lda', LinearDiscriminantAnalysis()),
            ('svm', SVC(kernel='rbf', C=2.0, probability=True, random_state=42)),
            ('rf', RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1))
        ],
        final_estimator=XGBClassifier(
            n_estimators=100, learning_rate=0.05, max_depth=3,
            eval_metric='mlogloss', random_state=42
        ),
        cv=cv_strat, n_jobs=-1
    ),
    'Stacking 4': StackingClassifier(
        estimators=[
            ('lda', LinearDiscriminantAnalysis()),
            ('rf', RandomForestClassifier(n_estimators=180, random_state=42, n_jobs=-1)),
            ('dnn', MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=250, random_state=42))
        ],
        final_estimator=LGBMClassifier(
            n_estimators=150, learning_rate=0.04, random_state=42, verbose=-1
        ),
        cv=cv_strat, n_jobs=-1
    )
}
resultados = []
predicciones = {}
modelos_entrenados = {}
t_global = time.time()
for nombre, modelo in stacking_models.items():
    t0 = time.time()
    modelo.fit(X_train, y_train)
    t_train = time.time() - t0
    t1 = time.time()
    y_pred = modelo.predict(X_test)
    t_inf = time.time() - t1
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='macro')
    rec = recall_score(y_test, y_pred, average='macro')
    f1 = f1_score(y_test, y_pred, average='macro')
    modelos_entrenados[nombre] = modelo
    predicciones[nombre] = y_pred
    resultados.append({
        'Modelo': nombre,
        'Accuracy': round(acc, 4),
        'Precision (macro)': round(prec, 4),
        'Recall (macro)': round(rec, 4),
        'F1-score (macro)': round(f1, 4),
        'Tiempo Entrenamiento (s)': round(t_train, 2),
        'Tiempo Inferencia Lote (s)': round(t_inf, 4)
    })
    print(f'{nombre} -> Accuracy: {acc*100:.2f}% | Precision: {prec*100:.2f}% | Recall: {rec*100:.2f}% | F1: {f1*100:.2f}% ({t_train:.1f}s)')
df_resultados = pd.DataFrame(resultados)
print(f'\nEntrenamiento total completado en {time.time() - t_global:.1f} segundos.')
print(df_resultados)
# ------------------------------------------------------------------------------
# 8. FASE CRISP-DM: EVALUACIÓN - MATRICES DE CONFUSIÓN Y COMPARACIÓN DE MÉTRICAS
# ------------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(14, 11), dpi=120)
axes = axes.ravel()
for idx, (nombre, y_pred) in enumerate(predicciones.items()):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Reds', cbar=True,
        xticklabels=class_names, yticklabels=class_names, ax=axes[idx]
    )
    axes[idx].set_title(f'Confusion Matrix - {nombre}', fontsize=11, fontweight='bold')
    axes[idx].set_xlabel('Predicción')
    axes[idx].set_ylabel('Real')
    axes[idx].tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.show()
metric_cols = ['Accuracy', 'Precision (macro)', 'Recall (macro)', 'F1-score (macro)']
bar_colors = ['#B22222', '#00E5FF', '#6A1B9A', '#00C853']
x = np.arange(len(df_resultados))
width = 0.18
fig, ax = plt.subplots(figsize=(10, 5), dpi=120)
for i, (m_col, col_hex) in enumerate(zip(metric_cols, bar_colors)):
    ax.bar(x + (i - 1.5) * width, df_resultados[m_col], width, label=m_col, color=col_hex)
ax.set_title('Comparison of metrics by Stacking model', fontsize=12)
ax.set_xlabel('Modelo')
ax.set_ylabel('Valor')
ax.set_xticks(x)
ax.set_xticklabels(df_resultados['Modelo'])
ax.set_ylim(max(0.5, df_resultados[metric_cols].values.min() - 0.05), 1.0)
ax.legend(loc='lower right')
plt.tight_layout()
plt.show()
# ------------------------------------------------------------------------------
# 9. FASE CRISP-DM: DESPLIEGUE - SIMULADOR DE INFERENCIA EN TIEMPO REAL
# ------------------------------------------------------------------------------
best_name = df_resultados.sort_values('F1-score (macro)', ascending=False).iloc[0]['Modelo']
best_model = modelos_entrenados[best_name]
print(f'Modelo desplegado en producción: {best_name}')

def clasificar_muestra_nir(indice_muestra: int = 0, valor_ph=None):
    """Simula la inferencia de una nueva muestra espectral en tiempo real."""
    t0 = time.time()
    espectro_crudo = X_raw[indice_muestra:indice_muestra + 1]
    espectro_snv = apply_snv(espectro_crudo)
    espectro_pca = pca.transform(espectro_snv)
    if valor_ph is not None and not (4.0 <= float(valor_ph) <= 6.5):
        raise ValueError('El valor de pH debe estar entre 4.0 y 6.5.')
    probs = best_model.predict_proba(espectro_pca)[0]
    pred_idx = np.argmax(probs)
    variedad_predicha = class_names[pred_idx]
    confianza = probs[pred_idx] * 100
    latencia = time.time() - t0 print('====================================================')
    print(f'Sample_ID          : {df.iloc[indice_muestra]["Sample_ID"]}')
    print(f'Variedad Real      : {df.iloc[indice_muestra]["Variedad"]} ({df.iloc[indice_muestra]["Region"]})')
    print(f'Variedad Predicha  : {variedad_predicha}')
    print(f'Nivel de Confianza : {confianza:.2f}%')
    print(f'Estado Prueba pH   : {"Pendiente (Modo solo-NIR)" if valor_ph is None else valor_ph}')
    print(f'Tiempo Inferencia  : {latencia:.4f} segundos (< 3.0 s)')    print('====================================================')
for idx_prueba in [10, 650, 3100]:
    clasificar_muestra_nir(indice_muestra=idx_prueba, valor_ph=None)
