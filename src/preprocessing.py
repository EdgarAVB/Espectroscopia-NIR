import os
import glob
import zipfile
import numpy as np
import pandas as pd


def load_spectra_from_zip(zip_path: str, extract_dir: str = "excels_nir"):
    """Extrae y consolida todos los archivos Excel NIR de forma recursiva."""
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"No se encontró el archivo: {zip_path}")

    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_dir)

    archivos = sorted(
        f for f in glob.glob(os.path.join(extract_dir, "**", "*.xlsx"), recursive=True)
        if not os.path.basename(f).startswith("~$")
    )
    if not archivos:
        raise ValueError(f"No se encontraron archivos .xlsx dentro de {zip_path}")

    df_list = [pd.read_excel(f) for f in archivos]
    df = pd.concat(df_list, ignore_index=True)

    wl_cols = [c for c in df.columns if str(c).strip().endswith("nm")]
    wl_cols = sorted(wl_cols, key=lambda c: int(str(c).replace("nm", "").strip()))
    wavelengths = np.array([int(str(c).replace("nm", "").strip()) for c in wl_cols])

    return df, wl_cols, wavelengths, len(archivos)


def apply_snv(spectra_matrix: np.ndarray) -> np.ndarray:
    """Aplica Standard Normal Variate (SNV) fila por fila (media=0, std=1)."""
    spectra_matrix = np.asarray(spectra_matrix, dtype=np.float64)
    if spectra_matrix.ndim == 1:
        spectra_matrix = spectra_matrix.reshape(1, -1)
    mean = np.mean(spectra_matrix, axis=1, keepdims=True)
    std = np.std(spectra_matrix, axis=1, keepdims=True, ddof=1)
    return (spectra_matrix - mean) / np.where(std == 0, 1e-8, std)


def validate_ph(valor_ph):
    """Valida el rango fisicoquímico de pH para café [4.0 - 6.5]."""
    if valor_ph is None or str(valor_ph).strip() == "":
        return None
    ph = float(valor_ph)
    if not (4.0 <= ph <= 6.5):
        raise ValueError("El valor de pH debe estar entre 4.0 y 6.5.")
    return ph