
import tensorflow as tf
import streamlit as st
import numpy as np
import pandas as pd
import sklearn
import scipy
import matplotlib
import seaborn
import plotly
import optuna
import keras_tuner
import imblearn
import joblib

print("=" * 45)
print("VERIFICATION DES DEPENDANCES")
print("=" * 45)

libraries = {
    "TensorFlow": tf.__version__,
    "Streamlit": st.__version__,
    "NumPy": np.__version__,
    "Pandas": pd.__version__,
    "Scikit-learn": sklearn.__version__,
    "SciPy": scipy.__version__,
    "Matplotlib": matplotlib.__version__,
    "Seaborn": seaborn.__version__,
    "Plotly": plotly.__version__,
    "Optuna": optuna.__version__,
    "Keras Tuner": keras_tuner.__version__,
    "Imbalanced-learn": imblearn.__version__,
    "Joblib": joblib.__version__
}

for name, version in libraries.items():
    print(f"{name}: {version}")

print("=" * 45)
print("VERIFICATION TERMINEE")
print("GPU disponible :", tf.config.list_physical_devices('GPU'))
print("=" * 45)
