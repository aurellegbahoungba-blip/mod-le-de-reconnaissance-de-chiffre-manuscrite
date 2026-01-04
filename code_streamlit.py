# -*- coding: utf-8 -*-
"""
Created on Sun Jan  4 21:51:02 2026

@author: hp
"""

# -*- coding: utf-8 -*-
"""
Created on Sun Jan  4 21:05:56 2026

@author: hp
"""

# -*- coding: utf-8 -*-
"""
Created on Sun Jan  4 21:05:56 2026
@author: hp
"""

# =========================================================
# ✍️ Reconnaissance de chiffre manuscrit (Photo → MNIST)
# Pipeline robuste + CNN
# =========================================================

# ------------------ IMPORTS ------------------
import streamlit as st
import numpy as np
import cv2
from PIL import Image
from rembg import remove
import scipy.ndimage as ndi
import tensorflow as tf
import os

# ------------------ CONFIG STREAMLIT ------------------
st.set_page_config(
    page_title="Reconnaissance de chiffres manuscrits",
    page_icon="✍️",
    layout="centered"
)

st.title("✍️ Reconnaissance de chiffre manuscrit")
st.write("Téléverse une **photo réelle** d’un chiffre manuscrit.")

# =========================================================
# 📦 CHARGEMENT DU MODÈLE (CHEMIN RELATIF)
# =========================================================
@st.cache_resource
def load_cnn_model():
    model_path = os.path.join(os.path.dirname(__file__), "mnistmodel.keras")
    return tf.keras.models.load_model(model_path)

st.info("Chargement du modèle pré-entraîné...")

try:
    model = load_cnn_model()
    model_loaded = True
    st.success("✅ Modèle prêt à prédire !")
except Exception as e:
    model_loaded = False
    st.error("❌ Impossible de charger le modèle.")
    st.exception(e)

# =========================================================
# 🔄 PIPELINE ROBUSTE DE PRÉTRAITEMENT
# =========================================================
def preprocess_photo_mnist(img_pil, size=28):

    # Étape 0 : suppression de l’arrière-plan
    img_pil = remove(img_pil)

    # Étape 1 : niveaux de gris
    img_gray = img_pil.convert("L")
    img_np = np.array(img_gray)

    # Étape 2 : débruitage
    img_blur = cv2.GaussianBlur(img_np, (5, 5), 0)

    # Étape 3 : détection du fond
    fond_clair = img_blur.mean() > 127

    # Étape 4 : binarisation temporaire
    thresh_type = cv2.THRESH_BINARY_INV if fond_clair else cv2.THRESH_BINARY
    _, img_bin = cv2.threshold(
        img_blur, 0, 255,
        thresh_type + cv2.THRESH_OTSU
    )

    coords = cv2.findNonZero(img_bin)
    if coords is None:
        return None, None

    # Étape 5 : extraction ROI depuis le grayscale
    x, y, w, h = cv2.boundingRect(coords)
    roi = img_np[y:y+h, x:x+w]

    # Étape 6 : redimensionnement proportionnel
    roi_pil = Image.fromarray(roi)
    roi_pil.thumbnail((20, 20), Image.Resampling.LANCZOS)

    # Étape 7 : centrage par centre de masse
    roi_np = np.array(roi_pil)
    cy, cx = ndi.center_of_mass(roi_np)

    canvas = Image.new("L", (size, size), 0)
    left = int(size / 2 - cx)
    top = int(size / 2 - cy)
    canvas.paste(roi_pil, (left, top))

    # Normalisation MNIST
    img_final = np.array(canvas).astype(np.float32)
    img_final = (img_final - img_final.min()) / (img_final.max() - img_final.min() + 1e-8)
    img_final = img_final.reshape(1, size, size, 1)

    return img_final, canvas

# =========================================================
# 🖼️ INTERFACE UTILISATEUR
# =========================================================
uploaded_file = st.file_uploader(
    "📸 Téléverse une image (jpg, png)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file and model_loaded:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Image originale", width=250)

    with st.spinner("Prétraitement et prédiction en cours..."):
        img_processed, img_visu = preprocess_photo_mnist(image)

    if img_processed is None:
        st.error("❌ Impossible de détecter un chiffre sur cette image.")
    else:
        prediction = model.predict(img_processed)
        digit = np.argmax(prediction)
        confidence = np.max(prediction)

        st.image(img_visu, caption="Image prétraitée (28×28)", width=150)
        st.success(f"🧠 Chiffre prédit : **{digit}**")
        st.info(f"📊 Confiance : **{confidence * 100:.2f} %**")

elif uploaded_file and not model_loaded:
    st.warning("⚠️ Le modèle n’est pas chargé.")

# ========================================================