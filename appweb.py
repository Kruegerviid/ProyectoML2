import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np

# 1. Configuración de la página web (Layout ancho obligatorio para diseño horizontal)
st.set_page_config(page_title="CIRS - Sistema Inteligente de Residuos", page_icon="♻️", layout="wide")

# Ocultar menús por defecto de Streamlit y ajustar márgenes
st.markdown("""
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .block-container {padding-top: 1.5rem; padding-bottom: 1.5rem;}
    /* Estilizar las barras de progreso nativas para que se vean más estéticas */
    .stProgress > div > div > div > div {
        background-color: #3b82f6;
    }
    </style>
""", unsafe_allow_html=True)

# 2. Definir las clases e íconos para el desglose amigable
clases = ['Alimentos', 'Baterias', 'Carton', 'Desechos', 'Metal', 'Papel', 'Plastico', 'Ropa', 'Vidrio', 'Zapatos']
iconos_clases = {
    'Alimentos': '🍏', 'Baterias': '🔋', 'Carton': '📦', 'Desechos': '🗑️', 'Metal': '🥫',
    'Papel': '📄', 'Plastico': '🥤', 'Ropa': '👕', 'Vidrio': '🍾', 'Zapatos': '👟'
}

# 3. Función optimizada para cargar el modelo en caché
@st.cache_resource
def cargar_modelo():
    modelo = models.resnet18(weights=None)
    num_ftrs = modelo.fc.in_features
    modelo.fc = nn.Linear(num_ftrs, 10)
    ruta_modelo = 'modelo_basura_95.pth' 
    modelo.load_state_dict(torch.load(ruta_modelo, map_location=torch.device('cpu')))
    modelo.eval()
    return modelo

# 4. Pipeline de Transformaciones (Idéntico al del entrenamiento del cuaderno)
transformacion = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Cargar la red neuronal
try:
    net = cargar_modelo()
except Exception as e:
    st.error(f"Error al cargar el archivo 'modelo_basura_95.pth'. Detalles: {e}")
    st.stop()

# =========================================================================
# BANNER PRINCIPAL DE LA APLICACIÓN
# =========================================================================
st.markdown("""
    <div style="background-color: #f0f7f4; padding: 18px; border-radius: 12px; margin-bottom: 20px; border-left: 5px solid #2e7d32;">
        <h1 style="color: #1b5e20; margin: 0; font-size: 30px; font-weight: bold;">♻️ CIRS: Clasificador Inteligente de Residuos</h1>
        <p style="color: #4e5d4e; margin: 4px 0 0 0; font-size: 14px;">Módulo de Visión Computacional para la segregación automatizada de materiales — Politécnico Grancolombiano</p>
    </div>
""", unsafe_allow_html=True)

# Crear la distribución horizontal (40% panel izquierdo para capturas, 60% panel derecho para resultados)
col_izquierda, col_derecha = st.columns([2, 3], gap="large")

# =========================================================================
# COLUMNA IZQUIERDA: PANEL DE CAPTURA (CÁMARA / ARCHIVO)
# =========================================================================
with col_izquierda:
    st.markdown("<h3 style='color: #2c3e50; margin-top:0; font-size:20px;'>📸 Entrada de Imagen</h3>", unsafe_allow_html=True)
    
    metodo_entrada = st.radio(
        "Selecciona el método de entrada:",
        ["📁 Cargar foto desde el equipo", "📷 Usar cámara web en vivo"],
        horizontal=True,
        label_visibility="collapsed"
    )
    
    imagen_pil = None
    
    if "📁" in metodo_entrada:
        archivo_cargado = st.file_uploader("Arrastra o selecciona la imagen del residuo", type=["jpg", "jpeg", "png"])
        if archivo_cargado is not None:
            imagen_pil = Image.open(archivo_cargado)
    else:
        foto_camara = st.camera_input("Enfoca el residuo frente al lente")
        if foto_camara is not None:
            imagen_pil = Image.open(foto_camara)
            
    if imagen_pil is not None:
        st.markdown("<br>", unsafe_allow_html=True)
        st.image(imagen_pil, caption="Muestra capturada para el sistema", use_container_width=True)

# =========================================================================
# COLUMNA DERECHA: VEREDICTO PRINCIPAL Y DESGLOSE DE BARRAS POR ELEMENTO
# =========================================================================
with col_derecha:
    st.markdown("<h3 style='color: #2c3e50; margin-top:0; font-size:20px;'>🎯 Veredicto y Análisis de Confianza</h3>", unsafe_allow_html=True)
    
    if imagen_pil is None:
        st.markdown("""
            <div style="border: 2px dashed #b0bec5; padding: 75px 20px; border-radius: 12px; text-align: center; color: #78909c; margin-top: 10px;">
                <span style="font-size: 45px;">🤖</span>
                <h4 style="margin: 10px 0 0 0; color: #546e7a;">Esperando material para análisis...</h4>
                <p style="font-size: 13px; margin: 5px 0 0 0;">Carga un archivo o activa la cámara en el módulo izquierdo para calcular el destino ecológico y las probabilidades por elemento.</p>
            </div>
        """, unsafe_allow_html=True)
    else:
        # 1. Inferencia del modelo
        imagen_tensor = transformacion(imagen_pil).unsqueeze(0)
        
        with torch.no_grad():
            salidas = net(imagen_tensor)
            probabilidades = torch.nn.functional.softmax(salidas, dim=1)[0].cpu().numpy()
        
        # Crear un diccionario ordenado de mayor a menor probabilidad
        predicciones = sorted(
            zip(clases, probabilidades), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        clase_predicha, certeza_max = predicciones[0]
        certeza_pct = certeza_max * 100

        # 2. Lógica de asignación de canecas según normativa colombiana
        if clase_predicha in ['Carton', 'Papel', 'Plastico', 'Metal', 'Vidrio']:
            caneca = "CANECA BLANCA"
            color_fondo = "#ffffff"
            color_texto = "#1e293b"
            color_borde = "#2e7d32"
            icono = "♻️"
            subtexto = "Residuos Aprovechables Limpios y Secos"
        elif clase_predicha == 'Alimentos':
            caneca = "CANECA VERDE"
            color_fondo = "#2e7d32"
            color_texto = "#ffffff"
            color_borde = "#1b5e20"
            icono = "🍏"
            subtexto = "Residuos Orgánicos Aprovechables"
        elif clase_predicha == 'Desechos':
            caneca = "CANECA NEGRA"
            color_fondo = "#1e293b"
            color_texto = "#ffffff"
            color_borde = "#0f172a"
            icono = "🗑️"
            subtexto = "Residuos No Aprovechables comunes"
        else:
            caneca = "PUNTO ESPECIAL"
            color_fondo = "#fff3e0"
            color_texto = "#e65100"
            color_borde = "#ffb74d"
            icono = "⚠️"
            subtexto = "Contenedor Posconsumo / Recolección Especial"

        # 3. Renderizado de Tarjeta Principal (Superior)
        html_resultado = f"""
        <div style="background-color: {color_fondo}; padding: 22px; border-radius: 12px; text-align: center; 
                    box-shadow: 0 4px 15px rgba(0,0,0,0.06); border: 2px solid {color_borde}; margin-top: 5px; margin-bottom: 20px;">
            <p style="color: {color_texto if color_fondo!='#ffffff' else '#64748b'}; margin: 0; font-size: 13px; text-transform: uppercase; letter-spacing: 1px; font-weight: bold;">Clasificación Principal</p>
            <h2 style="color: {color_texto}; margin: 3px 0 8px 0; font-size: 32px; font-weight: bold;">{clase_predicha} ({certeza_pct:.1f}%)</h2>
            <div style="font-size: 38px; margin: 5px 0; font-weight: 900; color: {color_texto};">{icono} {caneca}</div>
            <p style="color: {color_texto if color_fondo!='#ffffff' else '#334155'}; font-size: 14px; margin: 0; font-style: italic;">{subtexto}</p>
        </div>
        """
        st.markdown(html_resultado, unsafe_allow_html=True)
        
        # 4. SISTEMA DE BARRAS HORIZONTALES (CORREGIDO EL ARGUMENTO AQUÍ)
        st.markdown("<h4 style='color: #34495e; margin-bottom: 12px; font-size:16px;'>📊 Distribución Probabilística por Elemento:</h4>", unsafe_allow_html=True)
        
        # Mostramos solo las clases que tengan una probabilidad perceptible
        for clase_item, prob_item in predicciones:
            prob_pct = prob_item * 100
            if prob_pct >= 0.1:
                # Usar columnas internas para alinear perfectamente
                c_nombre, c_barra, c_pct = st.columns([3, 6, 1.5])
                
                with c_nombre:
                    st.markdown(f"<p style='margin:0; font-size:14px;'>{iconos_clases[clase_item]} <b>{clase_item}</b></p>", unsafe_allow_html=True)
                
                with c_barra:
                    st.progress(float(prob_item))
                    
                with c_pct:
                    st.markdown(f"<p style='margin:0; font-size:14px; text-align:right; color:#475569;'><b>{prob_pct:.2f}%</b></p>", unsafe_allow_html=True)
# cd 'onedrive\Documents\Poli\Machine Learning II\ProyectoML2'
# python -m streamlit run appweb.py
