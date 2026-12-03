# Visión Computacional para el Reconocimiento de la Lengua de Señas en el Perú

**Universidad de Lima | Facultad de Ingeniería**

**Curso:** Inteligencia Artificial Aplicada  
**Grupo:** 05  
**Ciclo:** 2026-2

## 1. Descripción del proyecto

Este proyecto desarrolla un prototipo académico de reconocimiento de gestos y señas de la Lengua de Señas Peruana (LSP) mediante técnicas de visión computacional e inteligencia artificial.

El sistema utiliza una cámara para detectar las manos, analizar sus posiciones y movimientos e identificar las señas previamente entrenadas.

El proyecto está relacionado con el **Objetivo de Desarrollo Sostenible 10: Reducción de las desigualdades**.

## 2. Tecnologías utilizadas

- **Python:** lenguaje de programación.
- **MediaPipe:** detección de 21 puntos de referencia por mano.
- **OpenCV:** procesamiento de imágenes y video.
- **Random Forest:** reconocimiento de gestos y señas estáticas.
- **LSTM:** reconocimiento de señas dinámicas.
- **Streamlit:** desarrollo de la interfaz web.
- **GitHub:** alojamiento del código y control de versiones.
- **Streamlit Community Cloud:** publicación del prototipo.

## 3. Funcionamiento del prototipo

El reconocimiento se realiza mediante las siguientes etapas:

1. Selección de gestos y señas.
2. Captura y etiquetado de muestras.
3. Detección de manos mediante MediaPipe.
4. Extracción de vectores de 134 características.
5. Entrenamiento y evaluación de modelos Random Forest y LSTM.
6. Desarrollo de la aplicación web con Python y Streamlit.
7. Publicación y reconocimiento de señas desde un navegador.

## 4. Reconocimiento implementado

El prototipo permite identificar un conjunto limitado de gestos, señas y letras previamente entrenados.

**Letras estáticas:** A, B, C, D, E, W y X.

**Letra dinámica:** Z.

Además, el sistema incluye gestos estáticos y señas dinámicas desarrollados durante las primeras etapas del proyecto.

## 5. Acceso al prototipo

**Aplicación web:**

https://lsp-prueba-2026-grupo5-ia-aplicada-376.streamlit.app/

El usuario puede acceder desde su navegador, autorizar el uso de la cámara y seleccionar el tipo de reconocimiento.

## 6. Limitaciones y mejoras futuras

Esta versión es un prototipo experimental. Reconoce únicamente las clases entrenadas, no traduce conversaciones completas y todavía no implementa todo el abecedario dactilológico.

Como mejoras futuras se propone ampliar el vocabulario, incorporar más muestras de diferentes usuarios, mejorar la precisión y reducir los problemas de latencia.

## 7. Integrantes — Grupo 05

- Palacios Porras Renato Adriano
- Campos Morote Franco André
- Coronel Castillo Dhayron Enrique
- Azula Díaz José Stefano

---

**Proyecto académico — Universidad de Lima, 2026.**
