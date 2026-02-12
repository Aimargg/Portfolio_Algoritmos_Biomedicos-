# 🧬 Biomedical AI & Computer Vision Lab

> **Academic Portfolio** | Grado en Ingeniería Biomédica

Este repositorio consolida implementaciones algorítmicas avanzadas en **Machine Learning**, **Visión Artificial (PDI)** y **Procesado de Imagen Médica 3D (AIM)**.
El objetivo es demostrar la capacidad técnica para resolver problemas clínicos mediante pipelines computacionales robustos.

---

## 🧠 1. Machine Learning: Predicción de Salud Fetal (Apgar)
*Estudio comparativo de modelos predictivos para la clasificación del Test de Apgar basado en datos cardiotocográficos.*

* **Datos:** Dataset de 2126 registros fetales (Cardiotocogramas) con 21 características clínicas.
* **Ingeniería de Modelos:**
    * **Preprocesamiento:** Estandarización de datos (`StandardScaler`) y validación cruzada (K-Fold).
    * **Arquitectura Neuronal (MLP):** Implementación de un Perceptrón Multicapa (`MLPClassifier`) con optimizador **Adam**, función de activación **ReLU** y una capa oculta de 100 neuronas.
    * **Optimización:** Ajuste de hiperparámetros mediante **GridSearchCV** para encontrar la configuración óptima (Alpha, Solver, Learning Rate).
* **Resultados:** Se comparó la Red Neuronal frente a Random Forest, SVM y KNN, logrando una precisión global superior al **90%** en la detección de patologías fetales.

🔗 *Stack:* `Python` `Scikit-learn` `Neural Networks (MLP)` `GridSearchCV`

---

## 🔬 2. Computer Vision: Cuantificación de Ki-67 (Linfocitos)
*Pipeline de segmentación automática para el conteo de células tumorales (Ki-67) vs linfocitos en imágenes de biopsias.*

* **Metodología de Procesado:**
    1.  **Espacio de Color:** Transformación de RGB a modelo **CMY** para aislar el canal Cyan (núcleos) y Magenta (citoplasma).
    2.  **Mejora de Contraste:** Aplicación de **Transformación Logarítmica** ($s = c \cdot \log(1+r)$) para resaltar estructuras oscuras.
    3.  **Segmentación:** Binarización mediante el método de **Otsu** y segmentación avanzada con algoritmo **Watershed** para separar núcleos solapados (clusters).
    4.  **Filtrado Morfológico:** Discriminación de artefactos mediante propiedades de región (**Excentricidad** < 0.9 y **Área** > 100 px).
* **Rendimiento:** Precisión del **93.36%** (Error relativo: 6.64%) comparado con el conteo manual (Ground Truth).

🔗 *Stack:* `Python/Matlab` `Image Processing` `Watershed` `Morphology`

---

## 🩻 3. Medical Imaging 3D: Segmentación y Registro CT
*Procesamiento volumétrico de imágenes TAC (CT) abdominales utilizando scripting en 3D Slicer.*

### A. Segmentación Volumétrica (Riñón/Hígado)
* **Algoritmo:** **Region Growing** (Crecimiento de Regiones) 3D a partir de semillas manuales.
* **Post-procesado:**
    * Operaciones morfológicas (**Closing**) para rellenar cavidades internas del órgano.
    * Suavizado mediante **Filtro de Mediana** (Kernel 3x3x3) para eliminar ruido "Sal y Pimienta".
* **Validación:** Coeficiente **Dice superior a 0.95**, validando la superposición con la máscara experta.

### B. Registro Rígido (Fusión de Imágenes)
* **Objetivo:** Alineación espacial de dos volúmenes CT tomados en instantes temporales distintos.
* **Técnica:** Transformación Rígida (6 grados de libertad: Rotación + Traslación).
* **Optimizador:** Descenso de Gradiente Regular (**Regular Step Gradient Descent**) minimizando la métrica de **Mean Squares**.

🔗 *Stack:* `Python` `3D Slicer API` `SimpleITK` `Volumetric Rendering`

---
*Repositorio mantenido por [Aimar García](https://www.linkedin.com/in/aimar-garcia) - Ingeniero Biomédico & Product Engineer*