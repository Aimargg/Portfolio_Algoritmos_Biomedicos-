import os
import lymphocytes

# Configuración de carpetas
carpeta_dapi = 'lympho_database_v20241117 (2)/database_v20241117/dapi/'         
carpeta_cd8 = 'lympho_database_v20241117 (2)/database_v20241117/cd8/'         
carpeta_dapi_mask = 'lympho_database_v20241117 (2)/database_v20241117/dapi_mask/'
carpeta_cd8_mask = 'lympho_database_v20241117 (2)/database_v20241117/cd8_mask/'

carpeta_salida_dapi = './nuclei_labelmap'
carpeta_salida_cd8 = './CD8_labelmap'
carpeta_salida_coincidencias = './n_CD8cells'

# Crear carpetas de salida si no existen
os.makedirs(carpeta_salida_dapi, exist_ok=True)
os.makedirs(carpeta_salida_cd8, exist_ok=True)
os.makedirs(carpeta_salida_coincidencias, exist_ok=True)

print("Procesando imágenes DAPI...")
_, tiempo_dapi = lymphocytes.medir_tiempo(     
    lymphocytes.Seg_Cell_Nuclei,
    carpeta_dapi,
    carpeta_salida_dapi,
    min_area=50,
    max_area=1500,
    metodo_filtro="gaussiano",
    kernel_filtro=3,
    tipo_procesamiento="nuclei"
)

# Paso 2: Procesar imágenes CD8
print("Procesando imágenes CD8...")
_, tiempo_cd8 = lymphocytes.medir_tiempo(
    lymphocytes.Seg_Cell_Nuclei,                        
    carpeta_cd8,
    carpeta_salida_cd8,
    min_area=50,
    max_area=1500,
    metodo_filtro="gaussiano",
    kernel_filtro=3,
    tipo_procesamiento="cd8"
)

# Tiempo total de procesamiento
tiempo_total = tiempo_dapi + tiempo_cd8
print(f"Tiempo total de procesamiento: {tiempo_total:.4f} segundos")

# Paso 3: Calcular coincidencias entre núcleos y CD8
print("Calculando coincidencias entre núcleos y CD8...")
lymphocytes.calcular_coincidencias(
    carpeta_nuclei=carpeta_salida_dapi,
    carpeta_cd8=carpeta_salida_cd8,
    carpeta_salida=carpeta_salida_coincidencias,
    umbral_distancia=25,
    umbral_area=0.3                
)





# Paso 4: Fusionar mapas de etiquetas con imágenes base
print("Fusionando mapas de etiquetas con imágenes base...")
lymphocytes.fusionar_labelmaps(           
    carpeta_base=carpeta_salida_dapi,
    carpeta_labelmap=carpeta_salida_cd8,
    alpha=0.5,
    showQ=True
)


# Paso 6: Evaluar detección de CD8
print("Evaluando detección de células CD8+...")
resultados_cd8 = lymphocytes.Det_CD8_Cells(
    carpeta_n_cd8cells=carpeta_salida_coincidencias,
    carpeta_cd8_mask=carpeta_cd8_mask
)
for resultado in resultados_cd8:
    print(f"Imagen: {resultado['imagen']}, Error de detección: {resultado['det_err']}")

#5 evaluar segmentación
print("Evaluando segmentación...")
imagenes_test = sorted([os.path.join(carpeta_salida_dapi, f) for f in os.listdir(carpeta_salida_dapi) if f.endswith('_rellena.png')])
imagenes_gt = sorted([os.path.join(carpeta_dapi_mask, f) for f in os.listdir(carpeta_dapi_mask) if f.endswith('.tif')])

resultados_dice = lymphocytes.evaluar_segmentacion(imagenes_test, imagenes_gt)
for i, dice in enumerate(resultados_dice, start=1):       
    print(f"Imagen {i}: Coeficiente de Dice = {dice:.4f}")