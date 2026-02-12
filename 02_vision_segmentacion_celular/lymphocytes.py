import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os as os
import time as time


# Explicacion de los diferentes parametros de entrada
"""MARCADOR = imagen binaria o en escala de grises que marca sobre que lugar el elemento estructurante va a empezar a aplicar el procedimiento"""
"""MASCARA: Marca los limites donde ocurre el procedimiento"""
"""ESTRU = elemento estructurante: es el kernel mediante el que se va aplicando el efecto,
este puede variar de forma dependiendo de las necesidades"""
"""TIPO: si la funcion puede llevar a cabo mas de una tarea, mediante esto indicamos cual"""
"""N: numero de iteracciones en un proceso iterativo"""

# Funciones para reconstruccion
def geopas(marcador, mascara, estru, tipo):
    # Podemos hacer un paso geodésico, erosionar o dilatar, depende de lo que queramos
    if tipo == 'dilatar':
        return cv.bitwise_and(cv.dilate(marcador, estru), mascara)
        # usamos las funciones de la biblioteca cv para llevar a cabo la erosion o dilatacion
    elif tipo == 'erosionar':
        return cv.bitwise_or(cv.erode(marcador, estru), mascara)
    return marcador

def reconstruccion_basica(marcador, mascara, estru, tipo):
    """Realiza la reconstrucción morfológica iterativa."""
    marcadorinicial = marcador.copy() # copiamos el marcador inicial en marcadorinicial
    while True:
        nuevomarcador = geopas(marcadorinicial, mascara, estru, tipo)
        # realizamos un geopas dentro de los limites de la mascara
        if np.array_equal(nuevomarcador, marcadorinicial):
            # paramos cuando el marcador inicial sea igual que el marcador actual
            break
        marcadorinicial = nuevomarcador
    return nuevomarcador # devolvemos el marcador final


def apertura(imagen, estru, n):
    # Erosion primero, luego dilatacion
    marcador = cv.erode(imagen, estru, iterations=n) # aqui erosionamos
    return reconstruccion_basica(marcador, imagen, estru, 'dilatar') # aqui dilatamos

def cierre(imagen, estru, n):
    # Primero dilatamos y erosionamos
    marcador = cv.dilate(imagen, estru, iterations=n) # aqui dilata
    return reconstruccion_basica(marcador, imagen, estru, 'erosionar') # aqui erosiona

# Funciones para procesar imagenes

def rellenar(imagen):
    ## Rellena agujeros en una imagen binaria
    invertida = cv.bitwise_not(imagen)  # esto invierte la imagen
    marcador = np.zeros_like(invertida)  # marcador resalta los bordes exteriores de la imagen (empezamos de fuera a dentro)
    marcador[0, :] = 255
    marcador[-1, :] = 255
    marcador[:, 0] = 255
    marcador[:, -1] = 255
    return cv.bitwise_not(reconstruccion_basica(marcador, invertida, np.ones((3, 3), np.uint8), 'dilatar'))
    # empleamos la reconstruccion basica para rellenar los agujeros dentro de los limites establecidos por el marcador

def limpiarbordes(imagen):
    # los objetos que estén tocando el borde de las imagenes, se eliminan
    cantidad_etiquetas, matriz_etiquetas, estadisticas, _ = cv.connectedComponentsWithStats(imagen, connectivity=8)
    # emplea la funcion de cv2 de componentes conexas para conseguir: el numero de componentes conexas (cuenta el fondo)
    # una matriz del tamaño de la imagen donde cada pixel corresponde a una componente conexa y estadisticas alrededor del posicionamiento 
    # de las componentes
    salida = np.zeros_like(imagen)
    for i in range(1, cantidad_etiquetas):
        x, y, w, h, _ = estadisticas[i]
        if x > 0 and y > 0 and (x + w) < imagen.shape[1] and (y + h) < imagen.shape[0]:
            salida[matriz_etiquetas == i] = 255
            # detecta si alguna de las componentes está tocando alguno de los bordes mediante sus estadisticas de forma y posicionamiento
            # si al componente esta completamente dentro de los bordes entonces la conservará incluyéndola en la matriz vacía anteriormente formada
    return salida

# --- Funciones para Visualización ---

def mostrar_conexas(imagen_etiquetada):
    ## Colorea las componentes conexas de la imagen de tal forma que se distingan a simple vista
    imagen_coloreada = np.uint8(179 * imagen_etiquetada / np.max(imagen_etiquetada))
    # asigna un tono diferente a cada componente y crea una imagen con ello escalando el valor de las etiquetas a un rango de 0 a 179
    canales = 255 * np.ones_like(imagen_coloreada)
    # creamos canales 0-255 para la saturacion e intensidad
    imagen_combinada = cv.merge([imagen_coloreada, canales, canales])  # combinas todos los canales para crear una imagen HSV
    imagen_combinada = cv.cvtColor(imagen_combinada, cv.COLOR_HSV2BGR)
    # cambiamos el formato de la imagen a BGR para poder representarla
    imagen_combinada[imagen_coloreada == 0] = 0
    # hacemos que los pixeles de fondo (pixeles = 0) sean negros
    cv.imshow('Connected Components', imagen_combinada)  # esto muestra la imagen
    cv.waitKey(0)
    cv.destroyAllWindows()

def cargar_imagen(ruta_imagen):
    # Primero abrimos la imagen usando Pillow, que es más fácil para imágenes
    imagen= Image.open(ruta_imagen)  
    # Luego convertimos la imagen a un array NumPy para trabajar con OpenCV, que lo pide sí o sí.
    return np.array(imagen)

def convertir_a_grises(imagen):  
    # Checamos si la imagen ya es en escala de grises  
    if len(imagen.shape) == 2:  # Si tiene un solo canal, entonces ya es gris.
        return imagen
    # Si no, convertimos una imagen de 3 canales (RGB o BGR) a gris usando OpenCV.
    elif len(imagen.shape) == 3:
        return cv.cvtColor(imagen, cv.COLOR_BGR2GRAY)


def mostrar_imagenes(lista_imagenes, titulos, titulo_general):
    n=len(lista_imagenes)  # Total de imágenes
    filas=(n // 7) + (1 if n % 7 != 0 else 0)  # Calculamos las filas que vamos a necesitar
    columnas=7  # Máximo 7 imágenes por fila (por estética)

    # Configuramos el tamaño de la galería
    plt.figure(figsize=(20, filas * 5))
    for i, img in enumerate(lista_imagenes):  
        plt.subplot(filas, columnas, i + 1)  # Posicionamos la imagen en su lugar
        plt.title(titulos[i] if i < len(titulos) else "", fontsize=8)  # Mostramos título si lo hay
        plt.imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB) if len(img.shape)==3 else img, cmap='gray')  
        # Si la imagen es en color (3 canales), la convertimos a RGB, si no, asumimos que es en escala de grises.
        plt.axis("off")  # Quitamos los ejes para que se vea más limpio
    plt.suptitle(titulo_general, fontsize=16)  # Título grande para todo
    plt.tight_layout()  # Ajustar los elementos para que no queden amontonados
    plt.show()  # Mostramos la galería

def aplicar_filtro(imagen, metodo="gaussiano", kernel=3): 
    # Aplicamos un filtro gaussiano con OpenCV para reducir el ruido.
    return cv.GaussianBlur(imagen, (kernel, kernel), 0)

def normalizar_imagen(imagen):  
    # Ajustamos los valores de la imagen al rango de 0 a 255
    normalizada=cv.normalize(imagen, None, alpha=0, beta=255, norm_type=cv.NORM_MINMAX)  
    # La convertimos a formato de 8 bits para que sea compatible con OpenCV
    return normalizada.astype("uint8")


def convertir_a_binario(imagen_grises):
    # Primero, verificamos si la imagen está en formato de 8 bits. Esto es clave porque OpenCV lo necesita.
    if imagen_grises.dtype != "uint8":
        imagen_grises=cv.convertScaleAbs(imagen_grises)  # Convertimos la imagen si no cumple.
    _,binaria =cv.threshold(imagen_grises, 0,255,cv.THRESH_BINARY + cv.THRESH_OTSU) 
    # Utilizamos OTSU para elegir automáticamente el umbral de binarización.
    return binaria  # Devolvemos la imagen ya binarizada.






def Evaluate_Segmentation(labelmap_test, labelmap_gt):
    # Function to evaluate a labelmap against a GT reference
    # The number of levels of the input labelmap is arbitrary 
    # There is no correspondence between labels of both input labelmaps
    # Background is always represented by 0 value
    # It returns a final Dice coefficient
    fotostest = sorted([os.path.join(labelmap_test, f) for f in os.listdir(labelmap_test) if f.endswith('_rellena.png')])
    fotosverdad = sorted([os.path.join(labelmap_gt, f) for f in os.listdir(labelmap_gt) if f.endswith('.tif')])


    dice_value_direct = labelmap_DC(fotosverdad, fotostest)
    dice_value_inverse = labelmap_DC(fotostest, fotosverdad)
    out_dice = (dice_value_direct+dice_value_inverse)/2
    # print('   Final Dice value: %f ' % out_dice)
    return out_dice

def Evaluate_Detection(n_CD8cells, labelmap_gt_CD8):
    # Evaluate the number of detected CD8 cells in the gt labelmap
    num_labels_gt_cd8, _ = cv.connectedComponents(labelmap_gt_CD8)
    num_labels_gt_cd8 = num_labels_gt_cd8 - 1 # We remove the background label
    return np.abs(n_CD8cells - num_labels_gt_cd8)

def most_frequent_element(array,binary_mask):
    # Mask the array using the binary mask
    masked_vector = array[binary_mask==1]
    # Find the most frequent element within the masked region
    values, counts = np.unique(masked_vector, return_counts=True)
    return values[np.argmax(counts)] 

def labelmap_DC(labelmap_1, labelmap_2):
    # One-direction Dice coefficient
    # Label 0 must always mean background 

    labels_1 = np.unique(labelmap_1)
    num_labels_1 = len(labels_1)
    labels_2 = np.unique(labelmap_2)
    num_labels_2 = len(labels_2)

    if num_labels_1==1 and labels_1[0]==0: # Just background in labelmpap_1
        if num_labels_2==1 and labels_2[0]==0: # Both labelmaps are empty
            out_dice = 1
        else: # labelmpap_1 is empty and labelmap_2 is not
            out_dice = 0
    else: # labelmap_1 is not empty, it has some object instances
        if num_labels_2==1 and labels_2[0]==0: # labelmap_2 is empty
            out_dice = 0
        else: # Both labelmaps are not empty
            out_dice_vector = np.zeros(num_labels_1)
            for i in range(0,num_labels_1):
                if labels_1[i]!=0:
                    mask_i = np.uint8(0*labelmap_1)
                    mask_i[labelmap_1==labels_1[i]] = 1
                    label_most_freq = most_frequent_element(labelmap_2,mask_i)
                    mask_2 = 0*labelmap_2
                    mask_2[labelmap_2==label_most_freq] = 1

                    # f, axarr = plt.subplots(2,2)
                    # axarr[0,0].imshow(labelmap_1)
                    # axarr[0,1].imshow(mask_i)
                    # axarr[1,0].imshow(labelmap_2)
                    # axarr[1,1].imshow(mask_2)
                    # plt.show()

                    if label_most_freq==0:
                        out_dice_vector[i] = 0
                    else:
                        out_dice_vector[i] = binary_DC(mask_i, mask_2)
            out_dice = out_dice_vector[1:].mean()
    return out_dice

def binary_DC(binary_img_1, binary_img_2):
    # Auxiliary function to calculate Dice coefficient from two binary images
    # The values of these MxN input images has to be 0 and 1, represented as uint8 type

    TP = np.count_nonzero(np.bitwise_and(binary_img_1, binary_img_2))
    TN = np.count_nonzero(np.bitwise_and(1-binary_img_1, 1-binary_img_2)) # Not used in this function. Included for completeness
    FP = np.count_nonzero(np.bitwise_and(binary_img_1, 1-binary_img_2))
    FN = np.count_nonzero(np.bitwise_and(1-binary_img_1, binary_img_2))
    dice_value = 2*TP/(2*TP+FP+FN)
    return dice_value

def create_random_LUT(num_channels=3):
    # Function to create a random false color list, used to represent a labelmap in a more appealing form
    # Please, feel free to change this code
    # The output list will be used as input parameter in fusion_labelmap() function

    my_random_lut = np.zeros([256,1,num_channels],dtype=np.uint8)
    for i in range(num_channels):
        one_channel_lut = np.uint8(np.arange(256))
        np.random.shuffle(one_channel_lut[1:])
        my_random_lut[:,0,i] = one_channel_lut
    return my_random_lut

def Fuse_Labelmap(base_img, labelmap, false_color_list, alpha, showQ, window_title):
    # Function to fusion an input gray-level image, named as base image, 
    # with its corresponding segmentation labelmap, shown over this base image as a semitransparent color layer
    # Its input parameter are:
        # base_img: : MxN gray level input image that serves as background of the final fused result
        # labelmap: MxN image input labelmap to be overlaid with previous image
        # false_color_list: list of false colors used for coloring the input labelmap
        # alpha: value of alpha parameter controlling the transparency level of the input labelmap
        # showQ: boolean variable to control if a window is opened, showing the fused image, 
               # with a slider control to modify the transparency coefficient
        # window_title: the title for the opened window, when applicable
    # It returns the fusioned image and the code of the key pressed to close the window, 
    # if the input variable showQ was True

    base_img_norm_8U = cv.normalize(base_img,None,alpha=0,beta=255,norm_type=cv.NORM_MINMAX,dtype=cv.CV_8U)
    base_img_rgb = base_img_norm_8U

    # Apply false colors to the given labels
    list_labels = np.unique(labelmap)
    [rows, cols] = labelmap.shape
    labelmap_false_color = np.zeros((rows,cols,3),dtype=np.uint8)
    for label_i in list_labels:
        labelmap_false_color[labelmap==label_i,:] = false_color_list[label_i]

    fus_img = cv.addWeighted(base_img_rgb,1-alpha,labelmap_false_color,alpha,0.0)
    if showQ:
        [rows, cols] = labelmap.shape
        width_window = 800
        cv.namedWindow(window_title, cv.WINDOW_NORMAL)
        cv.resizeWindow(window_title,width_window,round(width_window*rows/cols))
        alpha_slider_max = 100

        def onchange_any(val):
            val_alpha = cv.getTrackbarPos('Alpha blending coef', window_title)
            val_alpha = val_alpha/alpha_slider_max
            fus_img_aux = cv.addWeighted(base_img_rgb,1-val_alpha,labelmap_false_color,val_alpha,0.0)
            cv.imshow(window_title,fus_img_aux)

        cv.createTrackbar('Alpha blending coef',window_title,int(alpha*alpha_slider_max),
            alpha_slider_max,onchange_any)
        onchange_any(0)
        key_pressed = cv.waitKey()
        cv.destroyAllWindows()
    else:
        key_pressed = 0
    return fus_img, key_pressed


def Seg_Cell_Nuclei(carpeta_entrada, carpeta_salida, min_area, max_area, metodo_filtro="gaussiano", kernel_filtro=3, tipo_procesamiento="nuclei"):

    os.makedirs(carpeta_salida, exist_ok=True)  # Si no existe la carpeta, la hacemos.

    imagenes=[os.path.join(carpeta_entrada,f) for f in os.listdir(carpeta_entrada) if f.endswith('.tif')] 
    # Conseguimos todas las imágenes que terminen en .tif

    # Listas para los resultados:
    imagenes_connected=[]
    imagenes_rellenas = []
    imagenes_blobs=[]
    nombres_imagenes = []

    for ruta_imagen in imagenes:  # Procesamos cada imagen
        try:
            print(f"Procesando {ruta_imagen}...") 
            # Cargamos la imagen original
            imagen_original=cargar_imagen(ruta_imagen)

            # La pasamos a escala de grises
            imagen_grises = convertir_a_grises(imagen_original)

            # Normalizamos la imagen, para que los valores estén entre 0 y 255
            imagen_normalizada = normalizar_imagen(imagen_grises)

            # aplicamos filtro para quitar ruido, gaussiano o mediano
            imagen_filtrada = aplicar_filtro(imagen_normalizada, metodo=metodo_filtro, kernel=kernel_filtro)

            # aplicamos apertura para limpiar cosas raras
            elemento_estructurante = np.ones((5, 5), np.uint8)
            imagen_apertura=apertura(imagen_filtrada, elemento_estructurante, 1)

            # Convertimos la imagen a binmario
            imagen_binaria = convertir_a_binario(imagen_apertura)

            # Cerramos pequeños agujeros
            elemento_estructurante2 = np.ones((3, 3), np.uint8)
            imagen_cierre = cierre(imagen_binaria, elemento_estructurante2, 1)

            # Quitamos las cosas que están tocando el borde
            imagen_sin_bordes = limpiarbordes(imagen_cierre)

            # Filtramos por tasmaño de las regiones conectadas
            num_labels, labels, stats, _ = cv.connectedComponentsWithStats(imagen_sin_bordes)
            imagen_filtrada_area = np.zeros_like(imagen_sin_bordes, dtype=np.uint8)

            for i in range(1, num_labels):
                area=stats[i, cv.CC_STAT_AREA]
                if min_area <= area <= max_area:
                    imagen_filtrada_area[labels == i] = 255

            # Rellenamos agujeros dentro de las regiones
            imagen_rellena=imagen_filtrada_area
            for _ in range(20):  
                imagen_rellena = rellenar(imagen_rellena)

            # Guardamos la imagen rellena
            nombre_base=os.path.basename(ruta_imagen).replace('.tif', '')
            nombres_imagenes.append(nombre_base)
            ruta_salida_rellena=os.path.join(carpeta_salida, f"{nombre_base}_rellena.png")
            cv.imwrite(ruta_salida_rellena, imagen_rellena)
            imagenes_rellenas.append(cv.cvtColor(imagen_rellena, cv.COLOR_GRAY2BGR))

            # calculamos las características conectasdas
            num_labels, labels_im=cv.connectedComponents(imagen_rellena)
            connected_image=np.zeros((labels_im.shape[0], labels_im.shape[1], 3), dtype=np.uint8)
            for label in range(1, num_labels):
                mask=labels_im == label
                random_color = np.random.randint(0, 255, 3)
                connected_image[mask]=random_color
            ruta_salida_connected=os.path.join(carpeta_salida, f"{nombre_base}_connected.png")
            cv.imwrite(ruta_salida_connected, connected_image)
            imagenes_connected.append(connected_image)

            # Buscamos contornos y calculamos más características
            contours, _=cv.findContours(imagen_rellena, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
            blob_characteristics=[]
            for i, contour in enumerate(contours):
                area=cv.contourArea(contour)
                perimeter=cv.arcLength(contour, True)
                x, y, w, h=cv.boundingRect(contour)
                moments=cv.moments(contour)
                cx=int(moments['m10'] / moments['m00']) if moments['m00'] != 0 else 0
                cy=int(moments['m01'] / moments['m00']) if moments['m00'] != 0 else 0

                blob_characteristics.append({
                    "ID": i + 1,
                    "Area": area,
                    "Perimeter": perimeter,
                    "BoundingBox": (x, y, w, h),
                    "Centroid": (cx, cy)
                })

            # Dibujamos los blobs
            output_img=cv.cvtColor(imagen_rellena, cv.COLOR_GRAY2BGR)
            for blob in blob_characteristics:
                x, y, w, h=blob["BoundingBox"]
                cv.rectangle(output_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cx, cy=blob["Centroid"]
                cv.circle(output_img, (cx, cy), 5, (255, 0, 0), -1)

            # guardamos la imagen de blobs
            ruta_salida_blobs=os.path.join(carpeta_salida, f"{nombre_base}_blobs.png")
            cv.imwrite(ruta_salida_blobs, output_img)
            imagenes_blobs.append(output_img)

            # Guardamos las características en un archivo de texto
            ruta_salida_txt=os.path.join(carpeta_salida, f"{nombre_base}_caracteristicas.txt")
            with open(ruta_salida_txt, 'w') as f:
                for blob in blob_characteristics:
                    f.write(f"Blob {blob['ID']}:\n")
                    f.write(f"  Area: {blob['Area']}\n")
                    f.write(f"  Perimeter: {blob['Perimeter']}\n")
                    f.write(f"  Bounding Box: {blob['BoundingBox']}\n")
                    f.write(f"  Centroid: {blob['Centroid']}\n")
                    f.write("\n")

        except Exception as e:  # Si algo falla, lo mostramos
            print(f"Error al procesar {ruta_imagen}: {e}")

    # moostramos los resultados procesados
    mostrar_imagenes(imagenes_connected, nombres_imagenes, "Connected Components")
    mostrar_imagenes(imagenes_rellenas, nombres_imagenes, "Imagenes Rellenas")
    mostrar_imagenes(imagenes_blobs, nombres_imagenes, "Imagenes con Blobs")





def leer_caracteristicas(ruta_txt):
    caracteristicas=[]  # Aquí vamos a guardar todos los blobs que encontremos
    with open(ruta_txt, 'r') as file:
        blob={}  # Este diccionario es para guardar los datos de cada blob
        for line in file:
            line =line.strip()  # Limpiamos los espacios que pueda tener la línea
            if line.startswith("Blob"):  # Si la línesa empieza con "Blob", sabemos que es uno nuevo
                if blob:  # Si ya teníamos datos de un blob, los guardamos antes de reiniciar
                    caracteristicas.append(blob)
                blob ={}  # reiniciamos el diccionario para el nuevo blob
            elif "Area" in line:  
                blob["Area"]= float(line.split(":")[1].strip())  # Guardamos el área después de separar por ":"
            elif "Perimeter" in line:
                blob["Perimeter"] =float(line.split(":")[1].strip())  # ño mismo pero con el perímetro
            elif "Bounding Box" in line:
                bbox= line.split(":")[1].strip().strip("()")  # Quitamos los paréntesis y separamos
                blob["Bounding Box"]= tuple(map(int, bbox.split(",")))  # Lo convertimos a números enteros
            elif "Centroid" in line:
                centroide = line.split(":")[1].strip().strip("()")  # También quitamos paréntesis aquí
                blob["Centroid"]= tuple(map(float, centroide.split(",")))  # Convertimos a números decimalews
        if blob:  # cuando terminamos de leer el archivo, guardamos el último blob
            caracteristicas.append(blob)
    return caracteristicas  # Devolvemos la lista con todos los blobs




def calcular_coincidencias(
    carpeta_nuclei, carpeta_cd8, carpeta_salida, umbral_distancia=25, umbral_area=0.35):

    # Primero creamos la carpeta de salida, si no está pues la hacemos
    os.makedirs(carpeta_salida, exist_ok=True)

    # Sacamos las listas de archivos .txt de las carpetas
    txt_nuclei=sorted(
        [os.path.join(carpeta_nuclei, f) for f in os.listdir(carpeta_nuclei) if f.endswith('.txt')]
    )
    txt_cd8 =sorted(
        [os.path.join(carpeta_cd8, f) for f in os.listdir(carpeta_cd8) if f.endswith('.txt')]
    )

    # Esto es importante: checamos si tienen la misma cantidad de archivos, sino algo está raro
    if len(txt_nuclei)!= len(txt_cd8):
        raise ValueError("El número de archivos .txt en las carpetas no coincide.")  # Nos quejamos si no coinciden


    def leer_caracteristicas(ruta_txt):
        caracteristicas=[]  # Aquí vamos a guardar cada blob que encontramos
        with open(ruta_txt, 'r') as file:
            blob={}  # este es un diccionario temporal para cada blob
            for line in file:
                line=line.strip()  # Quitamos espacios en blanco por si acaso
                if line.startswith("Blob"):  # Si empieza con "Blob", significa que tenemos uno nuevo
                    if blob:  # Si ya hay algo en blob, lo guardamos
                        caracteristicas.append(blob)
                    blob={}  # reseteamos para el siguiente blob
                elif "Area" in line:
                    blob["Area"]=float(line.split(":")[1].strip())  # Sacamos el área y la guardamos
                elif "Perimeter" in line:
                    blob["Perimeter"] = float(line.split(":")[1].strip())  # Igual con el perímetro
                elif "Bounding Box" in line:
                    bbox=line.split(":")[1].strip().strip("()")  # Limpiamos el texto
                    blob["Bounding Box"]=tuple(map(int, bbox.split(",")))  # Lo conveertimos a un tuple
                elif "Centroid" in line:
                    centroide=line.split(":")[1].strip().strip("()")  # Igual que con el bbox
                    blob["Centroid"]=tuple(map(float, centroide.split(",")))  # Coordenadas como floats
            if blob:  # Agregamos el último blob porque no pasa por el if de antes
                caracteristicas.append(blob)
        return caracteristicas  # Devolvemos la lista con todo


    def bbox_superposicion(bbox1, bbox2):
        # Sacamos las coordenadas de cada bounding box
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2

        # Calculamos los límites de la intersección
        inter_x1 = max(x1, x2)  # El punto más a la derecha del borde izquierdo
        inter_y1 = max(y1, y2)  # El punto más abajo del borde superior
        inter_x2 = min(x1 + w1, x2 + w2)  # El punto más a la izquierda del borde derewcho
        inter_y2 = min(y1 + h1, y2 + h2)  # el punto más arriba del borde inferior

        # Si no se cruzan devolvemos 0 porque no hay solape 
        if inter_x1 >= inter_x2 or inter_y1 >= inter_y2:
            return 0

        # Calculamos las áreas necesarias: intersección y unión
        area_interseccion=(inter_x2 - inter_x1) * (inter_y2 - inter_y1)  # area de solape
        area_bbox1 = w1 * h1  # Area del primer bbox
        area_bbox2=w2*h2  # Area del segundo bbox
        area_union=area_bbox1 + area_bbox2 - area_interseccion  # ottal menos lo compartido

        # Dividimos para obtener el porcentaje de superposición
        return area_interseccion / area_union


    # Comparar las características entre las carpetas
    for txt_nuclei_path, txt_cd8_path in zip(txt_nuclei, txt_cd8):
        # Leer características de ambos archivos
        caract_nuclei = leer_caracteristicas(txt_nuclei_path)
        caract_cd8 = leer_caracteristicas(txt_cd8_path)

        # Contar coincidencias
        coincidencias = 0
        for c_nuclei in caract_nuclei:
            for c_cd8 in caract_cd8:
                # Comparar centroides
                distancia = np.linalg.norm(
                    np.array(c_nuclei["Centroid"]) - np.array(c_cd8["Centroid"])
                )
                if distancia > umbral_distancia:
                    continue

                # Comparar áreas
                area_diff = abs(c_nuclei["Area"] - c_cd8["Area"]) / c_nuclei["Area"]
                if area_diff > umbral_area:
                    continue

                # Comparar bounding boxes
                bbox1 = c_nuclei["Bounding Box"]
                bbox2 = c_cd8["Bounding Box"]
                if bbox_superposicion(bbox1, bbox2) < 0.15:  # Requierwe al menos 15% de superposición
                    continue

                # Si todo coincide, contar como coincidencia
                coincidencias += 1
                break  # Salir del bucle si encontramoas una coincidencia para este núcleo

        # Guardar resultado en la carpeta de salida
        nombre_imagen = os.path.basename(txt_nuclei_path).replace('.txt', '')
        ruta_salida = os.path.join(carpeta_salida, f"{nombre_imagen}_coincidencias.txt")
        with open(ruta_salida, 'w') as f:
            f.write(f"Imagen: {nombre_imagen}\n")
            f.write(f"Celulas coincidentes: {coincidencias}\n")

        # Mostrar resultado
        print(f"Guardado: {ruta_salida}")


def evaluar_segmentacion(imagenes_test, imagenes_gt):

    if len(imagenes_test) != len(imagenes_gt):
        raise ValueError("El número de imágenes en las carpetas no coincide.")
    
    resultados_dice = []
    for img_test_path, img_gt_path in zip(imagenes_test, imagenes_gt):
        labelmap_test = cv.imread(img_test_path, cv.IMREAD_GRAYSCALE)
        labelmap_gt = cv.imread(img_gt_path, cv.IMREAD_GRAYSCALE)
        dice = Evaluate_Segmentation(labelmap_test, labelmap_gt)
        resultados_dice.append(dice)
    return resultados_dice


def Det_CD8_Cells(carpeta_n_cd8cells, carpeta_cd8_mask):
    # Obtenemos los archivos de conteo de células CD8 y las máscaras
    archivos_n_cd8cells=sorted([os.path.join(carpeta_n_cd8cells, f) for f in os.listdir(carpeta_n_cd8cells) if f.endswith('.txt')])
    archivos_cd8_mask = sorted([os.path.join(carpeta_cd8_mask, f) for f in os.listdir(carpeta_cd8_mask) if f.endswith('.tif')])

    # Comprobamos que la cantidad de archivos es la misma en ambas csarpetas
    if len(archivos_n_cd8cells) != len(archivos_cd8_mask):
        raise ValueError("El número de archivos en las carpetas no coincide.")  # Si no hay igual cantidad, no podemos continuar.

    resultados=[]  # Lista para almacenar los resultados de detección
    for archivo_n_cd8cells, archivo_cd8_mask in zip(archivos_n_cd8cells, archivos_cd8_mask):
        # Abrimos el archivo de texto para leer cuántas células CD8+ detectamos
        with open(archivo_n_cd8cells, 'r') as f:
            for line in f:
                if "Celulas coincidentes" in line:  # Buscamos la línea con el conteo
                    n_CD8cells=int(line.split(":")[1].strip())  # Obtenesmos el número
                    break 
            
        # Cargamos la máscara de referencia
        labelmap_gt_CD8=cv.imread(archivo_cd8_mask, cv.IMREAD_GRAYSCALE)
        
        # Calculamos el error de detección comparando nuestro conteo con la referencia
        det_err=Evaluate_Detection(n_CD8cells, labelmap_gt_CD8)
        
        # Obtenemos el nombre de la imagen para asociarlo al resultado
        nombre_imagen=os.path.basename(archivo_cd8_mask).replace('.tif', '')
        
        # Guardamos el resultado en la lista
        resultados.append({"imagen": nombre_imagen, "det_err": det_err})
    
    return resultados  # Devolvemos todos los errores de detección


def falsos_colores(max_labels):
    # Generamos colores falsos aleatorios para representar las etiquetas
    np.random.seed(42)  # Ponemos una semilla para que siempre salga igual
    false_colors=[tuple(np.random.randint(0, 255, 3).tolist()) for _ in range(max_labels + 1)]
    false_colors[0]=(0, 0, 0)  # El fondo siempre en negro para que sea fácil de distinguir
    return false_colors  # Devolvemos la lista de coloresa



def fusionar_labelmaps(carpeta_base, carpeta_labelmap, alpha=0.5, showQ=False):
    # Obtenemos las imágenes base y las de los mapas de etiquetas
    imagenes_base=sorted([os.path.join(carpeta_base, f) for f in os.listdir(carpeta_base) if f.endswith('_rellena.png')])
    imagenes_labelmap = sorted([os.path.join(carpeta_labelmap, f) for f in os.listdir(carpeta_labelmap) if f.endswith('_connected.png')])

    if len(imagenes_base) != len(imagenes_labelmap):  # comprobamos que haya el mismo número
        raise ValueError("El número de imágenes en las carpetas no coincide.")

    for img_base_path, img_labelmap_path in zip(imagenes_base, imagenes_labelmap):
        # Cargar las imágenes base y del mapa
        base_img =cv.imread(img_base_path, cv.IMREAD_GRAYSCALE)
        labelmap=cv.imread(img_labelmap_path, cv.IMREAD_GRAYSCALE)

        # Validamos dimensiones
        if base_img.shape != labelmap.shape:
            raise ValueError(f"Dimensiones no coinciden entre {img_base_path} y {img_labelmap_path}")

        # Convertimos la base a RGB, porque se necesita para la fusión
        base_img_rgb=cv.cvtColor(base_img, cv.COLOR_GRAY2BGR)

        # Creamos los colores falsos
        max_label=labelmap.max()
        false_color_list=falsos_colores(max_label)

        # Fusionamos usando la función ya lista
        window_title=f"Fusión: {os.path.basename(img_base_path)}"
        fused_image, _=Fuse_Labelmap(base_img_rgb, labelmap, false_color_list, alpha, showQ=showQ, window_title=window_title)

        print(f"Fusión completada para {img_base_path}")


def medir_tiempo(func, *args, **kwargs):
    # Aquí medimos cuánto tiempo tarda la función en ejecutarse
    inicio=time.time()  # Marcamos el inicio
    resultado =func(*args, **kwargs)  # Llamamos a la función que nos interesa medir
    fin=time.time()  # Marcamos el final
    tiempo_ejecucion=fin - inicio  # Calculamos el tiempo que pasó
    print(f"Tiempo de ejecución de {func.__name__}: {tiempo_ejecucion:.4f} segundos")
    return resultado, tiempo_ejecucion  # Devolvemos el resultado de la función y el tiempo que ha tardado

