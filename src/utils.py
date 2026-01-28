import os
from PIL import Image
import PIL.ImageDraw as ImageDraw
import PIL.ImageFont as ImageFont

def coordenadas_a_yolo(x1, y1, x2, y2, img_width, img_height):
    """
    Convierte coordenadas absolutas a formato YOLO normalizado.
    
    Args:
        x1, y1, x2, y2: Coordenadas absolutas del bounding box
        img_width: Ancho de la imagen
        img_height: Alto de la imagen
    
    Returns:
        x_center, y_center, width, height: Coordenadas en formato YOLO (0-1)
    """
    # Calcular centro y dimensiones
    width = x2 - x1
    height = y2 - y1
    x_center = x1 + width / 2
    y_center = y1 + height / 2
    
    # Normalizar (dividir por dimensiones de la imagen)
    x_center_norm = x_center / img_width
    y_center_norm = y_center / img_height
    width_norm = width / img_width
    height_norm = height / img_height
    
    return x_center_norm, y_center_norm, width_norm, height_norm

def dibujar_detecciones(ruta_imagen, detecciones, dir_salida):
    """
    Dibuja las cajas de detección sobre la imagen y la guarda.
    
    Args:
        ruta_imagen: Ruta de la imagen original
        detecciones: Lista de detecciones del servidor
        dir_salida: Directorio donde guardar la imagen con detecciones
    
    Returns:
        ruta_imagen_guardada: Ruta de la imagen guardada
    """
    try:
        # Abrir imagen
        img = Image.open(ruta_imagen)
        draw = ImageDraw.Draw(img)
        
        # Intentar cargar una fuente, si no usar la predeterminada
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        except:
            font = ImageFont.load_default()
        
        # Colores para diferentes clases
        colores = {
            'A1_PERSON': '#FF0000',           # Rojo
            'A2_PERSON_WITH_VEST': '#00FF00', # Verde
            'A3_PERSON_WITHOUT_VEST': '#FFFF00', # Amarillo
            'default': "#9900FF"              # Magenta
        }
        
        # Dibujar cada detección
        for item in detecciones:
            etiqueta = item.split(":")[0]
            x1, y1, x2, y2, confianza = map(float, item.split(":")[1].split(","))
            
            # Seleccionar color
            color = colores.get(etiqueta, colores['default'])
            
            # Dibujar rectángulo
            draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=3)
            
            # Preparar texto
            texto = f"{etiqueta} {confianza:.2f}"
            
            # Calcular tamaño del texto para el fondo
            bbox = draw.textbbox((x1, y1), texto, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            
            # Dibujar fondo del texto
            draw.rectangle(
                [(x1, y1 - text_height - 4), (x1 + text_width + 4, y1)],
                fill=color
            )
            
            # Dibujar texto
            draw.text((x1 + 2, y1 - text_height - 2), texto, fill='black', font=font)
        
        # Guardar imagen
        nombre_archivo = os.path.basename(ruta_imagen)
        nombre_sin_ext = os.path.splitext(nombre_archivo)[0]
        ruta_salida = os.path.join(dir_salida, f"{nombre_sin_ext}_detecciones.jpg")
        
        img.save(ruta_salida, quality=95)
        print(f"✓ Imagen guardada en: {ruta_salida}")
        
        return ruta_salida
        
    except Exception as e:
        print(f"Error al dibujar detecciones: {e}")
        import traceback
        traceback.print_exc()
        return None