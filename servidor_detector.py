import socket
import pickle
import configparser
from logging.handlers import RotatingFileHandler

import os
import cv2

from ultralytics import YOLO, solutions

import torch
import logging
import argparse
from collections import defaultdict
import math
from PIL import Image

def log_setup(path, level):

    if not os.path.isdir("logs/"):
            os.makedirs("logs/")

    handler = logging.handlers.RotatingFileHandler(path, maxBytes=1024 * 1024,
                                  backupCount=3)
    logger = logging.getLogger()
    logger.addHandler(handler)
    logger.setLevel(level)
    
def inferir_imagen(nombre_imagen, model):
    with torch.no_grad():
        results = model(nombre_imagen)[0]
        boxes = results.boxes.data.tolist()
        classes = results.names

        print(f"Clases detectadas: {classes}")

        respuesta = []

        if len(boxes) > 0:

            for box in boxes:
                class_id = box[-1]
                conf = box[4]
                #res = str(classes.get(int(class_id)))+':'+str(int(box[0]))+","+str(int(box[1]))+","+str(int(box[2]))+","+str(int(box[3]))+","+str(conf)
                res = str(int(class_id))+':'+str(int(box[0]))+","+str(int(box[1]))+","+str(int(box[2]))+","+str(int(box[3]))+","+str(conf)

                clase_detectada=str(classes.get(int(class_id))) 
                
                respuesta.append(res)

            return [True, respuesta]

        else:
            return [False, respuesta]
        
def crop_image(path, crop):
    coord_str = crop.split(',')
    x1, y1, x2, y2 = map(int, coord_str)

    image = Image.open(path)
    crop_img = image.crop((x1, y1, x2, y2))

    image.close()

    return crop_img

def run_socket(config):
    
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    
    server_address = ('localhost', config.getint("PUERTO","puerto"))
    
    mensaje = 'Iniciando servicio en {} el puerto {}'.format(*server_address)
    logging.info(mensaje)

    sock.bind(server_address)
    sock.listen(1)

    model = YOLO(os.path.join(config.get("WEIGHT","ruta"), "best.pt"))
    model.to('cuda:0')
    #model.to("cpu")
    mensaje = "Pesos de Red Cargados en Memoria"
    logging.info(mensaje)
    
    
    while True:
        mensaje = 'Esperando Conexion'
        print(mensaje)
        logging.info(mensaje)
        connection, client_address = sock.accept()
        try:
            mensaje = 'Conexion entrante desde: {} '.format(client_address)
            logging.info(mensaje)
            
            while True:
                data = connection.recv(4096)

                if data:
                    try:
                        data_recibida = pickle.loads(data)
                        ruta_de_imagen = data_recibida[0]
                        mensaje = "Datos recibidos: {}".format(data_recibida[0])
                        logging.info(mensaje)
                    except Exception as e:
                        mensaje = "{} {}".format(e, e.args)

                    try:
                        respuesta = inferir_imagen(ruta_de_imagen, model)

                        print(respuesta)

                        logging.info("Enviando Respuesta: {}".format(respuesta))
                        connection.sendall(pickle.dumps(respuesta))
                    except Exception as e:
                        logging.critical("{} {}".format(e,e.args))

                else:
                    mensaje = 'No hay mas datos de {} '.format(client_address)
                    logging.info(mensaje)
                    break

        finally:
            connection.close()

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Inicia el servidor de procesamiento de vehiculos')
    parser.add_argument('archivo_configuracion')

    args = vars(parser.parse_args())
    archivo_configuracion = args['archivo_configuracion']

    log_setup("logs/servidor_clasificador.log", logging.DEBUG)

    config = configparser.ConfigParser()
    config.read(archivo_configuracion)


    run_socket(config)
