# -*- coding: utf-8 -*-
"""
Created on Thu May  7 13:05:19 2026

@author: Yolom
"""

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

def rgbagray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def normalizar(img):

    minimo = np.min(img)
    maximo = np.max(img)

    norm = ((img - minimo) / (maximo - minimo)) * 255

    return norm.astype(np.uint8)


def filtro(img):
    return cv2.GaussianBlur(img, (5,5), 0)


# Derivadas básicas
def derivadas(gray):
    Hx = np.array([[0.5, 0, -0.5]])
    dx = signal.convolve2d(gray, Hx, mode='same')

    Hy = Hx.T
    dy = signal.convolve2d(gray, Hy, mode='same')

    grad = np.sqrt(dx**2 + dy**2)

    return dx, dy, grad

# Sobel
def sobel(gray):
    sx = np.array([[-1,0,1]
                  ,[-2,0,2]
                  ,[-1,0,1]], dtype=np.float32)
    
    sy = np.array([[1,2,1]
                  ,[0,0,0]
                  ,[-1,-2,-1]], dtype=np.float32)

    gx = signal.convolve2d(gray, sx, mode='same')
    gy = signal.convolve2d(gray, sy, mode='same')

    return cv2.magnitude(gx, gy)

# Prewitt
def prewitt(gray):
    px = np.array([[-1,0,1]
                  ,[-1,0,1]
                  ,[-1,0,1]], dtype=np.float32)
    
    py = np.array([[1,1,1]
                  ,[0,0,0]
                  ,[-1,-1,-1]], dtype=np.float32)

    gx = signal.convolve2d(gray, px, mode='same')
    gy = signal.convolve2d(gray, py, mode='same')

    return cv2.magnitude(gx, gy)

# Laplaciano
def laplaciano(gray):
    kernel = np.array([[0,1,0]
                      ,[1,-4,1]
                      ,[0,1,0]])
    return signal.convolve2d(gray, kernel, mode='same')

# Canny
def canny(gray):
    blur = cv2.GaussianBlur(gray, (5,5), 1.2)
    return cv2.Canny(blur, 50, 150)



# Umbral global
def umbral_global(gray):

    th_global = cv2.threshold(
        gray,
        170,
        255,
        cv2.THRESH_BINARY
    )

    return th_global[1]


# Umbral Otsu
def otsu(gray):

    th_otsu = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return th_otsu[1]


# Componentes conectados
def componentes(binaria):

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binaria,
        8
    )

    return num_labels, labels, stats, centroids

def harris(img, gray):
    gray = np.float32(gray)

    h = cv2.cornerHarris(gray, 2, 3, 0.04)
    h = cv2.dilate(h, None)

    resultado = img.copy()
    resultado[h > 0.01 * h.max()] = [0, 0, 255]

    return resultado, h


def canny(img):
    return cv2.Canny(img, 100, 200)

def circulos(img):
    circulos = cv2.HoughCircles(
        img,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=20,
        param1=50,
        param2=30,
        minRadio=5,
        maxRadio=50
    )
    return circulos

def hough(gray, img):
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=40,
        param1=100,
        param2=20,
        minRadius=20,
        maxRadius=90
    )

    vis = img.copy()

    if circles is not None:
        circles = np.round(circles[0, :]).astype(int)
        for (x, y, r) in circles:
            cv2.circle(vis, (x, y), r, (0,255,0), 2)

    return vis

def contar(contador):
    conteo = 0

    for i in range(1, len(contador)):
        x, y, w, h, area = contador[i]

        if 100 < area < 5000:
            conteo = conteo + 1

    return conteo