"""
01_mascara_dem.py
Precipitación mensual municipal CHIRPS v3.0 restringida a la franja cafetera
(1200-2000 m s.n.m., Copernicus DEM GLO-30) con pesos fraccionales.

Entradas
  data/chirps_mensual_2006_2026.json  recorte Risaralda de CHIRPS v3.0 latam mensual
                                      ventana [col0,row0,col1,row1] = [868,587,894,609]
  data/band_counts_0p0025.npy         nº de celdas DEM (3") en 1200-2000 m dentro de
                                      cada subcelda de 0,0025° (0-9); bbox -76,6/4,55/-75,3/5,65
  data/risaralda_geoboundaries.geojson límites municipales (geoBoundaries ADM2)
Salida
  data/precip_mensual_mascara.csv     Año, Mes, Codigo_DANE, P_mm (con y sin máscara)
  data/pesos_mascara.csv              fracción del municipio en la franja
"""
import json, unicodedata
import numpy as np, pandas as pd, geopandas as gpd
from rasterio.features import rasterize
from rasterio.transform import from_origin

SUB = 0.0025                     # tamaño de subcelda (grados)
X0, Y0 = -76.6, 5.65             # esquina NW de la ventana CHIRPS
NSUB = 20                        # subceldas por píxel CHIRPS (0,05/0,0025)
CODIGOS = {'PEREIRA': 66001, 'APIA': 66045, 'BALBOA': 66075, 'BELEN DE UMBRIA': 66088,
           'DOSQUEBRADAS': 66170, 'GUATICA': 66318, 'LA CELIA': 66383, 'LA VIRGINIA': 66400,
           'MARSELLA': 66440, 'MISTRATO': 66456, 'PUEBLO RICO': 66572, 'QUINCHIA': 66594,
           'SANTA ROSA DE CABAL': 66682, 'SANTUARIO': 66687}

def norm(s):
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().upper()
    return s.strip()

ch = json.load(open('data/chirps_mensual_2006_2026.json'))
months = sorted(ch['months'])
nrow, ncol = 22, 26

band = np.load('data/band_counts_0p0025.npy').astype(float)          # 440 x 520
H, W = band.shape
mun = gpd.read_file('data/risaralda_geoboundaries.geojson')
mun['Codigo_DANE'] = mun.shapeName.map(lambda s: CODIGOS[norm(s)])
lab = rasterize(((g, c) for g, c in zip(mun.geometry, mun.Codigo_DANE)),
                out_shape=(H, W), transform=from_origin(X0, Y0, SUB, SUB), fill=0, dtype='int32')

def agrega(a):        # suma por píxel CHIRPS
    return a.reshape(nrow, NSUB, ncol, NSUB).sum(axis=(1, 3))

P = np.stack([np.array(ch['months'][m]).reshape(nrow, ncol) for m in months])   # t x 22 x 26
filas, pesos = [], []
for cod in sorted(CODIGOS.values()):
    dentro = (lab == cod).astype(float)
    w_all = agrega(dentro)                    # área del municipio por píxel
    w_band = agrega(dentro * band / 9.0)      # área en franja por píxel
    pesos.append({'Codigo_DANE': cod, 'frac_franja': w_band.sum() / w_all.sum(),
                  'area_km2': w_all.sum() * (SUB * 111.32) ** 2 * np.cos(np.radians(5.0))})
    p_all = (P * w_all).sum(axis=(1, 2)) / w_all.sum()
    p_band = (P * w_band).sum(axis=(1, 2)) / w_band.sum()
    for m, a, b in zip(months, p_all, p_band):
        y, mm = map(int, m.split('.'))
        filas.append({'Año': y, 'Mes': mm, 'Codigo_DANE': cod, 'P_sin_mascara_mm': a, 'P_franja_mm': b})

pd.DataFrame(filas).round(2).to_csv('data/precip_mensual_mascara.csv', index=False)
pd.DataFrame(pesos).round(4).to_csv('data/pesos_mascara.csv', index=False)
print(pd.DataFrame(pesos).round(3).to_string(index=False))
