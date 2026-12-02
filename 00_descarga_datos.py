"""
00_descarga_datos.py  (opcional: los resultados ya vienen en data/)
Regenera los dos insumos espaciales desde las fuentes originales. Requiere Internet
(ejecutar en Google Colab).

  data/chirps_mensual_2006_2026.json  recorte Risaralda de CHIRPS v3.0 latam mensual
  data/band_counts_0p0025.npy         celdas Copernicus DEM GLO-30 (remuestreado a 3")
                                      en 1200-2000 m por subcelda de 0,0025°
  data/elev_0p01.npy                  elevación media a 0,01° (solo para la figura)

Ventana CHIRPS (col0,row0,col1,row1) = (868,587,894,609) sobre la rejilla latam
(origen -120, 35; 0,05°)  ->  lon -76,6 a -75,3; lat 4,55 a 5,65.
"""
import json, sys
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.enums import Resampling

ULTIMO = sys.argv[1] if len(sys.argv) > 1 else '2026.10'
CH = 'https://data.chc.ucsb.edu/products/CHIRPS/v3.0/monthly/latam/tifs/chirps-v3.0.{}.tif'
VENTANA = Window(868, 587, 26, 22)

# ---------------- CHIRPS mensual ----------------
meses = {}
y, m = 2006, 1
while f'{y}.{m:02d}' <= ULTIMO:
    k = f'{y}.{m:02d}'
    with rasterio.open('/vsicurl/' + CH.format(k)) as src:
        assert abs(src.transform.c + 120) < 1e-6 and abs(src.transform.f - 35) < 1e-6
        meses[k] = np.round(src.read(1, window=VENTANA).astype(float), 2).ravel().tolist()
    print(k, end=' ', flush=True)
    m += 1
    if m == 13: y, m = y + 1, 1
json.dump({'window': [868, 587, 894, 609], 'months': meses}, open('data/chirps_mensual_2006_2026.json', 'w'))

# ---------------- Copernicus DEM GLO-30 ----------------
DEM = ('https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{la}_00_{lo}_00_DEM/'
       'Copernicus_DSM_COG_10_{la}_00_{lo}_00_DEM.tif')
W, H = 1560, 1320                      # bbox a 3" (1/1200°)
dem = np.zeros((H, W), dtype=np.float32)
for la, olat in (('N05', 6), ('N04', 5)):
    for lo, olon in (('W077', -77), ('W076', -76)):
        with rasterio.open('/vsicurl/' + DEM.format(la=la, lo=lo)) as src:
            t = src.read(1, out_shape=(1200, 1200), resampling=Resampling.nearest)
        r0 = max(0, round((olat - 5.65) * 1200)); r1 = min(1200, round((olat - 4.55) * 1200))
        c0 = max(0, round((-76.6 - olon) * 1200)); c1 = min(1200, round((-75.3 - olon) * 1200))
        i0 = round((5.65 - olat) * 1200) + r0; j0 = round((olon + 76.6) * 1200) + c0
        dem[i0:i0 + r1 - r0, j0:j0 + c1 - c0] = t[r0:r1, c0:c1]
enb = ((dem >= 1200) & (dem <= 2000)).astype(np.uint8)
np.save('data/band_counts_0p0025.npy', enb.reshape(440, 3, 520, 3).sum(axis=(1, 3)).astype(np.uint8))
np.save('data/elev_0p01.npy', dem.reshape(110, 12, 130, 12).mean(axis=(1, 3)).round().astype(np.int16))
print('\nlisto')
