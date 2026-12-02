# Alerta temprana de bajo rendimiento del café en Risaralda

Código del proyecto final de *Introducción a la Agricultura de Precisión* (UTP, 2026).
Tatiana Delgado y Marcela Sarasti.

## Ejecución (Google Colab o local, Python ≥ 3.10)

```bash
pip install numpy pandas scipy statsmodels geopandas rasterio matplotlib
python 01_mascara_dem.py        # precipitación mensual municipal en la franja 1200-2000 m
python 02_validacion_motor.py   # robustez, colinealidad, validación dejando un año fuera
python 03_alerta_operativa.py   # boletín 2026, estado parcial 2027, reconstrucción 2012
python 04_figuras.py            # figuras del artículo
python 06_figura_precipitacion_mensual.py  # figura de lluvia mensual (franja)
```

`00_descarga_datos.py` es opcional: vuelve a descargar CHIRPS v3.0 y Copernicus DEM
(requiere Internet). Los recortes ya están en `data/`.

## Datos (`data/`)
| Archivo | Contenido |
|---|---|
| base_maestra_v2.csv | 266 registros municipio-año (EVA + CHIRPS + ERA5-Land) |
| chirps_mensual_2006_2026.json | CHIRPS v3.0 latam mensual, ventana Risaralda, ene-2006 a oct-2026 (oct-2025 en adelante tras el reprocesamiento del CHC) |
| band_counts_0p0025.npy | celdas DEM en 1200-2000 m por subcelda de 0,0025° |
| elev_0p01.npy | elevación media a 0,01° |
| risaralda_geoboundaries.geojson | límites municipales (geoBoundaries ADM2) |

## Resultados (`resultados/`)
`metricas_motor.json` (todas las cifras del artículo), `loyo_por_anio.csv`,
`boletin_cosecha2026.csv`, `estado_parcial_2027.csv`, `replay_2012.csv`.

Fuentes: EVA/Agronet (MADR), CHIRPS v3.0 (Climate Hazards Center, UCSB),
ERA5-Land (C3S), Copernicus DEM GLO-30 (ESA), geoBoundaries.
