"""
03_alerta_operativa.py
Prototipo del motor de alerta en modo operativo (demostración con datos reales CHIRPS v3.0).

  A. Cosecha 2026: ventana de floración completa (oct-2025 a mar-2026) + T del año previo (2025).
  B. Cosecha 2027: estado parcial con oct-2026 (último mes publicado por CHC el 13-nov-2026).
  C. Reconstrucción 2012: cómo habría evolucionado la alerta mes a mes (oct-2011 a mar-2012).
  D. Zonas prioritarias: píxeles CHIRPS (0,05°) dentro de la franja con anomalía alta.

Supuesto del estado parcial (declarado como simulado): los meses aún no observados de la
ventana se asumen iguales a su climatología municipal, de modo que la anomalía proyectada
equivale a la anomalía acumulada a la fecha.  Los umbrales se estiman con 2007-2025.
"""
import json
import numpy as np, pandas as pd

d = pd.read_csv('resultados/base_motor.csv')
p = pd.read_csv('data/precip_mensual_mascara.csv')
nom = d.drop_duplicates('Codigo_DANE').set_index('Codigo_DANE').Municipio.str.title()
area = pd.read_csv('data/base_maestra_v2.csv')
area['A'] = pd.to_numeric(area.Area_Cosechada_ha.astype(str).str.replace(',', '.'))
area = area[area.Año == 2025].set_index('Codigo_DANE').A

# umbrales operativos (periodo completo)
U_F = d.dF.quantile([1 / 3, 2 / 3]).values                    # floración
U_T = d.dropna(subset=['dT']).dT.quantile(1 / 3)              # T año previo, tercil inferior
mT = d.groupby('Codigo_DANE').T_prev.mean()
T25 = d[d.Año == 2025].set_index('Codigo_DANE').Temperatura_media_anual_C
T11 = d[d.Año == 2011].set_index('Codigo_DANE').Temperatura_media_anual_C
dT_2026, dT_2012 = T25 - mT, T11 - mT

# climatología mensual enmascarada 2006-2025
clim = p[p.Año <= 2025].groupby(['Codigo_DANE', 'Mes']).P_franja_mm.mean()
VENTANA = [10, 11, 12, 1, 2, 3]

def acumulada(anio_cosecha, hasta):
    """anomalía acumulada de floración con los meses observados hasta 'hasta' (n meses)."""
    filas = []
    for cod in nom.index:
        a = 0.0
        for k, mes in enumerate(VENTANA[:hasta]):
            yr = anio_cosecha - 1 if mes >= 10 else anio_cosecha
            obs = p[(p.Año == yr) & (p.Mes == mes) & (p.Codigo_DANE == cod)].P_franja_mm.iloc[0]
            a += obs - clim[(cod, mes)]
        filas.append({'Codigo_DANE': cod, 'dF_acum': a})
    return pd.DataFrame(filas).set_index('Codigo_DANE').dF_acum

def nivel(x):
    return np.where(x > U_F[1], 'Alto', np.where(x > U_F[0], 'Medio', 'Bajo'))

def prioridad(r):
    if r.alerta and r.nivel_flor == 'Alto' and r.frio_previo: return 1
    if r.alerta: return 2
    return 3

out = {'umbrales': {'floracion_mm': U_F.tolist(), 'T_previo_C': U_T}}

# ---------- A. cosecha 2026 ----------
dF26 = acumulada(2026, 6)
A = pd.DataFrame({'Municipio': nom, 'dF_mm': dF26, 'nivel_flor': nivel(dF26),
                  'dT_previo_C': dT_2026, 'area_cosechada_2025_ha': area})
A['frio_previo'] = A.dT_previo_C < U_T
A['alerta'] = (A.nivel_flor == 'Alto') | A.frio_previo
A['prioridad'] = A.apply(prioridad, axis=1)
A.round(2).to_csv('resultados/boletin_cosecha2026.csv')
out['cosecha2026'] = {'municipios_alerta': int(A.alerta.sum()),
                      'area_en_alerta_ha': float(A[A.alerta].area_cosechada_2025_ha.sum()),
                      'area_total_ha': float(A.area_cosechada_2025_ha.sum()),
                      'dF_media_depto': float(dF26.mean())}

# ---------- B. cosecha 2027 parcial (oct-2026) ----------
dF27 = acumulada(2027, 1)
B = pd.DataFrame({'Municipio': nom, 'dF_oct2026_mm': dF27,
                  'P_oct2026_mm': p[(p.Año == 2026) & (p.Mes == 10)].set_index('Codigo_DANE').P_franja_mm,
                  'clim_oct_mm': [clim[(c, 10)] for c in nom.index]})
B['nivel_provisional'] = nivel(dF27)
B.round(2).to_csv('resultados/estado_parcial_2027.csv')
out['cosecha2027_parcial'] = {'dF_media_depto': float(dF27.mean()),
                              'municipios_alto_provisional': int((B.nivel_provisional == 'Alto').sum())}

# ---------- C. reconstrucción 2012 ----------
filas = []
real = d[d.Año == 2012].set_index('Codigo_DANE')
for n, etiqueta in enumerate(['oct-2011', 'nov-2011', 'dic-2011', 'ene-2012', 'feb-2012', 'mar-2012'], 1):
    a = acumulada(2012, n)
    for cod in nom.index:
        # la T media de 2011 solo está completa desde enero de 2012
        t_disp = n >= 4
        al_f = a[cod] > U_F[1]
        al_t = bool(t_disp and dT_2012[cod] < U_T)
        al = al_f or al_t
        filas.append({'mes': etiqueta, 'n_meses': n, 'Codigo_DANE': cod, 'Municipio': nom[cod],
                      'dF_acum_mm': a[cod], 'nivel': nivel(np.array([a[cod]]))[0],
                      'alerta_flor': al_f, 'alerta_T': al_t, 'alerta': al, 'episodio_2012': bool(real.ep[cod])})
C = pd.DataFrame(filas)
C['acierto'] = C.alerta & C.episodio_2012
C.round(2).to_csv('resultados/replay_2012.csv', index=False)
out['replay2012'] = C.groupby('mes', sort=False).agg(alertas=('alerta', 'sum'), alertas_flor=('alerta_flor', 'sum'),
                                                     aciertos=('acierto', 'sum'),
                                                     dF_media=('dF_acum_mm', 'mean')).round(1).to_dict('index')
out['replay2012']['episodios_reales'] = int(real.ep.sum())

# ---------- D. zonas prioritarias (píxel CHIRPS) cosecha 2026 ----------
ch = json.load(open('data/chirps_mensual_2006_2026.json'))['months']
import geopandas as gpd
from rasterio.features import rasterize
from rasterio.transform import from_origin
geo = gpd.read_file('data/risaralda_geoboundaries.geojson')
dentro = rasterize(((g, 1) for g in geo.geometry), out_shape=(440, 520),
                   transform=from_origin(-76.6, 5.65, 0.0025, 0.0025), fill=0, dtype='uint8')
# fracción del píxel CHIRPS que está en franja Y dentro de Risaralda
band = (np.load('data/band_counts_0p0025.npy') * dentro).reshape(22, 20, 26, 20).sum(axis=(1, 3)) / 3600.0
flor = lambda t: sum(np.array(ch[f'{t - 1}.{m:02d}']) for m in (10, 11, 12)) + \
    sum(np.array(ch[f'{t}.{m:02d}']) for m in (1, 2, 3))
clim_px = np.mean([flor(t) for t in range(2007, 2026)], axis=0)
an26 = (flor(2026) - clim_px).reshape(22, 26)
np.save('resultados/anomalia_pixel_2026.npy', an26)
np.save('resultados/fraccion_franja_pixel.npy', band)
px = (band >= 0.25)
out['pixeles'] = {'en_franja': int(px.sum()), 'alto': int((px & (an26 > U_F[1])).sum())}

json.dump(out, open('resultados/alerta_operativa.json', 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=lambda x: round(float(x), 2)))
print(A.round(2).to_string()); print(B.round(1).to_string())
