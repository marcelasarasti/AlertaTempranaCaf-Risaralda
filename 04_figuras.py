"""
04_figuras.py  Figuras de la Entrega 3 / artículo final (paleta azul-naranja del informe).
Genera en figuras/: mascara_dem.png, validacion_loyo.png, prototipo_alerta.png,
                    seguimiento_acumulado.png
"""
import os, json, unicodedata
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, ListedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

os.makedirs('figuras', exist_ok=True)
AZUL, NARANJA, GRIS, TXT, TXT2 = '#2a78d6', '#eb6834', '#c9c8c2', '#0b0b0b', '#52514e'
DIV = LinearSegmentedColormap.from_list('div', ['#0d366b', '#3987e5', '#9ec5f4', '#f4f3ef',
                                                '#f7b394', '#eb6834', '#7a2a0f'])
GRISES = LinearSegmentedColormap.from_list('g', ['#f4f3ef', '#c9c8c2', '#8a8984', '#52514e'])
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': GRIS, 'axes.labelcolor': TXT2,
                     'xtick.color': TXT2, 'ytick.color': TXT2, 'font.family': 'serif',
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300})
coma = lambda v, d=0: f'{v:.{d}f}'.replace('.', ',')
fcoma = lambda d: FuncFormatter(lambda v, _: coma(v, d))

CODIGOS = {'PEREIRA': 66001, 'APIA': 66045, 'BALBOA': 66075, 'BELEN DE UMBRIA': 66088,
           'DOSQUEBRADAS': 66170, 'GUATICA': 66318, 'LA CELIA': 66383, 'LA VIRGINIA': 66400,
           'MARSELLA': 66440, 'MISTRATO': 66456, 'PUEBLO RICO': 66572, 'QUINCHIA': 66594,
           'SANTA ROSA DE CABAL': 66682, 'SANTUARIO': 66687}
NOM = {66045: 'Apía', 66075: 'Balboa', 66088: 'Belén de Umbría', 66170: 'Dosquebradas',
       66318: 'Guática', 66383: 'La Celia', 66400: 'La Virginia', 66440: 'Marsella',
       66456: 'Mistrató', 66001: 'Pereira', 66572: 'Pueblo Rico', 66594: 'Quinchía',
       66682: 'Santa Rosa de Cabal', 66687: 'Santuario'}
norm = lambda s: unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().upper().strip()
geo = gpd.read_file('data/risaralda_geoboundaries.geojson')
geo['Codigo_DANE'] = geo.shapeName.map(norm).map(CODIGOS)
EXT = [-76.6, -75.3, 4.55, 5.65]

def marco(ax, lim=(-76.32, -75.35, 4.68, 5.48)):
    ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3]); ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(''); ax.set_ylabel('')
    for s in ax.spines.values(): s.set_visible(False)

# ------------------------------------------------------------------ 1. máscara DEM
el = np.load('data/elev_0p01.npy')
band = np.load('data/band_counts_0p0025.npy') / 9.0
pesos = pd.read_csv('data/pesos_mascara.csv').set_index('Codigo_DANE')
fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 3.1), gridspec_kw={'width_ratios': [1.15, 1]})
a.imshow(el, extent=EXT, cmap=GRISES, vmin=0, vmax=4500, interpolation='nearest')
franja = np.ma.masked_where(band < 0.5, band)
a.imshow(franja, extent=EXT, cmap=ListedColormap([NARANJA]), alpha=0.75, interpolation='nearest')
for x in np.arange(-76.6, -75.29, 0.05): a.axvline(x, color='white', lw=0.15, alpha=0.6)
for y in np.arange(4.55, 5.66, 0.05): a.axhline(y, color='white', lw=0.15, alpha=0.6)
geo.boundary.plot(ax=a, color=TXT, lw=0.5)
marco(a)
a.legend(handles=[Patch(color=NARANJA, alpha=0.75, label='Franja 1200–2000 m'),
                  Patch(color='#8a8984', label='Fuera de franja (DEM)'),
                  Line2D([], [], color='white', lw=1.2, label='Rejilla CHIRPS 0,05°')],
         loc='lower left', fontsize=6.5, frameon=True, facecolor='white', edgecolor=GRIS)
a.set_title('(a) Franja cafetera y rejilla CHIRPS', fontsize=8, color=TXT, loc='left')
s = pesos.frac_franja.sort_values()
b.barh([NOM[c] for c in s.index], s.values * 100, color=NARANJA,
       height=0.65)
for i, v in enumerate(s.values): b.text(v * 100 + 1, i, coma(v * 100, 1) + ' %', va='center', fontsize=6.5, color=TXT2)
b.set_xlim(0, 112); b.xaxis.set_major_formatter(fcoma(0)); b.set_xlabel('Área municipal en la franja (%)')
b.tick_params(axis='y', length=0, labelsize=7)
b.set_title('(b) Peso de la franja por municipio', fontsize=8, color=TXT, loc='left')
fig.tight_layout(); fig.savefig('figuras/mascara_dem.png', bbox_inches='tight'); plt.close(fig)

# ------------------------------------------------------------------ 2. validación LOYO
pa = pd.read_csv('resultados/loyo_por_anio.csv')
M = json.load(open('resultados/metricas_motor.json'))['LOYO']
fig, ax = plt.subplots(figsize=(7.1, 2.6))
x = np.arange(len(pa)); w = 0.27
ax.bar(x - w, pa.episodios, w, color=GRIS, label='Episodios observados')
ax.bar(x, pa.det_R1, w, color=AZUL, label='Detectados R1 (floración)')
ax.bar(x + w, pa.det_R2, w, color=NARANJA, label='Detectados R2 (floración o año previo frío)')
ax.set_xticks(x, pa.Año, rotation=0, fontsize=7); ax.set_ylabel('Municipios')
ax.legend(fontsize=6.8, frameon=False, loc='upper right')
txt = lambda k: (f"{k}: precisión {coma(M[k]['precision'], 2)} · sensibilidad {coma(M[k]['sensibilidad'], 2)}"
                 f" · especificidad {coma(M[k]['especificidad'], 2)}")
ax.text(0.43, 0.62, txt('R1_floracion').replace('R1_floracion', 'R1') + '\n' +
        txt('R2_combinada').replace('R2_combinada', 'R2'), transform=ax.transAxes, va='top', fontsize=6.8, color=TXT2)
fig.tight_layout(); fig.savefig('figuras/validacion_loyo.png', bbox_inches='tight'); plt.close(fig)

# ------------------------------------------------------------------ 3. prototipo: mapas
A = pd.read_csv('resultados/boletin_cosecha2026.csv')
C = pd.read_csv('resultados/replay_2012.csv')
B = pd.read_csv('resultados/estado_parcial_2027.csv')
an = np.load('resultados/anomalia_pixel_2026.npy'); fr = np.load('resultados/fraccion_franja_pixel.npy')
U = json.load(open('resultados/alerta_operativa.json'))['umbrales']['floracion_mm']
fig, axs = plt.subplots(2, 2, figsize=(7.1, 6.4))
# (a) 2012 en enero-2012
c12 = C[C.mes == 'ene-2012'].set_index('Codigo_DANE')
g = geo.join(c12, on='Codigo_DANE')
g.plot(ax=axs[0, 0], color=[NARANJA if v else GRIS for v in g.alerta], edgecolor='white', lw=0.7)
pts = g[g.episodio_2012].geometry.representative_point()
axs[0, 0].scatter(pts.x, pts.y, s=14, marker='x', color=TXT, lw=1)
axs[0, 0].set_title('(a) Reconstrucción 2012: estado en enero de 2012', fontsize=8, loc='left', color=TXT)
axs[0, 0].legend(handles=[Patch(color=NARANJA, label='Alerta'), Patch(color=GRIS, label='Sin alerta'),
                          Line2D([], [], marker='x', ls='', color=TXT, label='Episodio observado')],
                 loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=3, fontsize=6.3, frameon=False)
# (b) cosecha 2026 prioridad
g = geo.join(A.set_index('Codigo_DANE'), on='Codigo_DANE')
colp = {1: NARANJA, 2: '#f7b394', 3: GRIS}
g.plot(ax=axs[0, 1], color=[colp[v] for v in g.prioridad], edgecolor='white', lw=0.7)
for _, r in g.iterrows():
    pt = r.geometry.representative_point()
    if r.prioridad == 1:
        dx = {66383: (-0.16, -0.03), 66687: (0.13, 0.06)}[r.Codigo_DANE]
        axs[0, 1].annotate(NOM[r.Codigo_DANE], (pt.x, pt.y), (pt.x + dx[0], pt.y + dx[1]), fontsize=6.3,
                           ha='center', color=TXT, arrowprops=dict(arrowstyle='-', color=TXT2, lw=0.5))
axs[0, 1].set_title('(b) Cosecha 2026: prioridad de inspección', fontsize=8, loc='left', color=TXT)
axs[0, 1].legend(handles=[Patch(color=NARANJA, label='P1: floración alta y año previo frío'),
                          Patch(color='#f7b394', label='P2: una de las dos condiciones'),
                          Patch(color=GRIS, label='P3: seguimiento rutinario')],
                 loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=2, fontsize=6.3, frameon=False)
# (c) anomalía por píxel 2026 en franja
am = np.ma.masked_where(fr < 0.25, an)
im = axs[1, 0].imshow(am, extent=EXT, cmap=DIV, norm=TwoSlopeNorm(0, -300, 300), interpolation='nearest')
geo.boundary.plot(ax=axs[1, 0], color=TXT, lw=0.4)
from matplotlib.patches import Rectangle
for i, j in zip(*np.where((fr >= 0.25) & (an > U[1]))):
    axs[1, 0].add_patch(Rectangle((EXT[0] + j * 0.05, EXT[3] - (i + 1) * 0.05), 0.05, 0.05, fill=False,
                                  hatch='////', lw=0, edgecolor=TXT, alpha=0.55))
cb = fig.colorbar(im, ax=axs[1, 0], fraction=0.035, pad=0.01); cb.ax.yaxis.set_major_formatter(fcoma(0))
cb.set_label('Anomalía floración (mm)', fontsize=6.5); cb.ax.tick_params(labelsize=6)
axs[1, 0].set_title('(c) Cosecha 2026: píxeles en franja (rayado = tercil alto)', fontsize=8, loc='left', color=TXT)
# (d) parcial 2027
g = geo.join(B.set_index('Codigo_DANE'), on='Codigo_DANE')
nd = TwoSlopeNorm(0, -150, 150)
g.plot(ax=axs[1, 1], color=[DIV(nd(v)) for v in g.dF_oct2026_mm], edgecolor='white', lw=0.7)
sm = plt.cm.ScalarMappable(norm=nd, cmap=DIV)
cb = fig.colorbar(sm, ax=axs[1, 1], fraction=0.035, pad=0.01); cb.ax.yaxis.set_major_formatter(fcoma(0))
cb.set_label('Anomalía acumulada (mm)', fontsize=6.5); cb.ax.tick_params(labelsize=6)
axs[1, 1].set_title('(d) Cosecha 2027: estado parcial (octubre de 2026)', fontsize=8, loc='left', color=TXT)
for ax in axs.flat: marco(ax)
fig.tight_layout(); fig.savefig('figuras/prototipo_alerta.png', bbox_inches='tight'); plt.close(fig)

# ------------------------------------------------------------------ 4. seguimiento acumulado
p = pd.read_csv('data/precip_mensual_mascara.csv')
clim = p[p.Año <= 2025].groupby(['Codigo_DANE', 'Mes']).P_franja_mm.mean()
VEN = [10, 11, 12, 1, 2, 3]
def curva(t):
    v = []
    for k, m in enumerate(VEN):
        yr = t - 1 if m >= 10 else t
        q = p[(p.Año == yr) & (p.Mes == m)].set_index('Codigo_DANE').P_franja_mm
        if q.empty: break
        v.append((q - [clim[(c, m)] for c in q.index]).mean())
    return np.cumsum(v)
fig, ax = plt.subplots(figsize=(4.6, 2.6))
hist = np.array([curva(t) for t in range(2007, 2026)])
ax.fill_between(range(6), hist.min(0), hist.max(0), color=GRIS, alpha=0.45, lw=0, label='Rango 2007–2025')
ax.axhline(U[1], color=TXT2, lw=0.8, ls='--'); ax.text(0.05, U[1] + 12, 'umbral tercil alto', fontsize=6.3, color=TXT2)
ax.axhline(0, color=GRIS, lw=0.6)
for t, c, ls, lab in [(2012, NARANJA, '-', '2012 (10 episodios)'), (2025, AZUL, '--', '2025 (falsa alarma)'),
                      (2026, NARANJA, ':', '2026 (pronóstico)'), (2027, TXT, '-', '2027 (parcial)')]:
    y = curva(t); ax.plot(range(len(y)), y, color=c, ls=ls, lw=1.4, marker='o', ms=2.5, label=lab)
ax.set_xticks(range(6), ['oct', 'nov', 'dic', 'ene', 'feb', 'mar'])
ax.yaxis.set_major_formatter(fcoma(0)); ax.set_ylabel('Anomalía acumulada (mm)')
ax.legend(fontsize=6.2, frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
fig.tight_layout(); fig.savefig('figuras/seguimiento_acumulado.png', bbox_inches='tight'); plt.close(fig)
print('ok')
