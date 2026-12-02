"""
05_figuras_presentacion.py  Figuras para las diapositivas del video (fondo transparente,
tipografía DM Sans, letras grandes). Usa los mismos datos y resultados de 01-03.
"""
import os, json, unicodedata
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, ListedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
from scipy import stats

os.makedirs('figuras_pres', exist_ok=True)
AZUL, NARANJA, GRIS, TXT, TXT2 = '#2a78d6', '#eb6834', '#c9c8c2', '#16202b', '#55606b'
NAR_CL = '#f6b896'
DIV = LinearSegmentedColormap.from_list('div', ['#0d366b', '#3987e5', '#9ec5f4', '#f1efe9',
                                                '#f7b394', '#eb6834', '#7a2a0f'])
GRISES = LinearSegmentedColormap.from_list('g', ['#efece5', '#c9c8c2', '#8a8984', '#4f4e4a'])
plt.rcParams.update({'font.family': 'DM Sans', 'font.size': 15, 'axes.edgecolor': GRIS,
                     'axes.labelcolor': TXT2, 'xtick.color': TXT2, 'ytick.color': TXT2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 200,
                     'savefig.transparent': True})
coma = lambda v, d=0: f'{v:.{d}f}'.replace('.', ',')
fcoma = lambda d: FuncFormatter(lambda v, _: coma(v, d))
guarda = lambda f, n: (f.savefig(f'figuras_pres/{n}.png', bbox_inches='tight', pad_inches=0.05), plt.close(f))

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
LIM = (-76.32, -75.35, 4.68, 5.48)

def marco(ax):
    ax.set_xlim(LIM[0], LIM[1]); ax.set_ylim(LIM[2], LIM[3]); ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(''); ax.set_ylabel('')
    for s in ax.spines.values(): s.set_visible(False)

d = pd.read_csv('resultados/base_motor.csv')
p = pd.read_csv('data/precip_mensual_mascara.csv')

# 1. episodios por año ---------------------------------------------------------
e = d.groupby('Año').ep.sum()
fig, ax = plt.subplots(figsize=(10, 4.2))
col = [NARANJA if a in (2012, 2013, 2014) else (NAR_CL if v > 0 else GRIS) for a, v in e.items()]
ax.bar(e.index, e.values, color=col, width=0.72)
for a, v in e.items():
    ax.text(a, v + 0.2, str(v), ha='center', va='bottom', fontsize=14, color=TXT)
ax.set_xticks(e.index, [f"’{str(a)[2:]}" for a in e.index], fontsize=13)
ax.set_yticks([]); ax.spines['left'].set_visible(False)
ax.set_ylim(0, 11.5)
guarda(fig, 'episodios_anio')

# 2. mapa de episodios por municipio -----------------------------------------
cnt = d.groupby('Codigo_DANE').ep.sum()
g = geo.join(cnt, on='Codigo_DANE')
cm = LinearSegmentedColormap.from_list('o', ['#fbe3d6', NARANJA, '#7a2a0f'])
fig, ax = plt.subplots(figsize=(6.2, 6.2))
g.plot(ax=ax, color=[cm(v / 5) for v in g.ep], edgecolor='#f6f4ef', lw=1.2)
for _, r in g.iterrows():
    pt = r.geometry.representative_point()
    ax.text(pt.x, pt.y, str(int(r.ep)), ha='center', va='center', fontsize=15, fontweight='bold',
            color='white' if r.ep >= 3 else TXT)
marco(ax)
guarda(fig, 'mapa_episodios')

# 3. correlación mensual (máscara) --------------------------------------------
b = d[['Año', 'Codigo_DANE', 'dY']]
filas = []
for k, (lag, mes) in enumerate([(1, m) for m in range(1, 13)] + [(0, m) for m in range(1, 13)]):
    q = p.assign(Año=p.Año + lag)[p.Mes == mes].copy()
    q['dP'] = q.P_franja_mm - q.groupby('Codigo_DANE').P_franja_mm.transform('mean')
    m = b.merge(q[['Año', 'Codigo_DANE', 'dP']], on=['Año', 'Codigo_DANE'])
    r, pv = stats.pearsonr(m.dP, m.dY)
    filas.append((k, r, pv))
fig, ax = plt.subplots(figsize=(12, 4.4))
ax.axvspan(8.5, 14.5, color='#e9e5dc', lw=0); ax.axvspan(15.5, 20.5, color='#e9e5dc', lw=0)
ax.text(11.5, 0.33, 'Floración', ha='center', fontsize=15, color=TXT)
ax.text(18, 0.33, 'Llenado del grano', ha='center', fontsize=15, color=TXT)
for k, r, pv in filas:
    c = (NARANJA if r < 0 else AZUL) if pv < 0.01 else GRIS
    ax.bar(k, r, color=c, width=0.72)
ax.axhline(0, color=TXT2, lw=1)
L = 'EFMAMJJASOND'
ax.set_xticks(range(24), list(L) * 2, fontsize=13)
ax.yaxis.set_major_formatter(fcoma(1)); ax.set_ylim(-0.36, 0.38)
ax.set_ylabel('r de Pearson')
ax.text(5.5, -0.48, 'Año anterior (t−1)', ha='center', fontsize=14, color=TXT2)
ax.text(17.5, -0.48, 'Año de cosecha (t)', ha='center', fontsize=14, color=TXT2)
guarda(fig, 'corr_mensual')

# 4. máscara DEM -----------------------------------------------------------------
el = np.load('data/elev_0p01.npy'); band = np.load('data/band_counts_0p0025.npy') / 9.0
fig, ax = plt.subplots(figsize=(6.6, 6.6))
ax.imshow(el, extent=EXT, cmap=GRISES, vmin=0, vmax=4500, interpolation='nearest')
ax.imshow(np.ma.masked_where(band < 0.5, band), extent=EXT, cmap=ListedColormap([NARANJA]), alpha=0.8,
          interpolation='nearest')
for x in np.arange(-76.6, -75.29, 0.05): ax.axvline(x, color='white', lw=0.3, alpha=0.7)
for y in np.arange(4.55, 5.66, 0.05): ax.axhline(y, color='white', lw=0.3, alpha=0.7)
geo.boundary.plot(ax=ax, color=TXT, lw=0.9)
marco(ax)
guarda(fig, 'mascara')

# 5. validación por año (sin texto) ---------------------------------------------
pa = pd.read_csv('resultados/loyo_por_anio.csv')
fig, ax = plt.subplots(figsize=(12, 4.6))
x = np.arange(len(pa)); w = 0.27
ax.bar(x - w, pa.episodios, w, color=GRIS, label='Episodios observados')
ax.bar(x, pa.det_R1, w, color=AZUL, label='Detectados solo con floración')
ax.bar(x + w, pa.det_R2, w, color=NARANJA, label='Detectados con floración o año previo frío')
ax.set_xticks(x, [f"’{str(a)[2:]}" for a in pa.Año], fontsize=13)
ax.set_ylabel('Municipios'); ax.set_ylim(0, 11)
ax.legend(fontsize=14, frameon=False, loc='upper right')
guarda(fig, 'validacion')

# 6. mapas del prototipo --------------------------------------------------------
A = pd.read_csv('resultados/boletin_cosecha2026.csv')
C = pd.read_csv('resultados/replay_2012.csv')
an = np.load('resultados/anomalia_pixel_2026.npy'); fr = np.load('resultados/fraccion_franja_pixel.npy')
U = json.load(open('resultados/alerta_operativa.json'))['umbrales']['floracion_mm']

c12 = C[C.mes == 'nov-2011'].set_index('Codigo_DANE')
g = geo.join(c12, on='Codigo_DANE')
fig, ax = plt.subplots(figsize=(6.2, 6.2))
g.plot(ax=ax, color=[NARANJA if v else GRIS for v in g.alerta], edgecolor='#f6f4ef', lw=1.2)
pts = g[g.episodio_2012].geometry.representative_point()
ax.scatter(pts.x, pts.y, s=120, marker='X', color=TXT, edgecolor='white', lw=1)
marco(ax); guarda(fig, 'mapa_2012')

g = geo.join(A.set_index('Codigo_DANE'), on='Codigo_DANE')
colp = {1: NARANJA, 2: NAR_CL, 3: GRIS}
fig, ax = plt.subplots(figsize=(6.2, 6.2))
g.plot(ax=ax, color=[colp[v] for v in g.prioridad], edgecolor='#f6f4ef', lw=1.2)
for _, r in g[g.prioridad == 1].iterrows():
    pt = r.geometry.representative_point()
    dx = {66383: (-0.17, -0.04), 66687: (0.15, 0.07)}[r.Codigo_DANE]
    ax.annotate(NOM[r.Codigo_DANE], (pt.x, pt.y), (pt.x + dx[0], pt.y + dx[1]), fontsize=15, ha='center',
                color=TXT, fontweight='bold', arrowprops=dict(arrowstyle='-', color=TXT2, lw=1))
marco(ax); guarda(fig, 'mapa_2026_prioridad')

fig, ax = plt.subplots(figsize=(6.2, 6.2))
am = np.ma.masked_where(fr < 0.25, an)
im = ax.imshow(am, extent=EXT, cmap=DIV, norm=TwoSlopeNorm(0, -300, 300), interpolation='nearest')
geo.boundary.plot(ax=ax, color=TXT, lw=0.8)
for i, j in zip(*np.where((fr >= 0.25) & (an > U[1]))):
    ax.add_patch(Rectangle((EXT[0] + j * 0.05, EXT[3] - (i + 1) * 0.05), 0.05, 0.05, fill=False,
                           hatch='///', lw=0, edgecolor=TXT, alpha=0.6))
marco(ax)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.01, orientation='horizontal')
cb.ax.xaxis.set_major_formatter(fcoma(0)); cb.ax.tick_params(labelsize=13)
cb.set_label('Anomalía de floración (mm)', fontsize=14, color=TXT2); cb.outline.set_visible(False)
guarda(fig, 'mapa_2026_pixeles')

# 7. seguimiento acumulado --------------------------------------------------------
clim = p[p.Año <= 2025].groupby(['Codigo_DANE', 'Mes']).P_franja_mm.mean()
VEN = [10, 11, 12, 1, 2, 3]
def curva(t):
    v = []
    for m in VEN:
        yr = t - 1 if m >= 10 else t
        q = p[(p.Año == yr) & (p.Mes == m)].set_index('Codigo_DANE').P_franja_mm
        if q.empty: break
        v.append((q - [clim[(c, m)] for c in q.index]).mean())
    return np.cumsum(v)
fig, ax = plt.subplots(figsize=(8.6, 5.2))
hist = np.array([curva(t) for t in range(2007, 2026)])
ax.fill_between(range(6), hist.min(0), hist.max(0), color=GRIS, alpha=0.45, lw=0)
ax.axhline(U[1], color=TXT2, lw=1.4, ls='--'); ax.axhline(0, color=GRIS, lw=1)
ax.text(1.45, U[1] + 12, 'umbral (tercil alto)', va='bottom', fontsize=14, color=TXT2)
for t, c, ls, lab in [(2012, NARANJA, '-', '2012'), (2025, AZUL, '--', '2025'),
                      (2026, NARANJA, ':', '2026'), (2027, TXT, '-', '2027')]:
    y = curva(t); ax.plot(range(len(y)), y, color=c, ls=ls, lw=2.8, marker='o', ms=6)
    ax.text(len(y) - 1 + 0.08, y[-1] + {2026: -26, 2025: 20}.get(t, 0), lab, fontsize=15, color=c, va='center',
            fontweight='bold')
ax.set_xticks(range(6), ['oct', 'nov', 'dic', 'ene', 'feb', 'mar'])
ax.yaxis.set_major_formatter(fcoma(0)); ax.set_ylabel('Anomalía acumulada (mm)')
ax.set_xlim(-0.2, 5.6)
guarda(fig, 'seguimiento')
print('ok')
