"""
06_figura_precipitacion_mensual.py
Figura del artículo: correlación mes a mes entre lluvia y rendimiento (anomalías) y episodios
por tercil de lluvia en las ventanas fenológicas, con la precipitación de la franja 1200-2000 m.
Coincide con las cifras del texto (terciles de floración 4,5 / 15,9 / 32,6 %).
Salida: figuras/precipitacion_mensual.png
"""
import os
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

AZUL, NARANJA, GRIS, TXT, TXT2, SOMBRA = '#2a78d6', '#eb6834', '#c9c8c2', '#0b0b0b', '#52514e', '#f1f0eb'
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': GRIS, 'axes.labelcolor': TXT2,
                     'xtick.color': TXT2, 'ytick.color': TXT2, 'font.family': 'serif'})
fmt = FuncFormatter(lambda v, _: f'{v:.1f}'.replace('.', ',').replace('-', '−'))

d = pd.read_csv('resultados/base_motor.csv')          # anomalías y episodios (02_validacion_motor.py)
p = pd.read_csv('data/precip_mensual_mascara.csv')     # lluvia mensual en la franja (01_mascara_dem.py)
p['Pa'] = p.P_franja_mm - p.groupby(['Codigo_DANE', 'Mes']).P_franja_mm.transform('mean')

# correlación mes a mes: 12 meses del año t-1 y 12 del año t
R = []
for lag in (1, 0):
    for m in range(1, 13):
        s = p[p.Mes == m][['Año', 'Codigo_DANE', 'Pa']].copy(); s['Año'] += lag
        x = d[['Año', 'Codigo_DANE', 'dY']].merge(s, on=['Año', 'Codigo_DANE'])
        r, pv = stats.pearsonr(x.Pa, x.dY); R.append((r, pv))

# episodios por tercil de la anomalía (mm) en cada ventana
tasas = {}
for v in ['dF', 'dL']:
    q = pd.qcut(d[v], 3, labels=['Seca', 'Media', 'Lluviosa'])
    tasas[v] = (100 * d.groupby(q, observed=True).ep.mean()).round(1)
print({k: v.to_dict() for k, v in tasas.items()})

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={'width_ratios': [1.95, 1.1]})
xs = np.arange(24)
for i0, i1, lab in [(9, 14, 'Floración'), (16, 20, 'Llenado del grano')]:
    a1.axvspan(i0 - 0.5, i1 + 0.5, color=SOMBRA, lw=0, zorder=0)
    a1.text((i0 + i1) / 2, 0.385, lab, ha='center', va='center', fontsize=7.4, color=TXT)
cols = [(NARANJA if r < 0 else AZUL) if pv < 0.01 else GRIS for r, pv in R]
a1.bar(xs, [r for r, _ in R], 0.72, color=cols, zorder=2)
a1.axhline(0, color=TXT2, lw=0.8, zorder=3)
a1.axvline(11.5, color=TXT2, lw=0.6, ls='--', zorder=1)
a1.yaxis.grid(True, color='#eeeeea', lw=0.6); a1.set_axisbelow(True)
a1.set_xticks(xs, list('EFMAMJJASOND') * 2, fontsize=7)
a1.text(5.5, -0.2, 'Año anterior ($t-1$)', ha='center', fontsize=7.5, color=TXT, transform=a1.get_xaxis_transform())
a1.text(17.5, -0.2, 'Año de cosecha ($t$)', ha='center', fontsize=7.5, color=TXT, transform=a1.get_xaxis_transform())
a1.set_ylim(-0.36, 0.43); a1.set_xlim(-0.7, 23.7)
a1.yaxis.set_major_formatter(fmt); a1.set_ylabel('r de Pearson')
a1.set_title('(a) Lluvia mensual y rendimiento (anomalías)', fontsize=8.5, color=TXT, loc='left')
for sp in ['top', 'right']: a1.spines[sp].set_visible(False)
a1.legend(handles=[Patch(color=NARANJA, label='Menos rendimiento ($p<0{,}01$)'),
                   Patch(color=AZUL, label='Más rendimiento ($p<0{,}01$)'),
                   Patch(color=GRIS, label='No significativa')],
          frameon=False, fontsize=6.8, loc='upper center', ncol=3, bbox_to_anchor=(0.5, -0.3),
          handlelength=1.1, columnspacing=1.0)

etq = ['Seca', 'Media', 'Lluviosa']
pos, vals, colsb = [], [], []
for i, v in enumerate(['dF', 'dL']):
    for j, e in enumerate(etq):
        pos.append(i * 4.3 + j * 1.3); vals.append(tasas[v][e])
        colsb.append(NARANJA if (v == 'dF' and e == 'Lluviosa') or (v == 'dL' and e == 'Seca') else GRIS)
bars = a2.bar(pos, vals, 1.0, color=colsb)
for bb, v in zip(bars, vals):
    a2.text(bb.get_x() + bb.get_width() / 2, v + 0.9, f'{v:.1f}'.replace('.', ',') + '%', ha='center',
            fontsize=6.0, color=TXT,
            bbox=dict(facecolor='white', edgecolor='none', pad=0.4), zorder=4)
base_r = 100 * d.ep.mean()
a2.axhline(base_r, color=TXT2, lw=0.8, ls='--')
a2.text(pos[-1] + 0.5, base_r + 0.6, f'tasa base {base_r:.1f}%'.replace('.', ','), fontsize=6.0, color=TXT2,
        ha='right', va='bottom')
a2.set_xticks(pos, etq * 2, fontsize=5.4)
for i, nom in enumerate(['Floración', 'Llenado']):
    a2.text(i * 4.3 + 1.3, -7.8, nom, ha='center', fontsize=7.5, color=TXT)
a2.set_ylim(0, 38); a2.set_ylabel('% de registros con episodio')
a2.set_title('(b) Episodios por tercil de lluvia', fontsize=8.5, color=TXT, loc='left')
for sp in ['top', 'right']: a2.spines[sp].set_visible(False)
fig.tight_layout(w_pad=1.5)
os.makedirs('figuras', exist_ok=True)
fig.savefig('figuras/precipitacion_mensual.png', dpi=300, bbox_inches='tight')
print('figuras/precipitacion_mensual.png')
