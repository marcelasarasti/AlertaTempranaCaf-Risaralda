"""
02_validacion_motor.py
Validación del motor de riesgo con precipitación enmascarada (franja 1200-2000 m).

  1. Ventanas fenológicas: floración = oct(t-1)-mar(t); llenado = may-sep(t).
  2. Anomalías = valor - media municipal 2007-2025.  Episodio: Y <= 0,8 * media municipal.
  3. Robustez: correlación sin los 8 valores repetidos de 2012 (0,75 t/ha).
  4. Colinealidad: correlaciones, VIF y correlaciones parciales floración / T(t-1) / HR(t-1).
  5. Validación dejando un año fuera (LOYO): medias municipales y cortes se estiman
     sin el año evaluado.  Reglas comparadas:
       R1  floración en terciles superior (Alto)
       R2  R1  o  anomalía de temperatura del año previo en tercil inferior
  6. Métricas con IC95 % de Wilson.
Salida: resultados/metricas_motor.json, resultados/base_motor.csv
"""
import json, os
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.proportion import proportion_confint

os.makedirs('resultados', exist_ok=True)

def num(s):
    return pd.to_numeric(s.astype(str).str.replace('.', '', regex=False).str.replace(',', '.'), errors='coerce') \
        if s.dtype == object else s

# ---------- datos ----------
b = pd.read_csv('data/base_maestra_v2.csv')
for c in ['Rendimiento_t_ha', 'Temperatura_media_anual_C', 'Humedad_relativa_media_anual_pct']:
    b[c] = pd.to_numeric(b[c].astype(str).str.replace(',', '.'), errors='coerce')
p = pd.read_csv('data/precip_mensual_mascara.csv')

def ventanas(df, col, anios):
    filas = []
    for t in anios:
        f = df[((df.Año == t - 1) & (df.Mes >= 10)) | ((df.Año == t) & (df.Mes <= 3))]
        l = df[(df.Año == t) & df.Mes.between(5, 9)]
        fs, fn = f.groupby('Codigo_DANE')[col].sum(), f.groupby('Codigo_DANE')[col].count()
        ls, ln = l.groupby('Codigo_DANE')[col].sum(), l.groupby('Codigo_DANE')[col].count()
        for c in fs.index:
            filas.append({'Año': t, 'Codigo_DANE': c,
                          'P_flor': fs[c] if fn[c] == 6 else np.nan, 'meses_flor': int(fn[c]),
                          'P_llen': ls.get(c, np.nan) if ln.get(c, 0) == 5 else np.nan})
    return pd.DataFrame(filas)

w = ventanas(p, 'P_franja_mm', range(2007, 2028))
w.to_csv('resultados/ventanas_franja.csv', index=False)
d = b[['Año', 'Codigo_DANE', 'Municipio', 'Rendimiento_t_ha',
       'Temperatura_media_anual_C', 'Humedad_relativa_media_anual_pct']].merge(w, on=['Año', 'Codigo_DANE'])
d = d.sort_values(['Codigo_DANE', 'Año'])
d['T_prev'] = d.groupby('Codigo_DANE').Temperatura_media_anual_C.shift(1)
d['HR_prev'] = d.groupby('Codigo_DANE').Humedad_relativa_media_anual_pct.shift(1)
g = d.groupby('Codigo_DANE')
for c, a in [('Rendimiento_t_ha', 'dY'), ('P_flor', 'dF'), ('P_llen', 'dL'), ('T_prev', 'dT'), ('HR_prev', 'dH')]:
    d[a] = d[c] - g[c].transform('mean')
d['ep'] = d.Rendimiento_t_ha <= 0.8 * g.Rendimiento_t_ha.transform('mean')
d.to_csv('resultados/base_motor.csv', index=False)
R = {'n_registros': len(d), 'n_episodios': int(d.ep.sum())}

# ---------- asociación y robustez ----------
r, pv = stats.pearsonr(d.dF, d.dY)
rep = (d.Año == 2012) & (d.Rendimiento_t_ha.round(2) == 0.75)
r2, pv2 = stats.pearsonr(d.dF[~rep], d.dY[~rep])
rs, pvs = stats.spearmanr(d.dF, d.dY)
R['asociacion'] = {'r_floracion': r, 'p': pv, 'r_sin_2012_repetidos': r2, 'p_sin_rep': pv2,
                   'n_repetidos': int(rep.sum()), 'spearman': rs, 'p_spearman': pvs,
                   'r_llenado': stats.pearsonr(d.dL, d.dY)[0]}
q = d.dF.quantile([1 / 3, 2 / 3]).values
d['nivel'] = pd.cut(d.dF, [-np.inf, *q, np.inf], labels=['Bajo', 'Medio', 'Alto'])
tab = d.groupby('nivel', observed=True).ep.agg(['count', 'sum'])
chi2, pchi, _, _ = stats.chi2_contingency(np.c_[tab['sum'], tab['count'] - tab['sum']])
R['terciles'] = {'cortes': q.tolist(), 'n': tab['count'].tolist(), 'episodios': tab['sum'].tolist(),
                 'chi2': chi2, 'p': pchi}
# sin repetidos 2012
e = d[~rep]; t2 = e.groupby('nivel', observed=True).ep.agg(['count', 'sum'])
R['terciles_sin_rep'] = {'n': t2['count'].tolist(), 'episodios': t2['sum'].tolist(),
                         'chi2': stats.chi2_contingency(np.c_[t2['sum'], t2['count'] - t2['sum']])[0]}

# ---------- colinealidad (2008-2025, con año previo) ----------
c = d.dropna(subset=['dT', 'dH']).copy()
X = c[['dF', 'dT', 'dH']].values
R['colinealidad'] = {
    'n': len(c),
    'corr': c[['dF', 'dT', 'dH']].corr().round(3).to_dict(),
    'VIF': {k: variance_inflation_factor(np.c_[np.ones(len(X)), X], i + 1) for i, k in enumerate(['dF', 'dT', 'dH'])}}

def parcial(y, x, z):
    Z = np.c_[np.ones(len(z)), z]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    rr = np.corrcoef(rx, ry)[0, 1]
    n, k = len(y), Z.shape[1] - 1
    tt = rr * np.sqrt((n - 2 - k) / (1 - rr ** 2))
    return rr, 2 * stats.t.sf(abs(tt), n - 2 - k)

y = c.dY.values
R['parciales'] = {
    'flor|T': parcial(y, c.dF.values, c.dT.values),
    'T|flor': parcial(y, c.dT.values, c.dF.values),
    'flor|T,H': parcial(y, c.dF.values, c[['dT', 'dH']].values),
    'T|flor,H': parcial(y, c.dT.values, c[['dF', 'dH']].values),
    'H|flor,T': parcial(y, c.dH.values, c[['dF', 'dT']].values)}
def r2(cols):
    Z = np.c_[np.ones(len(c)), c[cols].values]
    res = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return 1 - res.var() / y.var()
R['R2'] = {'flor': r2(['dF']), 'T': r2(['dT']), 'flor+T': r2(['dF', 'dT']), 'flor+T+H': r2(['dF', 'dT', 'dH'])}

# ---------- validación LOYO ----------
def loyo(datos, regla):
    out = []
    for yr in sorted(datos.Año.unique()):
        tr, te = datos[datos.Año != yr].copy(), datos[datos.Año == yr].copy()
        m = tr.groupby('Codigo_DANE')[['Rendimiento_t_ha', 'P_flor', 'T_prev']].mean()
        for col, a in [('P_flor', 'dF'), ('T_prev', 'dT')]:
            tr[a] = tr[col] - tr.Codigo_DANE.map(m[col]); te[a] = te[col] - te.Codigo_DANE.map(m[col])
        te['ep'] = te.Rendimiento_t_ha <= 0.8 * te.Codigo_DANE.map(m['Rendimiento_t_ha'])
        qf = tr.dF.quantile([1 / 3, 2 / 3]).values
        qt = tr.dT.quantile([1 / 3, 2 / 3]).values
        te['alerta'] = regla(te, qf, qt)
        te['nivel'] = pd.cut(te.dF, [-np.inf, *qf, np.inf], labels=['Bajo', 'Medio', 'Alto'])
        out.append(te)
    return pd.concat(out)

def metricas(o):
    tp = int((o.alerta & o.ep).sum()); fp = int((o.alerta & ~o.ep).sum())
    fn = int((~o.alerta & o.ep).sum()); tn = int((~o.alerta & ~o.ep).sum())
    ci = lambda k, n: list(proportion_confint(k, n, method='wilson'))
    return {'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn, 'alertas': tp + fp,
            'precision': tp / (tp + fp), 'precision_IC': ci(tp, tp + fp),
            'sensibilidad': tp / (tp + fn), 'sensibilidad_IC': ci(tp, tp + fn),
            'especificidad': tn / (tn + fp), 'especificidad_IC': ci(tn, tn + fp),
            'tasa_sin_alerta': fn / (fn + tn), 'prevalencia': (tp + fn) / len(o),
            'lift': (tp / (tp + fp)) / ((tp + fn) / len(o))}

R1 = lambda te, qf, qt: (te.dF > qf[1]).values
R2 = lambda te, qf, qt: ((te.dF > qf[1]) | (te.dT < qt[0])).values
base = d.dropna(subset=['T_prev'])                         # 2008-2025, 252 registros
o1, o2 = loyo(base, R1), loyo(base, R2)
R['LOYO'] = {'n': len(base), 'R1_floracion': metricas(o1), 'R2_combinada': metricas(o2),
             'tasas_nivel_R1': o1.groupby('nivel', observed=True).ep.mean().round(4).to_dict()}
# robustez: temperatura sin tendencia lineal municipal (calentamiento 2007-2025)
def sin_tendencia(gr):
    a, b0 = np.polyfit(gr.Año, gr.T_prev, 1); return gr.T_prev - (a * gr.Año + b0)
base = base.copy(); base['T_det'] = base.groupby('Codigo_DANE', group_keys=False).apply(sin_tendencia)
def loyo_det(datos):
    out = []
    for yr in sorted(datos.Año.unique()):
        tr, te = datos[datos.Año != yr], datos[datos.Año == yr].copy()
        m = tr.groupby('Codigo_DANE')[['Rendimiento_t_ha', 'P_flor']].mean()
        te['ep'] = te.Rendimiento_t_ha <= 0.8 * te.Codigo_DANE.map(m['Rendimiento_t_ha'])
        dFtr = tr.P_flor - tr.Codigo_DANE.map(m['P_flor']); te['dF'] = te.P_flor - te.Codigo_DANE.map(m['P_flor'])
        te['alerta'] = ((te.dF > dFtr.quantile(2 / 3)) | (te.T_det < tr.T_det.quantile(1 / 3))).values
        out.append(te)
    return pd.concat(out)
R['LOYO']['R2_T_sin_tendencia'] = metricas(loyo_det(base))
R['LOYO']['r_Tdet_dY'] = stats.pearsonr(base.T_det, base.dY)[0]
# detección por año (episodios capturados)
por_anio = pd.DataFrame({'episodios': o1.groupby('Año').ep.sum(),
                         'det_R1': o1[o1.ep].groupby('Año').alerta.sum(),
                         'det_R2': o2[o2.ep].groupby('Año').alerta.sum(),
                         'alertas_R1': o1.groupby('Año').alerta.sum(),
                         'alertas_R2': o2.groupby('Año').alerta.sum()}).fillna(0).astype(int)
por_anio.to_csv('resultados/loyo_por_anio.csv')
o2.to_csv('resultados/loyo_registros.csv', index=False)
# R1 también en 2007-2025 completo (sin T)
R['LOYO_R1_2007_2025'] = metricas(loyo(d, R1))

json.dump(R, open('resultados/metricas_motor.json', 'w'), indent=1, default=float)
print(json.dumps(R, indent=1, default=lambda x: round(float(x), 4)))
print(por_anio.to_string())
