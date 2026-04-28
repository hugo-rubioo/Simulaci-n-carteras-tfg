"""
=============================================================
SIMULACIÓN DE CARTERAS DE INVERSIÓN — TEORÍA DE MARKOWITZ
=============================================================
TFG: La Iniciación en la Inversión para los Jóvenes

Descripción:
    Cálculo de métricas de tres carteras de inversión aplicando
    la Teoría de Carteras de Markowitz (1952).

    Métricas calculadas:
        - Rentabilidad esperada (μ)
        - Volatilidad (σ)
        - Ratio de Sharpe
        - Rentabilidad real (fórmula de Fisher)
        - Capital final nominal y real a 40 años

Librerías necesarias:
    pip install numpy

Autor: Elaboración propia
Marco teórico: Markowitz, H. M. (1952). Portfolio selection.
               The Journal of Finance, 7(1), 77–91.
=============================================================
"""

import numpy as np

# =============================================================
# 1. PARÁMETROS DEL MODELO
# =============================================================

ASSETS = ['Letras Tesoro', 'Bonos 10a', 'IBEX 35', 'S&P 500', 'Oro']

# Rentabilidades esperadas anuales (%)
RET = np.array([2.5, 3.8, 7.2, 9.5, 5.0])

# Volatilidades anuales (%)
VOL = np.array([0.5, 4.5, 18.0, 15.5, 16.0])

# Matriz de correlaciones (5x5)
CORR = np.array([
    [ 1.00,  0.60, -0.10, -0.05, -0.20],
    [ 0.60,  1.00,  0.05,  0.10, -0.15],
    [-0.10,  0.05,  1.00,  0.75,  0.05],
    [-0.05,  0.10,  0.75,  1.00,  0.00],
    [-0.20, -0.15,  0.05,  0.00,  1.00],
])

# Matriz de varianzas-covarianzas: Σ = diag(σ) · ρ · diag(σ)
COV = np.outer(VOL / 100, VOL / 100) * CORR

# Supuestos generales
CAPITAL_INICIAL = 1000   # Euros
HORIZONTE       = 40     # Años
INFLACION       = 0.03   # 3% anual

# Pesos de cada cartera (deben sumar 1)
PROFILES = [
    {
        'label': 'Averso al riesgo',
        'w': np.array([0.40, 0.30, 0.05, 0.10, 0.15]),
    },
    {
        'label': 'Moderado',
        'w': np.array([0.15, 0.25, 0.20, 0.30, 0.10]),
    },
    {
        'label': 'Amante del riesgo',
        'w': np.array([0.03, 0.02, 0.35, 0.55, 0.05]),
    },
]

# =============================================================
# 2. FUNCIONES DE CÁLCULO
# =============================================================

def rentabilidad_esperada(w):
    """
    μ_p = Σ w_i · μ_i
    Media ponderada de las rentabilidades individuales.
    """
    return float(w @ RET)


def volatilidad(w):
    """
    σ_p = √(w^T · Σ · w)
    Raíz cuadrada de la forma cuadrática sobre la matriz de covarianzas.
    Captura el efecto de la diversificación entre activos.
    """
    varianza = float(w @ COV @ w)
    return np.sqrt(max(varianza, 0)) * 100  # En porcentaje


def ratio_sharpe(mu_p, sigma_p):
    """
    S = (μ_p - r_f) / σ_p
    Exceso de rentabilidad por unidad de riesgo.
    Activo libre de riesgo r_f = Letras del Tesoro (2,5%)
    """
    r_f = RET[0]  # 2,5% — Letras del Tesoro
    return (mu_p - r_f) / sigma_p if sigma_p > 0 else 0


def rentabilidad_real(mu_nominal):
    """
    r_real = (1 + r_nominal) / (1 + π) - 1   [Fórmula de Fisher]
    Rentabilidad descontada la inflación.
    """
    return ((1 + mu_nominal / 100) / (1 + INFLACION) - 1) * 100


def capital_nominal(mu_nominal):
    """
    C_nominal = Capital_inicial × (1 + μ_nominal)^T
    Capitalización compuesta anual — valor en euros corrientes.
    """
    return round(CAPITAL_INICIAL * (1 + mu_nominal / 100) ** HORIZONTE)


def capital_real(mu_nominal):
    """
    C_real = Capital_inicial × ((1 + μ_nominal) / (1 + π))^T
    Capitalización compuesta anual — valor en poder adquisitivo actual.
    """
    r_real = (1 + mu_nominal / 100) / (1 + INFLACION) - 1
    return round(CAPITAL_INICIAL * (1 + r_real) ** HORIZONTE)


# =============================================================
# 3. CÁLCULO Y RESULTADOS
# =============================================================

print("=" * 68)
print("  SIMULACIÓN DE CARTERAS — TEORÍA DE MARKOWITZ")
print(f"  Capital inicial: {CAPITAL_INICIAL} € | Horizonte: {HORIZONTE} años | Inflación: {INFLACION*100:.0f}%")
print("=" * 68)

for p in PROFILES:
    w    = p['w']
    mu   = rentabilidad_esperada(w)
    sig  = volatilidad(w)
    sha  = ratio_sharpe(mu, sig)
    mu_r = rentabilidad_real(mu)
    c_n  = capital_nominal(mu)
    c_r  = capital_real(mu)

    print(f"\n  {'─'*50}")
    print(f"  Perfil: {p['label']}")
    print(f"  {'─'*50}")
    print(f"  Pesos de la cartera:")
    for i, (asset, wi) in enumerate(zip(ASSETS, w)):
        print(f"      {asset:<18} {wi*100:.0f}%")
    print(f"\n  Métricas:")
    print(f"      Rentabilidad nominal (μ):    {mu:.2f} %")
    print(f"      Rentabilidad real (Fisher):  {mu_r:.2f} %")
    print(f"      Volatilidad (σ):             {sig:.2f} %")
    print(f"      Ratio de Sharpe:             {sha:.2f}")
    print(f"\n  Capital a {HORIZONTE} años:")
    print(f"      Valor nominal:   {c_n:>8,} €  (×{c_n/CAPITAL_INICIAL:.1f})".replace(',','.'))
    print(f"      Valor real:      {c_r:>8,} €  (×{c_r/CAPITAL_INICIAL:.1f})".replace(',','.'))
    print(f"      Ganancia nominal: +{c_n - CAPITAL_INICIAL:,} €".replace(',','.'))

print(f"\n{'='*68}")
print("  VERIFICACIÓN — Suma de pesos por cartera")
print(f"{'='*68}")
for p in PROFILES:
    total = sum(p['w']) * 100
    estado = "OK" if abs(total - 100) < 0.01 else "ERROR"
    print(f"  {p['label']:<22}: {total:.1f}%  [{estado}]")

print(f"\n{'='*68}")
print("  EJEMPLO NUMÉRICO — Cartera moderada paso a paso")
print(f"{'='*68}")
w_mod = PROFILES[1]['w']
print(f"\n  Rentabilidad esperada:")
terminos = " + ".join([f"{w_mod[i]:.2f}×{RET[i]}" for i in range(5)])
print(f"  μ = {terminos}")
print(f"  μ = {rentabilidad_esperada(w_mod):.4f} %")
print(f"\n  Volatilidad (forma matricial w^T · Σ · w):")
print(f"  σ = √{float(w_mod @ COV @ w_mod):.6f} × 100 = {volatilidad(w_mod):.4f} %")
mu_mod  = rentabilidad_esperada(w_mod)
sig_mod = volatilidad(w_mod)
print(f"\n  Ratio de Sharpe:")
print(f"  S = ({mu_mod:.2f} - {RET[0]}) / {sig_mod:.2f} = {ratio_sharpe(mu_mod, sig_mod):.4f}")
print(f"\n  Capital nominal a {HORIZONTE} años:")
print(f"  C = {CAPITAL_INICIAL} × (1 + {mu_mod/100:.4f})^{HORIZONTE} = {capital_nominal(mu_mod):,} €".replace(',','.'))
print(f"\n  Capital real a {HORIZONTE} años (Fisher, π={INFLACION*100:.0f}%):")
r_real_mod = (1 + mu_mod/100)/(1 + INFLACION) - 1
print(f"  r_real = (1+{mu_mod/100:.4f})/(1+{INFLACION}) - 1 = {r_real_mod:.4f}")
print(f"  C_real = {CAPITAL_INICIAL} × (1 + {r_real_mod:.4f})^{HORIZONTE} = {capital_real(mu_mod):,} €".replace(',','.'))
print(f"\n{'='*68}\n")
