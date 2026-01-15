"""
=====================================================================
Supplementary Material S1
Python Implementation of the Time‑Dependent Multi‑Domain LED Model
=====================================================================

This file accompanies the article:

    "Multi-Domain Model for Predicting Aging in Phosphor Converted
     White LEDs with a Mix of Multiple Phosphors"

It implements the full simulation framework used to generate the
results in the paper, including:

    • Electrical branch with aging‑dependent series resistance
    • Optical branch (radiative recombination)
    • Multi‑phosphor Arrhenius‑type degradation model
    • Combined optical output after phosphor conversion
    • Parameter sets extracted from measurements (0–336h … 0–5040h)
    • Example usage demonstrating how to run the model

The structure of this file mirrors the structure of the article:

    Section 3 — Multi‑Domain LED Model
    Section 4 — Time‑Dependent Electrical Model
    Section 5 — Phosphor Aging Model
    Section 6 — Combined Optical Output
    Section 7 — Parameter Extraction and Validation

All functions include docstrings referencing the corresponding
equations in the manuscript.

Author: Márton Németh et al.
=====================================================================
"""

import math
import scipy
from scipy.optimize import minimize_scalar


# =====================================================================
# SECTION 4 — ELECTRICAL BRANCH WITH AGING
# =====================================================================
def electricSimModelMultiExp(Electric_params, T, I_F,
                             t_series, T_series, IF_series):
    """
    Computes the aged forward voltage V_F(t) at operating point (T, I_F).

    Implements Eq. (1) of the article:
        R_S(t) = R_S * (1 + α_e * exp(β_e * DP))

    where:
        DP = Σ I_F(t) Δt   (accumulated forward‑current stress)

    Parameters
    ----------
    Electric_params : tuple
        (R_S0, m_e, log10(I0e), a_e, b_e, c_e, d_e, e_e, f_e,
         α_e, β_e, T_ref)
    T : float
        Junction temperature during measurement (°C)
    I_F : float
        Forward current during measurement (A)
    t_series : list
        Time points of aging history (hours)
    T_series : list
        Temperatures between time points (K)
    IF_series : list
        Forward currents between time points (A)

    Returns
    -------
    float
        Aged forward voltage V_F (V)
    """

    Re0 = Electric_params[0]
    me  = Electric_params[1]
    I0e = 10 ** Electric_params[2]
    ae, be, ce = Electric_params[3], Electric_params[4], Electric_params[5]
    de, ee, fe = Electric_params[6], Electric_params[7], Electric_params[8]
    alpha_e, beta_e = Electric_params[9], Electric_params[10]
    Tref = Electric_params[-1]

    # Thermal voltage at reference temperature
    UT = 1.38e-23 * (Tref + 273.15) / 1.602e-19

    # Accumulated current stress DP
    DP = 0
    for i in range(len(t_series) - 1):
        dt = t_series[i+1] - t_series[i]
        DP += IF_series[i] * dt

    # Aged series resistance
    Re = Re0 * (1 + alpha_e * math.exp(beta_e * DP))

    # Forward voltage according to Delphi4LED electrical branch
    V_F = (Re * I_F
           + me * UT * math.log(I_F / I0e + 1)
           + (ae * I_F**2 + be * I_F + ce) * (T**2 - Tref**2)
           + (de * I_F**2 + ee * I_F + fe) * (T - Tref))

    return V_F


# =====================================================================
# SECTION 3 — OPTICAL BRANCH (WITHOUT PHOSPHOR AGING)
# =====================================================================
def opticSim0(Electric_params, Optic_params, T, I_F):
    """
    Computes the radiative optical power before phosphor conversion.

    This corresponds to the optical branch of the Delphi4LED model
    (Section 3 of the article).

    Returns
    -------
    float
        Radiative flux before phosphor (W)
    """

    Rr = Optic_params[0]
    mr = Optic_params[1]
    I0r = 10 ** Optic_params[2]
    ar, br, cr = Optic_params[3], Optic_params[4], Optic_params[5]
    dr, er, fr = Optic_params[6], Optic_params[7], Optic_params[8]

    me  = Electric_params[1]
    I0e = 10 ** Electric_params[2]
    ae, be, ce = Electric_params[3], Electric_params[4], Electric_params[5]
    de, ee, fe = Electric_params[6], Electric_params[7], Electric_params[8]
    Tref = Electric_params[-1]

    UT = 1.38e-23 * (Tref + 273.15) / 1.602e-19

    # Voltage driving the radiative branch
    V_r = (me * UT * math.log(I_F / I0e + 1)
           + (ae * I_F**2 + be * I_F + ce) * (T**2 - Tref**2)
           + (de * I_F**2 + ee * I_F + fe) * (T - Tref))

    # Solve for radiative current I_r
    def Ir_error(Ir):
        return abs(Rr * Ir
                   + mr * UT * math.log(Ir / I0r + 1)
                   + (ar * I_F**2 + br * I_F + cr) * (T**2 - Tref**2)
                   + (dr * I_F**2 + er * I_F + fr) * (T - Tref)
                   - V_r)

    res = minimize_scalar(Ir_error, bounds=(1e-5, 2), method='bounded')
    I_r = res.x

    # Radiative optical power
    return (mr * I_r * UT * math.log(I_r / I0r + 1)
            + I_r * ((ar * I_F**2 + br * I_F + cr) * (T**2 - Tref**2)
                     + (dr * I_F**2 + er * I_F + fr) * (T - Tref)))


# =====================================================================
# SECTION 5 — MULTI‑PHOSPHOR AGING MODEL
# =====================================================================
def eqi(R1, R2, R3, R4, R5, R6, R7, R8, R9,
        R10, R11, R12,
        t_series, T_series, IF_series,
        Electric_params, Optic_params):
    """
    Computes the aged efficiencies (η₁, η₂, η₃) of the three effective
    phosphor components.

    Implements Eq. (7)–(9) of the article:
        η_i(t) = η_i(0) * exp( k_i * t )
        k_i = α_i * exp( β_i / (T + γ_i * Φ_e) )

    Returns
    -------
    tuple
        (η₁, η₂, η₃)
    """

    # Initial phosphor efficiencies from spectral decomposition
    a, b, c = 0.55, 0.289, 0.04

    for i in range(len(t_series) - 1):
        dt = t_series[i+1] - t_series[i]
        T  = T_series[i]
        IF = IF_series[i]

        # Radiant flux before phosphor
        Fi0 = opticSim0(Electric_params, Optic_params,
                        T - 273.15 + 150 * IF, IF)

        # Arrhenius‑type degradation
        a *= math.exp(R1 * math.exp(R2 / (T + R3 * Fi0 * (R10 + 0.695*(0.55 - a)))) * dt)
        b *= math.exp(R4 * math.exp(R5 / (T + R6 * Fi0 * (R11 + 0.82 *(0.289 - b)))) * dt)
        c *= math.exp(R7 * math.exp(R8 / (T + R9 * Fi0 * (R12 + 0.895*(0.04 - c)))) * dt)

    return (a, b, c)


# =====================================================================
# SECTION 6 — FULL OPTICAL MODEL INCLUDING PHOSPHOR AGING
# =====================================================================
def opticSimModelMultiExp(Electric_params, Optic_params,
                          T, I_F, t_series, T_series, IF_series):
    """
    Computes the aged emitted radiant flux φ_e(t) in mW.

    Combines:
        • Radiative recombination (opticSim0)
        • Phosphor degradation (eqi)
        • Blue‑channel contribution (fixed 12.1%)

    Returns
    -------
    float
        Aged radiant flux (mW)
    """

    # Extract phosphor parameters
    R1, R2, R3 = Optic_params[9],  Optic_params[10], Optic_params[11]
    R4, R5, R6 = Optic_params[12], Optic_params[13], Optic_params[14]
    R7, R8, R9 = Optic_params[15], Optic_params[16], Optic_params[17]
    R10, R11, R12 = Optic_params[18], Optic_params[19], Optic_params[20]

    # Compute aged phosphor efficiencies
    a, b, c = eqi(R1, R2, R3, R4, R5, R6, R7, R8, R9,
                  R10, R11, R12,
                  t_series, T_series, IF_series,
                  Electric_params, Optic_params)

    # Total transmission = blue share + aged phosphor shares
    trans = 0.121 + a + b + c

    # Radiative flux before phosphor
    Fi = opticSim0(Electric_params, Optic_params, T, I_F)

    # Output radiant flux in mW
    return 1000 * trans * Fi


# =====================================================================
# SECTION 7 — PARAMETER SETS (ALL EXTRACTION WINDOWS)
# =====================================================================
# All parameter sets are stored in a dictionary for clarity.
# Keys correspond to the extraction window used in the article.

PARAMETER_SETS = {

    "0-336h": {
        "Electric": (
            2.57026525e+00, 1.68644441e+00, -2.40930313e+01,
            -1.10513694e-04, 4.75131790e-05, 2.78918732e-07,
            1.89052410e-02, -8.54506674e-03, -9.37858659e-04,
            -2.02717701e-02, -7.78973127e+04, 75
        ),
        "Optic": (
            1.25198049e-01, 1.71334631e+00, -2.40489829e+01,
            -1.43692576e-04, 5.96567792e-05, -2.17221880e-07,
            2.29428315e-02, -9.89725322e-03, -8.10076754e-04,
            -8.91727698e-05, -3.37397395e+04, 6.04063251e+07,
            -8.54148648e-01, -3.88852799e+03, 1.49603165e+03,
            -6.12786547e+10, -1.07142694e+04, 1.86873970e-01,
            4.60972187e-01, 5.15490505e-01, 9.14719648e+00
        )
    },

    "0-650h": {
        "Electric": (
            2.58585828e+00, 1.64364532e+00, -2.46867666e+01,
            -1.37745939e-04, 5.34559413e-05, -1.08451827e-07,
            2.36628775e-02, -9.57940483e-03, -8.74412956e-04,
            -2.37801900e-02, -1.00000000e+05, 75
        ),
        "Optic": (
            1.76912373e-01, 1.56598760e+00, -2.61543030e+01,
            -2.40764113e-04, 8.55995408e-05, -1.88230759e-06,
            3.79860522e-02, -1.38296480e-02, -5.67340462e-04,
            -1.25501591e-04, -4.41378164e+03, 2.05726087e+05,
            -4.74959130e+02, -5.50986795e+03, 2.12469403e+03,
            -9.99986276e+15, -1.51528413e+04, 2.64754433e-01,
            6.56203774e-01, 7.46556249e-02, 9.99998086e+00
        )
    },

    "0-1008h": {
        "Electric": (
            2.59147877e+00, 1.63812855e+00, -2.47671379e+01,
            -1.46472350e-04, 5.57076663e-05, -2.36011502e-07,
            2.47737081e-02, -9.88639908e-03, -8.58148072e-04,
            -2.67588869e-02, -1.20973327e+05, 75
        ),
        "Optic": (
            9.70183083e-02, 1.70263760e+00, -2.41975354e+01,
            -1.61490377e-04, 6.41691042e-05, -6.19152997e-07,
            2.56996408e-02, -1.06106880e-02, -7.53448902e-04,
            -1.12945985e-04, -2.84886119e+03, 8.79384259e+04,
            -2.17985673e+04, -6.59898846e+03, 1.91213300e+03,
            -2.59247605e+13, -1.36369030e+04, 5.57777145e+00,
            5.90554849e-01, 1.14272864e-02, 2.22863476e+01
        )
    },

    "0-1343h": {
        "Electric": (
            2.59495353e+00, 1.64056199e+00, -2.47335609e+01,
            -1.45367356e-04, 5.45468346e-05, -1.78234581e-07,
            2.46784184e-02, -9.72319970e-03, -8.69351316e-04,
            -2.90753787e-02, -7.68487537e+05, 75
        ),
        "Optic": (
            7.24377417e-02, 1.74895815e+00, -2.36037284e+01,
            -1.31306675e-04, 5.52666518e-05, -1.23003449e-07,
            2.11485030e-02, -9.28215742e-03, -8.29484185e-04,
            -8.39262760e-05, -4.09236169e+06, 1.24447977e+09,
            -1.04365502e+08, -9.52288289e+03, 7.42959225e+02,
            -5.56732480e+15, -1.65625597e+04, 1.45748343e+01,
            2.20607585e+00, 2.07906088e-02, 1.62053421e+01
        )
    },

    "0-2033h": {
        "Electric": (
            2.59926714e+00, 1.63584970e+00, -2.48020398e+01,
            -1.48309768e-04, 5.58213144e-05, -3.06789431e-07,
            2.53660727e-02, -9.98644183e-03, -8.47530272e-04,
            -3.11218274e-02, -9.17293122e+05, 75
        ),
        "Optic": (
            6.20889010e-02, 1.75610701e+00, -2.35168791e+01,
            -1.34009075e-04, 5.76490168e-05, -4.32872478e-07,
            2.14973718e-02, -9.62855743e-03, -7.87159563e-04,
            -7.56342609e-05, -1.43602613e+04, 4.73880527e+09,
            -3.15348214e+05, -7.43432194e+03, 7.04814432e+02,
            -9.99967886e+15, -1.66630692e+04, 2.43755499e+01,
            4.70082692e+00, 5.23680445e-02, 8.23160873e+00
        )
    },

    "0-2352h": {
        "Electric": (
            2.60503013e+00, 1.62837308e+00, -2.49091830e+01,
            -1.53298341e-04, 5.60804759e-05, -2.66358027e-07,
            2.64219465e-02, -1.01008683e-02, -8.51314725e-04,
            -3.28514791e-02, -5.43317707e-02, 75
        ),
        "Optic": (
            4.87653178e-02, 1.76671998e+00, -2.33868625e+01,
            -1.25392739e-04, 5.49947417e-05, -2.92136140e-07,
            2.02648426e-02, -9.25139237e-03, -8.09896408e-04,
            -7.87356618e-05, -3.15515651e+03, 1.69498219e+07,
            -1.80781675e+06, -8.08001883e+03, 5.41975317e+02,
            -5.10916583e+05, -7.81377534e+03, 4.39878840e+02,
            1.54429813e+00, 1.25154314e-01, 1.10654275e-01
        )
    },

    "0-3700h": {
        "Electric": (
            2.60670128e+00, 1.63454811e+00, -2.48215095e+01,
            -1.47698860e-04, 5.56734592e-05, -2.76971394e-07,
            2.52790554e-02, -9.98445603e-03, -8.54102587e-04,
            -3.47064329e-02, -2.00528568e-01, 75
        ),
        "Optic": (
            1.94254298e-02, 1.82527916e+00, -2.26926395e+01,
            -6.16099181e-05, 3.80567709e-05, 7.36414072e-07,
            1.07017202e-02, -6.78358336e-03, -9.57250545e-04,
            -8.05248407e-05, -2.65235812e+03, 8.07618624e+06,
            -2.26403728e+06, -8.13713861e+03, 8.89558339e+01,
            -1.73258567e+09, -1.12136223e+04, 4.37802885e+04,
            1.76328357e-01, 9.82580016e-01, 1.70246245e-05
        )
    },

    "0-4367h": {
        "Electric": (
            2.61174371e+00, 1.63092566e+00, -2.48729024e+01,
            -1.64433399e-04, 5.90520381e-05, -4.74243300e-07,
            2.83245440e-02, -1.06172032e-02, -8.19683847e-04,
            -3.62687436e-02, -9.67051455e+05, 75
        ),
        "Optic": (
            3.69382593e-02, 1.78018220e+00, -2.32249735e+01,
            -1.36492626e-04, 5.98550394e-05, -7.97943912e-07,
            2.17281208e-02, -9.92843550e-03, -7.43184742e-04,
            -8.24085865e-05, -4.27322984e+04, 2.89582735e+11,
            -6.25882795e+06, -8.63500093e+03, 2.82602202e+02,
            -5.01179519e+06, -7.85436363e+03, 1.90830538e-01,
            4.69688728e+00, 3.27908323e-01, 9.49440856e-04
        )
    },

    "0-4704h": {
        "Electric": (
            2.60670128e+00, 1.63454811e+00, -2.48215095e+01,
            -1.47698860e-04, 5.56734592e-05, -2.76971394e-07,
            2.52790554e-02, -9.98445603e-03, -8.54102587e-04,
            -3.47064329e-02, -2.00528568e-01, 75
        ),
        "Optic": (
            5.58924791e-02, 1.74808213e+00, -2.36206865e+01,
            -1.04073718e-04, 5.22334758e-05, -3.17390646e-07,
            1.62286987e-02, -8.64758937e-03, -8.19260572e-04,
            -8.32991668e-05, -1.06226025e+04, 1.46829375e+07,
            -5.22698476e+05, -7.60539801e+03, 1.61063295e+02,
            -1.09075262e+10, -1.21893496e+04, 8.87191855e+04,
            6.79358177e-02, 5.35633223e-01, 5.49220887e-05
        )
    },

    "0-5040h": {
        "Electric": (
            2.61256078e+00, 1.64893176e+00, -2.46157379e+01,
            -1.51435489e-04, 5.47367509e-05, -1.68636714e-07,
            2.66243819e-02, -1.00476886e-02, -8.61780567e-04,
            -3.88263994e-02, -9.43982773e+05, 75
        ),
        "Optic": (
            1.95373147e-02, 1.82443212e+00, -2.27043417e+01,
            -1.11344003e-04, 5.38144260e-05, -5.05238348e-07,
            1.77422533e-02, -8.98799498e-03, -7.89699823e-04,
            -8.22510930e-05, -6.67061244e+03, 7.21160077e+04,
            -3.89257415e+05, -7.63266515e+03, 4.48232642e+02,
            -8.31974349e+07, -8.76516107e+03, 1.15215840e-08,
            1.49999994e+01, 2.00267569e-01, 7.98282684e-01
        )
    }
}



# =====================================================================
# SECTION 8 — EXAMPLE SIMULATION
# =====================================================================
if __name__ == "__main__":
    """
    Example: simulate an LED aged for 3660 hours at constant 300 K
    and zero forward current (storage aging), then evaluate:

        • Radiant flux at (T = 25°C, I_F = 0.14 A)
        • Forward voltage at (T = 55°C, I_F = 0.14 A)
    """

    params = PARAMETER_SETS["0-1343h"]
    Electric_params = params["Electric"]
    Optic_params = params["Optic"]

    # Aging history: 0–5040 h in 10 h steps
    t_series = [i * 10 for i in range(504)]  # 0-3660h, resoltuion 10h.
    T_series = [358 for i in range(435)]  # temperature values in between in K
    T_series.extend([298 for i in range(68)])  # changing the temperature in time
    IF_series = [0.2 for i in range(435)]  # I_F values in between (A)
    IF_series.extend([0.2 for i in range(68)])  # changing the current in time

    phi = opticSimModelMultiExp(Electric_params, Optic_params,
                                55, 0.14, t_series, T_series, IF_series)

    VF = electricSimModelMultiExp(Electric_params,
                                  55, 0.14, t_series, T_series, IF_series)

    print("Aged radiant flux =", phi, "mW")
    print("Aged forward voltage =", VF, "V")
