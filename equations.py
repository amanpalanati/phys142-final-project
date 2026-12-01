import numpy as np

# Simulation parameters
E_MIN = 10
E_MAX = 200
COS_MIN = -1
COS_MAX = 1
N_EVENTS = 10000

# Physical constants
M_Z = 91.188
GAMMA_Z = 2.4414
ALPHA = 1 / 132.507
G_F = 1.16639e-5
SIN2_THETA_W = 0.222246
GEV2_TO_PB = 3.894e8

# Fermion coupling constants
Q_E = -1
V_E = V_MU = -0.5 + 2 * SIN2_THETA_W
A_E = A_MU = -0.5


# Equation 8: Differential cross section (pb/sr)
def differential_cross_section(E_CM, cos_theta):
    s = E_CM**2

    return GEV2_TO_PB * ALPHA**2 / (4 * s) * (
        A0(s) * (1 + cos_theta**2)
        + A1(s) * cos_theta
    )


# Equation 9: Coefficients
def A0(s):
    return (
        Q_E**2
        - 2 * Q_E * V_MU * V_E * chi1(s)
        + (A_MU**2 + V_MU**2) * (A_E**2 + V_E**2) * chi2(s)
    )

def A1(s):
    return (
        -4 * Q_E * A_MU * A_E * chi1(s)
        + 8 * A_MU * V_MU * A_E * V_E * chi2(s)
    )


# Equation 10: Chi functions
def chi1(s):
    numerator = KAPPA * s * (s - M_Z**2)
    denominator = (s - M_Z**2)**2 + GAMMA_Z**2 * M_Z**2

    return numerator / denominator

def chi2(s):
    numerator = KAPPA**2 * s**2
    denominator = (s - M_Z**2)**2 + GAMMA_Z**2 * M_Z**2

    return numerator / denominator


# Equation 10: Kappa
KAPPA = np.sqrt(2) * G_F * M_Z**2 / (4 * np.pi * ALPHA)


# Target event density (Problems A and B)
def f(E_CM, cos_theta):
    return 2 * np.pi * differential_cross_section(E_CM, cos_theta)


# Equation 11: Total cross section
def sigma(E_CM):
    s = E_CM**2

    return GEV2_TO_PB * 4 * np.pi * ALPHA**2 / (3 * s) * A0(s)


# Equation 11: Forward-backward asymmetry
def A_FB(E_CM):
    s = E_CM**2

    return 3 * A1(s) / (8 * A0(s))