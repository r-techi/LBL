#Code Pablo Python pour le calcul de la probabilité

#imports
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator #Pour avoir les sous graduations

#--- constants for unit conversion ---
PHASE_SIN_COEFF = 1.267 # conventional coefficient used inside sin^2(1.267 * dm2 * L / E)
AMP_PHASE_COEFF = 2.0 * PHASE_SIN_COEFF # coefficient to use in amplitude exponent exp(-i * coeff * m^2 * L / E)

# --- Matter profile ---
rho = 2.848   # g/cm^3 ---> A vérifier quelle valeur dans le papier de DUNE
Ye  = 0.5    # electron fraction
dm21=7.39e-5 #eV^2
dm31=2.451e-3 #eV^2 
theta12=0.5903
theta13=0.15 
theta23= 0.866
delta_cp=[-np.pi/2,0,np.pi/2]

# --- PMNS matrix (PDG parameterization) ---
# Checked by Pablo against PDG
def pmns_matrix(theta12, theta13, theta23, delta_cp):
    c12, s12 = np.cos(theta12), np.sin(theta12)
    c13, s13 = np.cos(theta13), np.sin(theta13)
    c23, s23 = np.cos(theta23), np.sin(theta23)
    e_minus = np.exp(-1j * delta_cp)
    e_plus  = np.exp(+1j * delta_cp)
    U = np.zeros((3,3), dtype=complex)
    U[0,0] = c12 * c13
    U[0,1] = s12 * c13
    U[0,2] = s13 * e_minus
    U[1,0] = -s12 * c23 - c12 * s23 * s13 * e_plus
    U[1,1] =  c12 * c23 - s12 * s23 * s13 * e_plus
    U[1,2] =  s23 * c13
    U[2,0] =  s12 * s23 - c12 * c23 * s13 * e_plus
    U[2,1] = -c12 * s23 - s12 * c23 * s13 * e_plus
    U[2,2] =  c23 * c13
    return U

#--- Wolfenstein matter parameter a (eV^2) for constant density ---
def matter_a_ev2(rho_gcm3, Ye, E_GeV):
    # a ≈ 7.56e-5 * rho[g/cm^3] * Ye * E[GeV]  (in eV^2)
    return 1.517*1e-4 * rho_gcm3 * Ye * np.atleast_1d(E_GeV)

# --- Exact constant-density propagation by diagonalizing flavor M^2 (corrected phase) ---
def prob_matter(alpha, beta, L_km, E_GeV,
                dm21, dm31, theta12, theta13, theta23, delta_cp,
                rho_gcm3=2.848, Ye=0.5, is_antineutrino=False):
    """
    Compute P(nu_alpha -> nu_beta) in constant-density matter by diagonalizing
    the flavor-basis mass-squared matrix and evolving eigenstates.
    alpha,beta: 0=e, 1=mu, 2=tau
    NOTE: uses the correct amplitude-phase coefficient (AMP_PHASE_COEFF).
    """
    E = np.atleast_1d(E_GeV).astype(float)
    # m^2 values in convention m1^2 = 0
    m2_vals = np.array([0.0, dm21, dm31], dtype=float) 
    # effective CP sign for antineutrinos
    delta_eff = -delta_cp if is_antineutrino else delta_cp
    U = pmns_matrix(theta12, theta13, theta23, delta_eff)
    # vacuum flavor-basis M^2
    M2_vac = U @ np.diag(m2_vals) @ U.conj().T
    a_vals = matter_a_ev2(rho_gcm3, Ye, E)
    sign = -1.0 if is_antineutrino else 1.0

    P = np.empty_like(E)
    for k, Ek in enumerate(E):
        # add matter term (only to ee entry) in mass-squared units
        M2_flavor = M2_vac + np.diag([sign * a_vals[k], 0.0, 0.0])
        lam, Um = np.linalg.eigh(M2_flavor)   # lam matched to columns of Um
        # evolve each matter eigenstate (use AMP_PHASE_COEFF here)
        phases = np.exp(-1j * AMP_PHASE_COEFF * lam * L_km / Ek)
        # amplitude from alpha->beta
        A = np.sum(Um[beta, :] * np.conjugate(Um[alpha, :]) * phases)
        P[k] = np.abs(A)**2
    return P


#test plot:
E=np.linspace(0.5, 10, 200)
P=prob_matter(1,0,1300,E,dm21, dm31, theta12, theta13, theta23, delta_cp[1])
plt.plot(E,P)
plt.xlabel("E (GeV)")
plt.ylabel(r'$P_(\nu_{\mu}\rightarrow \nu_e)$')
plt.title("Oscillation probability")
plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
plt.show()