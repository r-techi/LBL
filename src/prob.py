#Code Pablo Python pour le calcul de la probabilité (JAX version)

#imports
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator #Pour avoir les sous graduations

#--- constants for unit conversion ---
PHASE_SIN_COEFF = 1.267 # conventional coefficient used inside sin^2(1.267 * dm2 * L / E)
AMP_PHASE_COEFF = 2.0 * PHASE_SIN_COEFF # coefficient to use in amplitude exponent exp(-i * coeff * m^2 * L / E)

# --- PMNS matrix (PDG parameterization) ---
# Checked by Pablo against PDG
def pmns_matrix(theta12, theta13, theta23, delta_cp):
    c12, s12 = jnp.cos(theta12), jnp.sin(theta12)
    c13, s13 = jnp.cos(theta13), jnp.sin(theta13)
    c23, s23 = jnp.cos(theta23), jnp.sin(theta23)
    e_minus = jnp.exp(-1j * delta_cp)
    e_plus  = jnp.exp(+1j * delta_cp)
    U = jnp.zeros((3,3), dtype=complex)
    U=U.at[0,0].set(c12 * c13)
    U=U.at[0,1].set(s12 * c13)
    U=U.at[0,2].set(s13 * e_minus)
    U=U.at[1,0].set(-s12 * c23 - c12 * s23 * s13 * e_plus)
    U=U.at[1,1].set(c12 * c23 - s12 * s23 * s13 * e_plus)
    U=U.at[1,2].set( s23 * c13)
    U=U.at[2,0].set(s12 * s23 - c12 * c23 * s13 * e_plus)
    U=U.at[2,1].set(-c12 * s23 - s12 * c23 * s13 * e_plus)
    U=U.at[2,2].set(c23 * c13)
    return U

#--- Wolfenstein matter parameter a (eV^2) for constant density ---
def matter_a_ev2(rho_gcm3, Ye, E_GeV):
    # a ≈ 7.56e-5 * rho[g/cm^3] * Ye * E[GeV]  (in eV^2)
    return 1.517*1e-4 * rho_gcm3 * Ye * jnp.atleast_1d(E_GeV)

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
    E = jnp.atleast_1d(E_GeV).astype(float)
    # m^2 values in convention m1^2 = 0
    m2_vals = jnp.array([0.0, dm21, dm31], dtype=float) 
    # effective CP sign for antineutrinos
    delta_eff = -delta_cp if is_antineutrino else delta_cp
    U = pmns_matrix(theta12, theta13, theta23, delta_eff)
    # vacuum flavor-basis M^2
    M2_vac = U @ jnp.diag(m2_vals) @ U.conj().T
    a_vals = matter_a_ev2(rho_gcm3, Ye, E)
    sign = -1.0 if is_antineutrino else 1.0

    P = jnp.empty_like(E)
    for k, Ek in enumerate(E): #recoder de sorte à ne pas utiliser de boucle for
        # add matter term (only to ee entry) in mass-squared units
        M2_flavor = M2_vac + jnp.diag(jnp.array([sign * a_vals[k], 0.0, 0.0]))
        lam, Um = jnp.linalg.eigh(M2_flavor)   # lam matched to columns of Um
        # evolve each matter eigenstate (use AMP_PHASE_COEFF here)
        phases = jnp.exp(-1j * AMP_PHASE_COEFF * lam * L_km / Ek)
        # amplitude from alpha->beta
        A = jnp.sum(Um[beta, :] * jnp.conjugate(Um[alpha, :]) * phases)
        P=P.at[k].set(jnp.abs(A)**2)
    return P

# #test plot:
# E=jnp.linspace(0.5, 10, 200)
# P=prob_matter(1,0,1300,E,dm21, dm31, theta12, theta13, theta23, delta_cp[1])
# plt.plot(E,P)
# plt.xlabel("E (GeV)")
# plt.ylabel(r'$P_(\nu_{\mu}\rightarrow \nu_e)$')
# plt.title("Oscillation probability")
# plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
# plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
# plt.show()