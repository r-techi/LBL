import jax.numpy as jnp
from config import *
from files_dune import *

#Spectra construction
def spectre_brut(flux_col, sigE_col, proba, df_flux, df_cross):
    f = jnp.interp(E_centers, df_flux.E.to_numpy(), df_flux[flux_col].to_numpy())
    s = jnp.interp(E_centers, df_cross.log_E.to_numpy(), df_cross[sigE_col].to_numpy())
    if jnp.isscalar(proba):
        p = proba 
    else:
        p=jnp.interp(E_centers, E_samples, proba)
    return fac_renorm * f * p * s * E_centers * dE

def spectre_reco(df_smearing,dN): 
    dN_reco = jnp.array(df_smearing)@dN #avec produit matriciel de jax.numpy
    return dN_reco#on fait un cut 

def spectre_final(dN,eff,df_smearing):
    dN_reco=spectre_reco(df_smearing,dN)
    dN_final=dN_reco*eff
    return dN_final
