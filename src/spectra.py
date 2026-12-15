import jax.numpy as jnp
from config import *
from files_dune import *

#Spectra construction
def spectre_brut(flux_col, sigE_col, proba, df_flux, df_cross):
    s = jnp.interp(df_flux.E.to_numpy(), df_cross.log_E.to_numpy(), df_cross[sigE_col].to_numpy())
    return fac_renorm * jnp.array(df_flux[flux_col]) * proba * s * df_flux.E.to_numpy() 

def spectre_reco(df_smearing,dN): 
    dN_reco = jnp.array(df_smearing)@dN #on fait un cut de 0 à 8 GeV
    return dN_reco 

def spectre_final(dN,eff,df_smearing):
    dN_reco=spectre_reco(df_smearing,dN)
    dN_final=dN_reco*eff
    return dN_final

def chi2(data, pred):
    terme_log = jnp.where(data > 0, data * jnp.log(data / pred), 0.0)
    return 2.0 * jnp.sum(pred - data + terme_log)