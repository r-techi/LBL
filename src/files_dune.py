from config import *
import numpy as np
import jax.numpy as jnp
import pandas as pd
import uproot


def flux(filename): #Globes data
    data_flux=np.loadtxt(f"DUNE_TDR_data/anc/dune_flux/{filename}") #flux sans oscillation
    df_flux=pd.DataFrame({'E':data_flux[:,0],'flux_e':data_flux[:,1],'flux_mu':data_flux[:,2],'flux_tau':data_flux[:,3],'flux_ae':data_flux[:,4],'flux_amu':data_flux[:,5],'flux_atau':data_flux[:,6]})
    return df_flux

def flux_root(filename): #root data
    with uproot.open(f"DUNE_TDR_data/anc/dune_flux/{filename}.root") as fichier:
        hist_numu = fichier["numu_flux"]
        hist_numubar = fichier["numubar_flux"]
        hist_nue = fichier["nue_flux"]
        hist_nuebar = fichier["nuebar_flux"]
        hist_nutau = fichier["nutau_flux"]
        hist_nutaubar = fichier["nutaubar_flux"]

        valeurs_mu, bords = hist_numu.to_numpy()
        valeurs_mubar = hist_numubar.to_numpy()[0]
        valeurs_ebar = hist_nuebar.to_numpy()[0]
        valeurs_e = hist_nue.to_numpy()[0]
        valeurs_taubar = hist_nutaubar.to_numpy()[0]
        valeurs_tau = hist_nutau.to_numpy()[0]

        centres = 0.5 * (bords[:-1] + bords[1:])
        data_flux = jnp.column_stack((centres, valeurs_e,valeurs_mu,valeurs_tau,valeurs_ebar,valeurs_mubar,valeurs_taubar))
        df_flux=pd.DataFrame({'E':data_flux[:,0],'flux_e':data_flux[:,1],'flux_mu':data_flux[:,2],'flux_tau':data_flux[:,3],'flux_ae':data_flux[:,4],'flux_amu':data_flux[:,5],'flux_atau':data_flux[:,6]})
        np.savetxt("neutrino_flux_FD.txt",data_flux,header="Centre_Bin  nue numu nutau nuebar numubar nutaubar",fmt="%.6e")
        return bords,df_flux

def cross(filename):
    data_cross = np.loadtxt(f"DUNE_TDR_data/anc/dune_globes/xsec/{filename}")
    df_cross=pd.DataFrame({'log_E':10**data_cross[:,0],'esig_e':data_cross[:,1],'esig_mu':data_cross[:,2],'esig_tau':data_cross[:,3],'esig_ae':data_cross[:,4],'esig_amu':data_cross[:,5],'esig_atau':data_cross[:,6]})
    return df_cross

def smearing(filename):
    """
    Fonction qui permet de convertir la matrice de smearing en data frame
    """
    with open(f'DUNE_TDR_data/anc/dune_globes/smr/{filename}', 'r') as f:
        f.readline()
        f.readline()
        data_smearing=[]
        for index, line in enumerate (f.readlines()[:-1]): #on parcours les lignes 
            numero_bin=index
            line=line.replace('{','')
            line=line.replace('}','')
            line=line.replace(':','')
            line=line.replace(';','')
            line=line.split(',')
            
            valeurs = [float(v) for v in line[2:]] #on converti toutes les valeurs de la ligne en float et on stock dans une liste
            line_dict = {}
            for i, val in enumerate(valeurs):
                line_dict[f'bin_{i}'] = val #on creer une nouvelle colonne dans le dictionnaire et on stock la valeur associée
            data_smearing.append(line_dict)
        df_smearing = pd.DataFrame(data_smearing)
    return df_smearing

def eff_func(filename):
    with open(f'DUNE_TDR_data/anc/dune_globes/eff/{filename}', 'r') as f:
        eff = f.read()
        eff=eff.split('=')[1]
        eff=eff.replace('{','')
        eff=eff.replace('}','')
        eff=eff.split(',')
        eff=jnp.array([float(i) for i in eff])
    return eff


#----------------------------DATA-------------------
#Flux
df_flux_nu_FD=flux("flux_dune_neutrino_FD_globes.txt") #flux des neutrinos electronique au FD (mode FHC)
df_flux_antinu_FD=flux("flux_dune_antineutrino_FD_globes.txt") #flux des antineutrinos electronique au FD (mode RHC)
df_flux_nu_ND=flux("flux_dune_neutrino_ND_globes.txt") #flux des neutrinos electronique au ND
df_flux_antinu_ND=flux("flux_dune_antineutrino_ND_globes.txt") #flux des antineutrinos electronique au ND

#Cross section
df_cross_cc=cross("xsec_cc.dat") #Cross section between neutrino and argon Charge Current
df_cross_nc=cross("xsec_nc.dat") #Cross section between neutrino and argon Neutral Current

#Sectre avec réponse du détecteur
df_smearing_nue=smearing("app_nue_sig.txt")
df_smearing_antinue=smearing("app_nuebar_sig.txt")
df_smearing_numu=smearing("dis_numu_sig.txt")
df_smearing_antinumu=smearing("dis_numubar_sig.txt")

#efficacité
eff_nue=eff_func('post_app_FHC_nue_sig.txt')
eff_antinue=eff_func('post_app_RHC_nuebar_sig.txt')
eff_numu=eff_func('post_dis_FHC_numu_sig.txt')
eff_antinumu=eff_func('post_dis_RHC_numubar_sig.txt')