#Code pour afficher les 6 spectres de neutrinos (4 muonique, electronique, anti muonique et antielectronique) dans le FD et 2 muonique et antimuonique dans le ND
#Remplacement de Numpy par Jax et correction de la matrice de smearing

#Imports:
import uproot
import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt
import mplhep 
import pandas as pd
import math as m
from matplotlib.ticker import AutoMinorLocator #Pour avoir les sous graduations
from prob import *


#-----------------------Energy binning-----------------------------
binsize_reco = jnp.array([0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 
0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125,
0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 
0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 
0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 
0.125, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])

emin=0.0
emax=110.0

binsize = jnp.array([0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 
0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125,
0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 
0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 
0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 
0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 10, 10, 10, 10, 10, 10, 10, 10, 10])


E_borders=jnp.concatenate([jnp.array([0]),jnp.cumsum(binsize)])
E_centers=0.5*(E_borders[:-1] + E_borders[1:]) 
dE= binsize

E_borders_reco=jnp.concatenate([jnp.array([0]),jnp.cumsum(binsize_reco)])
E_centers_reco=0.5*(E_borders_reco[:-1] + E_borders_reco[1:]) 
dE_reco= binsize_reco

#------------------------Parameters----------------------------
#Flux
POT=1.1e21 #en 1 an de faiseau
Na=6.0221e23#Avogadro number
M_Ar=39.948 #Mass molaire Argon en g/mol

#Proba oscillation
E=2.5 #GeV
E_samples = jnp.linspace(0.5, 10, 200) #en GeV
L_ND=574 #km
L_FD=1285 #km
th23=0.866
th13=0.15
th12=0.5903
dm31=2.451e-3 #eV^2 
dm21=7.39e-5
d31=1.267*dm31*L_FD/E_samples
d21=1.267*dm21*L_FD/E_samples
delta_CP=[-jnp.pi/2,0,jnp.pi/2]
rho=2.848 #g/cm3 avec 2% d'incertitudes relative #effet de la matière
a=rho/(3500*3) #=Gf*Ne/jnp.sqrt(2) et a est en km-1.g-1.cm-3 

#Spectre
fac_renorm=1e-4*1e-38*POT*Na*40*(2e10+2*3e10+3*4e10+2*4e10)*0.5/M_Ar #7/2 years

#-------------------------Functions-----------------------------
def lissage(signal_brut,L): #fonction de moyenne glissante 
    signal_brut=signal_brut.to_numpy()
    res = jnp.copy(signal_brut) # duplication des valeurs
    for i in range (1,len(signal_brut)-1): # toutes les valeurs sauf la première et la dernière
        L_g = min(i,L) # nombre de valeurs disponibles à gauche
        L_d = min(len(signal_brut)-i-1,L) # nombre de valeurs disponibles à droite
        Li=min(L_g,L_d)
        res=res.at[i].set(jnp.sum(signal_brut[i-Li:i+Li+1])/(2*Li+1))
    return res

def flux(filename):
    data_flux=np.loadtxt(f"DUNE_TDR_data/anc/dune_flux/{filename}") #flux sans oscillation
    df_flux=pd.DataFrame({'E':data_flux[:,0],'flux_e':data_flux[:,1],'flux_mu':data_flux[:,2],'flux_tau':data_flux[:,3],'flux_ae':data_flux[:,4],'flux_amu':data_flux[:,5],'flux_atau':data_flux[:,6]})
    return df_flux

def cross(filename):
    data_cross = np.loadtxt(f"DUNE_TDR_data/anc/dune_globes/xsec/{filename}")
    df_cross=pd.DataFrame({'log_E':data_cross[:,0],'esig_e':data_cross[:,1],'esig_mu':data_cross[:,2],'esig_tau':data_cross[:,3],'esig_ae':data_cross[:,4],'esig_amu':data_cross[:,5],'esig_atau':data_cross[:,6]})
    y=lissage(df_cross.esig_e,10) #moyenne glissante 
    return df_cross,y

def sinc(x):
    return jnp.sinc(x/jnp.pi)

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

def spectre_brut(flux_col, sigE_col, proba, df_flux, df_cross):
    f = jnp.interp(E_centers, df_flux.E.to_numpy(), df_flux[flux_col].to_numpy())
    s = jnp.interp(E_centers, df_cross.log_E.to_numpy(), df_cross[sigE_col].to_numpy())
    if jnp.isscalar(proba):
        p = proba 
    else:
        p=jnp.interp(E_centers, E_samples, proba)
    return fac_renorm * f * p * s * E_centers * dE


def spectre_reco(df_smearing,dN): 
    dN_reco = df_smearing@dN #avec produit matriciel de jax.numpy
    return dN_reco#on fait un cut 

def spectre_final(dN,eff,df_smearing):
    nbr_bin=jnp.shape(df_smearing)[0]
    dN_reco=spectre_reco(df_smearing,dN)
    dN_final=dN_reco*eff
    return dN_final

def eff_func(filename):
    with open(f'DUNE_TDR_data/anc/dune_globes/eff/{filename}', 'r') as f:
        eff = f.read()
        eff=eff.split('=')[1]
        eff=eff.replace('{','')
        eff=eff.replace('}','')
        eff=eff.split(',')
        eff=jnp.array([float(i) for i in eff])
    return eff

#Proba calculé avec le code python prob.py (aide de Pablo)
def P_mue(CP):   
    return prob_matter(1, 0, L_FD, E_samples, dm21, dm31, th12, th13, th23, CP)

def P_muebar(CP):   
    return prob_matter(1, 0, L_FD, E_samples, dm21, dm31, th12, th13, th23, CP,is_antineutrino=True)

def P_mumu(CP):  
    return prob_matter(1, 1, L_FD, E_samples, dm21, dm31, th12, th13, th23, CP) 

def P_emu(CP):  
    return prob_matter(0, 1, L_FD, E_samples, dm21, dm31, th12, th13, th23, CP)

def P_taumu(CP):  
    return prob_matter(2, 1, L_FD, E_samples, dm21, dm31, th12, th13, th23, CP) 

def P_emubar(CP):  
    return prob_matter(0, 1, L_FD, E_samples, dm21, dm31, th12, th13, th23, CP,is_antineutrino=True)

def P_taumubar(CP):  
    return prob_matter(2, 1, L_FD, E_samples, dm21, dm31, th12, th13, th23, CP,is_antineutrino=True)

def P_ee(CP):  
    return prob_matter(0, 0, L_FD, E_samples, dm21, dm31, th12, th13, th23, CP) 

def P_eebar(CP):  
    return prob_matter(0, 0, L_FD, E_samples, dm21, dm31, th12, th13, th23, CP,is_antineutrino=True) 

def P_mumubar(CP):  
    return prob_matter(1, 1, L_FD, E_samples, dm21, dm31, th12, th13, th23, CP,is_antineutrino=True) 

def P_mutau(CP): 
    return prob_matter(1, 2, L_FD, E_samples, dm21, dm31, th12, th13, th23, CP)  

def P_etau(CP): 
    return prob_matter(0, 2, L_FD, E_samples, dm21, dm31, th12, th13, th23, CP)  

def P_etaubar(CP): 
    return prob_matter(0, 2, L_FD, E_samples, dm21, dm31, th12, th13, th23, CP,is_antineutrino=True)  

def P_tautau(CP): 
    return prob_matter(2, 2, L_FD, E_samples, dm21, dm31, th12, th13, th23, CP)  

def P_tautaubar(CP): 
    return prob_matter(2, 2, L_FD, E_samples, dm21, dm31, th12, th13, th23, CP,is_antineutrino=True)  

def P_mutaubar(CP): 
    return prob_matter(1, 2, L_FD, E_samples, dm21, dm31, th12, th13, th23, CP,is_antineutrino=True)  

P_aucune = 1.0 # beam νe et NC : approximation (utile pour background)

#----------------------------DATA-------------------
#Flux
df_flux_nu_FD=flux("flux_dune_neutrino_FD_globes.txt") #flux des neutrinos electronique au FD
df_flux_antinu_FD=flux("flux_dune_antineutrino_FD_globes.txt") #flux des antineutrinos electronique au FD
df_flux_nu_ND=flux("flux_dune_neutrino_ND_globes.txt") #flux des neutrinos electronique au ND
df_flux_antinu_ND=flux("flux_dune_antineutrino_ND_globes.txt") #flux des antineutrinos electronique au ND

#Cross section
df_cross_cc,y_cc=cross("xsec_cc.dat") #Cross section between neutrino and argon Charge Current
df_cross_cc.log_E=10**df_cross_cc.log_E #conversion en échelle linéaire
df_cross_nc,y_nc=cross("xsec_nc.dat") #Cross section between neutrino and argon Neutral Current
df_cross_nc.log_E=10**df_cross_nc.log_E #conversion en échelle linéaire

#Sectre avec réponse du détecteur
df_smearing_nue=smearing("app_nue_sig.txt")
df_smearing_antinue=smearing("app_nuebar_sig.txt")
# df_smearing_numu=smearing("dis_numu_sig.txt")
# df_smearing_antinumu=smearing("dis_numubar_sig.txt")

#efficacité
eff_nue=eff_func('post_app_FHC_nue_sig.txt')
eff_antinue=eff_func('post_app_RHC_nuebar_sig.txt')
eff_numu=eff_func('post_dis_FHC_numu_sig.txt')
eff_antinumu=eff_func('post_dis_RHC_numubar_sig.txt')

FLUX_COL = {'e':'flux_e', 'mu':'flux_mu', 'tau':'flux_tau','ebar':'flux_ae', 'mubar':'flux_amu', 'taubar':'flux_atau'}
SIG_COL  = {'e':'esig_e', 'mu':'esig_mu', 'tau':'esig_tau','ebar':'esig_ae', 'mubar':'esig_amu', 'taubar':'esig_atau'}

#-------------------CHOIX SPECTRE PRINCIPAL(à changer)---------------------
#Spectre app nue au FD
df_flux=df_flux_nu_FD
df_cross,y=df_cross_cc,y_cc
eff=eff_nue
df_smearing=df_smearing_nue
Prob=[P_mue(CP) for CP in delta_CP]
flux_col=FLUX_COL['mu']
sigE_col=SIG_COL['e']

# #Spectre app nuebar au FD
# df_flux=df_flux_antinu_FD
# df_cross,y=df_cross_cc,y_cc
# eff=eff_antinue
# df_smearing=df_smearing_antinue
# Prob=[P_muebar(CP) for CP in delta_CP]
# flux_col=FLUX_COL['mubar']
# sigE_col=SIG_COL['ebar']

# #Spectre dis numu au FD
# df_flux=df_flux_nu_FD
# df_cross,y=df_cross_cc,y_cc
# eff=eff_numu
# df_smearing=df_smearing_numu
# Prob=[P_mumu(CP) for CP in delta_CP]
# flux_col=FLUX_COL['mu']
# sigE_col=SIG_COL['mu']

# #Spectre dis numubar au FD
# df_flux=df_flux_antinu_FD
# df_cross,y=df_cross_cc,y_cc
# eff=eff_antinumu
# df_smearing=df_smearing_antinumu
# Prob=[P_mumubar(CP) for CP in delta_CP]
# flux_col=FLUX_COL['mubar']
# sigE_col=SIG_COL['mubar']

# #Spectre dis numu au ND
# df_flux=df_flux_nu_ND
# df_cross,y=df_cross_cc,y_cc
# eff=eff_numu
# df_smearing=df_smearing_numu
# Prob=P_aucune*jnp.ones(3)
# flux_col=FLUX_COL['mu']
# sigE_col=SIG_COL['mu']

# #Spectre dis numubar au ND
# df_flux=df_flux_antinu_ND
# df_cross,y=df_cross_cc,y_cc
# eff=eff_antinumu
# df_smearing=df_smearing_antinumu
# Prob=P_aucune*jnp.ones(3)
# flux_col=FLUX_COL['mubar']
# sigE_col=SIG_COL['mubar']

#------------------Implementation-----------------------------------------------
dN,dN_reco,dN_final=[],[],[]
for i in range(3):
    dN_val= spectre_brut(flux_col, sigE_col, Prob[i], df_flux, df_cross)
    dN.append(dN_val)
    dN_reco_val=spectre_reco(df_smearing,dN_val)
    dN_reco.append(dN_reco_val)
    dN_final_val=spectre_final(dN_val,eff,df_smearing)
    dN_final.append(dN_final_val)

dN_final=jnp.array(dN_final)


#------------------Bruit de fond-------------------------------------------------
#bruit de fond du faisceau en nue et nuebar
eff_bkg_nue=eff_func('post_app_FHC_nue_bkg.txt')
df_smearing_bkg_nue=smearing("app_nue_bkg.txt")
dN_bkg_nue=spectre_brut(FLUX_COL['e'], SIG_COL['e'], P_ee(0), df_flux_nu_FD, df_cross_cc)
dN_bkg_nue_reco=spectre_reco(df_smearing_bkg_nue,dN_bkg_nue)
dN_final_bkg_nue=spectre_final(dN_bkg_nue,eff_bkg_nue,df_smearing_bkg_nue)

eff_bkg_nuebar=eff_func('post_app_FHC_nuebar_bkg.txt')
df_smearing_bkg_nuebar=smearing("app_nuebar_bkg.txt")
dN_bkg_nuebar=spectre_brut(FLUX_COL['ebar'], SIG_COL['ebar'], P_eebar(0), df_flux_nu_FD, df_cross_cc)
dN_bkg_nuebar_reco=spectre_reco(df_smearing_bkg_nuebar,dN_bkg_nuebar)
dN_final_bkg_nuebar=spectre_final(dN_bkg_nuebar,eff_bkg_nuebar,df_smearing_bkg_nuebar)

dN_final_bkg_beam=dN_final_bkg_nuebar+dN_final_bkg_nue

#bruit de fond du neutral current
eff_bkg_NC=eff_func('post_app_FHC_NC_bkg.txt')
df_smearing_bkg_NC=smearing("app_NC_bkg.txt")
dN_bkg_NC=jnp.zeros(jnp.size(binsize))
for fl in ['e', 'mu', 'tau','ebar','mubar','taubar']:
    dN_bkg_NC += spectre_brut(FLUX_COL[fl], SIG_COL[fl], P_aucune,  df_flux_nu_FD, df_cross_nc)

dN_final_bkg_NC=spectre_final(dN_bkg_NC,eff_bkg_NC,df_smearing_bkg_NC)

#bruit de fond du numu
eff_bkg_numu=eff_func('post_app_FHC_numu_bkg.txt')
df_smearing_bkg_numu=smearing("app_numu_bkg.txt")
dN_bkg_numu = spectre_brut(FLUX_COL['mu'], SIG_COL['mu'], P_mumu(0), df_flux_nu_FD, df_cross_cc)+spectre_brut(FLUX_COL['e'], SIG_COL['mu'], P_emu(0), df_flux_nu_FD, df_cross_cc)+spectre_brut(FLUX_COL['tau'], SIG_COL['mu'], P_taumu(0), df_flux_nu_FD, df_cross_cc)
dN_final_bkg_numu=spectre_final(dN_bkg_numu,eff_bkg_numu,df_smearing_bkg_numu)

eff_bkg_numubar=eff_func('post_app_FHC_numubar_bkg.txt')
df_smearing_bkg_numubar=smearing("app_numubar_bkg.txt")
dN_bkg_numubar=spectre_brut(FLUX_COL['mubar'], SIG_COL['mubar'], P_mumubar(0), df_flux_nu_FD, df_cross_cc)+spectre_brut(FLUX_COL['ebar'], SIG_COL['mubar'], P_emubar(0), df_flux_nu_FD, df_cross_cc)+spectre_brut(FLUX_COL['taubar'], SIG_COL['mubar'], P_taumubar(0), df_flux_nu_FD, df_cross_cc)
dN_final_bkg_numubar=spectre_final(dN_bkg_numubar,eff_bkg_numubar,df_smearing_bkg_numubar)

#bruit de fond du nutau
eff_bkg_nutau=eff_func('post_app_FHC_nutau_bkg.txt')
df_smearing_bkg_nutau=smearing("app_nutau_bkg.txt")
dN_bkg_nutau = spectre_brut(FLUX_COL['mu'], SIG_COL['tau'], P_mutau(0), df_flux_nu_FD, df_cross_cc)+spectre_brut(FLUX_COL['tau'], SIG_COL['tau'], P_tautau(0), df_flux_nu_FD, df_cross_cc)+spectre_brut(FLUX_COL['e'], SIG_COL['tau'], P_etau(0), df_flux_nu_FD, df_cross_cc)
dN_final_bkg_nutau=spectre_final(dN_bkg_nutau,eff_bkg_nutau,df_smearing_bkg_nutau)

eff_bkg_nutaubar=eff_func('post_app_FHC_nutaubar_bkg.txt')
df_smearing_bkg_nutaubar=smearing("app_nutaubar_bkg.txt")
dN_bkg_nutaubar=spectre_brut(FLUX_COL['mubar'], SIG_COL['taubar'], P_mutaubar(0), df_flux_nu_FD, df_cross_cc)+spectre_brut(FLUX_COL['taubar'], SIG_COL['taubar'], P_tautaubar(0), df_flux_nu_FD, df_cross_cc)+spectre_brut(FLUX_COL['ebar'], SIG_COL['taubar'], P_etaubar(0), df_flux_nu_FD, df_cross_cc)
dN_final_bkg_nutaubar=spectre_final(dN_bkg_nutaubar,eff_bkg_nutaubar,df_smearing_bkg_nutaubar)

dN_bkg=dN_final_bkg_beam+dN_final_bkg_NC+dN_final_bkg_numu+dN_final_bkg_numubar+dN_final_bkg_nutaubar+dN_final_bkg_nutau

for i in range(3):
    dN_final=dN_final.at[i].add(dN_bkg)


#-------------------PLOTS-----------------------
def plot():
    #Flux FD
    plt.plot(df_flux.E,df_flux[flux_col]*POT,label=r'$\nu_{\mu}$ FHC')
    plt.xlim([0,10])
    plt.ylabel(r'$\Phi (\nu/m^2/GeV 1.1\times 10^{21} POT)$') #POT=Proton On Target
    plt.xlabel('E(GeV)')
    plt.title("Unoscillated flux")
    plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
    plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
    plt.show()

    #Cross section 
    #plt.plot(df_cross.log_E,y)
    plt.plot(df_cross.log_E,df_cross[sigE_col])
    plt.xlim([0,8])
    plt.ylabel(r'$\sigma_{\nu_e} /\ 10^{-38} E(cm^2/GeV/nucleons)$')
    plt.xlabel('E(GeV)')
    plt.title("Charged current electronic neutrino interaction cross section")
    plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
    plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
    plt.show()

    # Probabilité d'oscillation 
    plt.plot(E_samples,Prob[0],label=r'$\delta_{CP}=-\pi/2$')
    plt.plot(E_samples,Prob[1],label=r'$\delta_{CP}=0$')
    plt.plot(E_samples,Prob[2],label=r'$\delta_{CP}=\pi/2$')
    plt.xlim([5e-1,8])
    plt.xlabel("E(GeV)")
    plt.ylabel(r'$P_(\bar{\nu_{\mu}}\rightarrow \bar{\nu_{\mu}})$')
    plt.title("Probabilité d'oscillation au FD")
    plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
    plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
    plt.legend()
    plt.show()

    #Spectre sans traitement (sans réponse détecteur + sans efficacité)
    plt.stairs(0.25*dN[0]/dE, edges=E_borders,label=r'$\delta_{CP}=-\pi/2$')
    plt.stairs(0.25*dN[1]/dE, edges=E_borders,label=r'$\delta_{CP}=0$')
    plt.stairs(0.25*dN[2]/dE, edges=E_borders,label=r'$\delta_{CP}=\pi/2$')
    plt.ylabel('event per 0.25 GeV')
    plt.xlabel('E(GeV)')
    plt.xlim([0,8])
    plt.title(r"$\nu_e$  spectrum during 3.5 years")
    plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
    plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
    plt.legend()
    plt.show()

    #Plot Smearing matrix
    shape=jnp.shape(df_smearing)
    im=plt.imshow(df_smearing,vmin=0,vmax=1,origin='lower',extent=[0, shape[0], 0, shape[1]],cmap="viridis")
    plt.ylabel("E true (bin) ")
    plt.xlabel("E reco (bin)")
    plt.colorbar(label="P(E_rec | E_true)")
    plt.title(r'smearing matrix for $\nu_e$')
    plt.show()

    S = df_smearing  # (nbr_bin_reco, nbr_bin_true)

    X, Y = jnp.meshgrid(E_borders_reco, E_borders)     # grilles de FRONTIÈRES (n+1)×(n+1)

    plt.pcolormesh(X, Y, S.T, vmin=0, vmax=1, cmap='viridis')
    plt.ylabel('E true (GeV)')
    plt.xlabel('E reco (GeV)')
    plt.colorbar(label='P(E_rec | E_true)')
    plt.title(r'Smearing matrix for $\nu_e$')
    plt.xlim(0, 8); plt.ylim(0, 8)
    plt.show()

    plt.stairs(0.25*dN_reco[0]/dE_reco, edges=E_borders_reco,label=r'$\delta_{CP}=-\pi/2$')
    plt.stairs(0.25*dN_reco[1]/dE_reco, edges=E_borders_reco,label=r'$\delta_{CP}=0$')
    plt.stairs(0.25*dN_reco[2]/dE_reco, edges=E_borders_reco,label=r'$\delta_{CP}=\pi/2$')
    plt.ylabel('event per 0.25 GeV')
    plt.xlabel('E(GeV)')
    plt.xlim([0,8])
    plt.title(r"$\nu_e$  spectrum smeared during 3.5 years")
    plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
    plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
    plt.legend()
    plt.show()

    #Efficacité
    plt.stairs(eff,edges=E_borders_reco)
    plt.ylabel(r'$\epsilon$')
    plt.xlabel('E(GeV)')
    plt.xlim([0,10])
    plt.title("efficiency")
    plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
    plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
    plt.show()

    #final plot
    beam = 0.25*dN_final_bkg_beam/dE_reco
    NC = 0.25*dN_final_bkg_NC/dE_reco
    numu = 0.25*(dN_final_bkg_numu+dN_final_bkg_numubar)/dE_reco
    nutau = 0.25*(dN_final_bkg_nutau+dN_final_bkg_nutaubar)/dE_reco
    plt.stairs(0.25*dN_final[0]/dE_reco, edges=E_borders_reco,label=r'$\delta_{CP}=-\pi/2$',color='black',linestyle='dashed')
    plt.stairs(0.25*dN_final[1]/dE_reco, edges=E_borders_reco,label=r'$\delta_{CP}=0$',color='black',linestyle='solid')
    plt.stairs(0.25*dN_final[2]/dE_reco, edges=E_borders_reco,label=r'$\delta_{CP}=\pi/2$',color='black',linestyle='dotted')
    plt.stairs(beam,edges=E_borders_reco, baseline=0, fill=True, label='Beam', color='blue')
    plt.stairs(beam+NC, edges=E_borders_reco, baseline=beam,fill=True, label='NC',color='lime')
    plt.stairs(beam+NC+numu,edges=E_borders_reco, baseline=beam+NC,fill=True, label=r'$\nu_\mu$',color='magenta')
    plt.stairs(beam+NC+numu+nutau, edges=E_borders_reco,baseline=beam+NC+numu, fill=True, label=r'$\nu_\tau$',color='cyan')
    plt.ylabel('event per 0.25 GeV')
    plt.xlabel('E(GeV)')
    plt.xlim([0,8])
    plt.legend()
    plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
    plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
    plt.show()


#spectre backgrounds
def plot_bkg():
    plt.stairs(0.25*dN_final_bkg_beam/dE_reco, edges=E_borders_reco,label='bkg beam')
    plt.stairs(0.25*dN_final_bkg_NC/dE_reco, edges=E_borders_reco,label='bkg NC')
    plt.stairs(0.25*(dN_final_bkg_numu+dN_final_bkg_numubar)/dE_reco, edges=E_borders_reco,label=r'bkg $\nu_{\mu}$')
    plt.stairs(0.25*(dN_final_bkg_nutau+dN_final_bkg_nutaubar)/dE_reco, edges=E_borders_reco,label=r'bkg $\nu_{\tau}$')
    plt.ylabel('event per 0.25 GeV')
    plt.xlabel('E(GeV)')
    plt.xlim([0,8])
    plt.legend()
    plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
    plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
    plt.show()

plot()
plot_bkg()