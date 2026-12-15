#Code pour afficher les 6 spectres de neutrinos (4 muonique, electronique, anti muonique et antielectronique) dans le FD et 2 muonique et antimuonique dans le ND
#Remplacement de Numpy par Jax et correction de la matrice de smearing
#version 5 pour commenter le code et le simplifier au max avant de commencer à faire les données Asimov

#Imports:
import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt
import pandas as pd
import math as m
from jax import vmap as jvmap

from prob import *
from config import * #import de tous les paramètres
from spectra import *
from plots import *
from files_dune import *

cut=65 #8GeV
# cut=69 #10GeV

def main_sig(alpha,beta,df_flux,delta_CP,ordering,is_nu):
    eff=eff_func(f'post_app_FHC_nu{beta}_sig.txt')
    df_smearing=jnp.array(smearing(f"app_nu{beta}_sig.txt"))

    if ordering=='NO':
        prob=jvmap(lambda cp: prob_matter(PROB_COL[alpha],PROB_COL[beta],L_FD,jnp.array(df_flux.E),dm21,dm31,th12,th13,th23,cp,is_antineutrino=is_nu))(delta_CP) #NO
    if ordering=='IO':
        prob=jvmap(lambda cp: prob_matter(PROB_COL[alpha],PROB_COL[beta],L_FD,jnp.array(df_flux.E),dm21_IO,dm31_IO,th12_IO,th13_IO,th23_IO,cp,is_antineutrino=is_nu))(delta_CP) #IO
    
    dN=jvmap(lambda p: spectre_brut(FLUX_COL[alpha],SIG_COL[beta],p,df_flux,df_cross_cc))(prob)
    dN_final=jvmap(lambda d: spectre_final(d,eff,df_smearing[:,:cut]))(dN[:,:cut])
    return prob,dN,dN_final

#------------------Bruit de fond-------------------------------------------------
def bkg(alpha, beta, name,df_flux,df_cross,ordering,is_nu=False):
    eff_bkg=eff_func(f'post_app_FHC_{name}_bkg.txt')
    df_smearing_bkg=jnp.array(smearing(f"app_{name}_bkg.txt"))

    if ordering=='NO':
        prob=prob_matter(PROB_COL[alpha],PROB_COL[beta],L_FD,jnp.array(df_flux.E),dm21,dm31,th12,th13,th23,0,is_antineutrino=is_nu) #NO
    if ordering=='IO':
        prob=prob_matter(PROB_COL[alpha],PROB_COL[beta],L_FD,jnp.array(df_flux.E),dm21_IO,dm31_IO,th12_IO,th13_IO,th23_IO,0,is_antineutrino=is_nu) #IO
    
    if name=='NC':
        prob=1
    dN_bkg=spectre_brut(FLUX_COL[alpha], SIG_COL[beta],prob, df_flux, df_cross)
    dN_final_bkg=spectre_final(dN_bkg[:cut],eff_bkg,df_smearing_bkg[:,:cut])
    return dN_final_bkg

#-----------------------MAIN---------------------------
alpha='mu'
beta='e'
ord='NO'

bords,df_flux=flux_root("flux_dune_neutrino_FD") #fichier root
dE_flux=jnp.diff(jnp.array(bords))

prob,dN_nu,dN_final_nu=main_sig(alpha,beta,df_flux,delta_CP,ord,is_nu=False) #récupération du spectre principal
prob_bar,dN_bar,dN_final_bar=main_sig('mubar','ebar',df_flux,delta_CP,ord,is_nu=True) #récupération du spectre principal pour antineutrinos
dN=dN_nu+dN_bar
dN_final=dN_final_nu+dN_final_bar

beam_bkg=bkg('e','e','nue',df_flux,df_cross_cc,ord)+bkg('ebar','ebar','nuebar',df_flux,df_cross_cc,ord,is_nu=True)
nc_bkg=jnp.zeros(jnp.size(binsize_reco))
for fl in ['e', 'mu', 'tau','ebar','mubar','taubar']:
    nc_bkg += bkg(fl, fl, 'NC', df_flux,df_cross_nc,ord)
mu_bkg=bkg('mu','mu','numu',df_flux,df_cross_cc,ord)+bkg('e','mu','numu',df_flux,df_cross_cc,ord)+bkg('tau','mu','numu',df_flux,df_cross_cc,ord)+bkg('mubar','mubar','numubar',df_flux,df_cross_cc,ord)+bkg('ebar','mubar','numubar',df_flux,df_cross_cc,ord)+bkg('taubar','mubar','numubar',df_flux,df_cross_cc,ord)
dN_bkg=jnp.array((beam_bkg,nc_bkg,mu_bkg))

dN_bkg_total = jnp.sum(dN_bkg, axis=0)
dN_total=dN_final+dN_bkg_total

#------------Verification number of event [0.5,10]GeV-------------------------
# print('NO nue oscillated #event for deltaCP=-pi/2 :',jnp.sum(dN_final_nu[0][4:67]), 'vs 1395')
# print('NO nue oscillated #event for deltaCP=0 :',jnp.sum(dN_final_nu[1][4:67]), 'vs 1155')
# print('NO nuebar oscillated #event for deltaCP=-pi/2 :',jnp.sum(dN_final_bar[0][4:67]), 'vs 14')
# print('NO nuebar oscillated #event for deltaCP=0 :',jnp.sum(dN_final_bar[1][4:67]), 'vs 19')
# print('NO beam CC bkg #event for deltaCP=0 :',jnp.sum(beam_bkg[4:67]), 'vs 228')
# print('NO NC bkg #event for deltaCP=0 :',jnp.sum(nc_bkg[4:67]), 'vs 84')
# print('NO mu+mubar bkg #event for deltaCP=0 :',jnp.sum(mu_bkg[4:67]), 'vs 15')

# print('IO nue oscillated #event for deltaCP=-pi/2 :',jnp.sum(dN_final_nu[0][4:67]), 'vs 707')
# print('IO nue oscillated #event for deltaCP=0 :',jnp.sum(dN_final_nu[1][4:67]), 'vs 526')
# print('IO nuebar oscillated #event for deltaCP=-pi/2 :',jnp.sum(dN_final_bar[0][4:67]), 'vs 28')
# print('IO nuebar oscillated #event for deltaCP=0 :',jnp.sum(dN_final_bar[1][4:67]), 'vs 33')
# print('IO beam CC bkg #event for deltaCP=0 :',jnp.sum(beam_bkg[4:67]), 'vs 235')
# print('IO NC bkg #event for deltaCP=0 :',jnp.sum(nc_bkg[4:67]), 'vs 84')
# print('IO mu+mubar bkg #event for deltaCP=0 :',jnp.sum(mu_bkg[4:67]), 'vs 15')

#----------------Plots de vérification------------------
# plot_flux2(df_flux,FLUX_COL[alpha],bords)
# plot_cross(df_cross_cc,SIG_COL[beta])
# plot_prob(jnp.array(df_flux.E),prob,f'P({alpha} to {beta})')
# plot_spectrum(dN,0,dE_flux,jnp.array(df_flux.E),bords,fr'spectre brute $\nu_{beta}$')
# plot_smearing(smearing(f"app_nu{beta}_sig.txt"),r"$\nu_e$")
# plot_eff(eff_func(f'post_app_FHC_nu{beta}_sig.txt'))
# plot_spectrum(dN_final,0,dE_reco,E_centers_reco,E_borders_reco,fr'spectre final $\nu_{beta}$ sans bkg au FD')
# plot_spectrum(dN_total,dN_bkg,dE_reco,E_centers_reco,E_borders_reco,fr'spectre apparition $\nu_{beta}$ au FD',bkg=True)
# plot_bkg(dN_bkg)

#------------------------Fit chi2--------------------------
#chi2 pour delta_CP=-pi/2,0,+pi/2
new_delta_CP=jnp.linspace(-jnp.pi,jnp.pi,100)
chi0=jnp.zeros(jnp.size(new_delta_CP))
chipi2=jnp.zeros(jnp.size(new_delta_CP))
chinpi2=jnp.zeros(jnp.size(new_delta_CP))
dN_final_pred=main_sig(alpha,beta,df_flux,new_delta_CP,ord,is_nu=False)[2]+main_sig('mubar','ebar',df_flux,new_delta_CP,ord,is_nu=True)[2]
dN_total_pred=dN_final_pred+dN_bkg_total

chi0 = jvmap(lambda pred: chi2(dN_total[1], pred))(dN_total_pred)
chipi2 = jvmap(lambda pred: chi2(dN_total[2], pred))(dN_total_pred)
chinpi2 = jvmap(lambda pred: chi2(dN_total[0], pred))(dN_total_pred)

# plt.plot(new_delta_CP/jnp.pi,chipi2,label=r'$\delta_{CP}=\pi/2$')
# plt.plot(new_delta_CP/jnp.pi,chinpi2,label=r'$\delta_{CP}=-\pi/2$')
# plt.plot(new_delta_CP/jnp.pi,chi0,label=r'$\delta_{CP}=0$')
# plt.legend()
# plt.xlabel(r'$\delta_{CP}/ \pi$')
# plt.ylabel(r'$\chi^2$')
# plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
# plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
# plt.title('DUNE sensitivity Inverted ordering')
# plt.show()

#Test CP violation sensitivity
def chi2_scan(data, predictions):
    return jvmap(lambda pred: chi2(data, pred))(predictions)

# Les trois jeux de données (delta_CP vrai = -pi/2, 0, +pi/2)
data_sets = dN_total

chi2_values = jvmap(lambda data: chi2_scan(data, dN_total_pred))(data_sets)

# Minimum pour chaque valeur true de delta_CP
chi2_min = jnp.min(chi2_values, axis=1)

# Prédictions aux valeurs conservant CP
pred_0 = (
    main_sig(alpha, beta, df_flux, jnp.array([0.]), ordering=ord, is_nu=False)[2][0]
    + main_sig('mubar', 'ebar', df_flux, jnp.array([0.]), ordering=ord, is_nu=True)[2][0]
    + dN_bkg_total
)

pred_pi = (
    main_sig(alpha, beta, df_flux, jnp.array([jnp.pi]), ordering=ord, is_nu=False)[2][0]
    + main_sig('mubar', 'ebar', df_flux, jnp.array([jnp.pi]), ordering=ord, is_nu=True)[2][0]
    + dN_bkg_total
)

chi2_0 = jvmap(lambda data: chi2(data, pred_0))(data_sets)
chi2_pi = jvmap(lambda data: chi2(data, pred_pi))(data_sets)

# Delta chi2 CPV
delta_chi2_CPV = jnp.minimum(chi2_0, chi2_pi) - chi2_min
delta_CP_true = jnp.array(delta_CP/jnp.pi)

plt.plot(delta_CP_true, jnp.sqrt(delta_chi2_CPV),color='black',label='7 years of exposure')
plt.plot(delta_CP_true, 5*jnp.ones_like(delta_CP_true), 'k--', label='5 sigma')
plt.plot(delta_CP_true, 3*jnp.ones_like(delta_CP_true), 'k-.', label='3 sigma')
plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
plt.legend()
plt.xlabel(r'$\delta_{CP}/\pi$')
plt.ylabel(r'$\sigma=\sqrt{\Delta\chi^2_{CPV}}$')
plt.title('DUNE CP violation sensitivity Normal ordering')
plt.show()

#Test mass ordering sensitivity
def prediction(delta_CP, ordering):

    nu = main_sig(
        'mu', 'e', df_flux, delta_CP, is_nu=False, ordering=ordering
    )[2]

    nubar = main_sig(
        'mubar', 'ebar', df_flux, delta_CP, is_nu=True, ordering=ordering
    )[2]

    return nu + nubar + dN_bkg_total

# Prédictions NO et IO
pred_NO = prediction(new_delta_CP, 'NO')
pred_IO = prediction(new_delta_CP, 'IO')

# Chi2 pour chaque valeur de delta_CP
chi2_NO = jvmap(lambda data: chi2_scan(data, pred_NO))(dN_total)
chi2_IO = jvmap(lambda data: chi2_scan(data, pred_IO))(dN_total)

# Minimum de chi2 après ajustement de delta_CP
chi2_min_NO = jnp.min(chi2_NO, axis=1)
chi2_min_IO = jnp.min(chi2_IO, axis=1)

delta_ordering = chi2_min_IO - chi2_min_NO

plt.plot(delta_CP_true, jnp.sqrt(delta_ordering),color='black',label='7 years of exposure')
plt.plot(delta_CP_true, 5*jnp.ones_like(delta_CP_true), 'k--', label='5 sigma')
plt.plot(delta_CP_true, 3*jnp.ones_like(delta_CP_true), 'k-.', label='3 sigma')
plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
plt.legend()
plt.xlabel(r'$\delta_{CP}/\pi$')
plt.ylabel(r'$\sigma=\sqrt{\Delta\chi^2_{CPV}}$')
plt.title('DUNE CP violation sensitivity ordering')
plt.show()