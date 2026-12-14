#Code pour afficher les 6 spectres de neutrinos (4 muonique, electronique, anti muonique et antielectronique) dans le FD et 2 muonique et antimuonique dans le ND

#Imports:
import uproot
import numpy as np
import matplotlib.pyplot as plt
import mplhep 
import pandas as pd
from matplotlib.ticker import AutoMinorLocator #Pour avoir les sous graduations
from src.prob import *


#-----------------------Energy binning-----------------------------
binsize = [0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 
0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125,
0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 
0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 
0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 
0.125, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]
emin=0.0
emax=110.0

E_borders=np.concatenate([[0],np.cumsum(binsize)])
E_centers=0.5*(E_borders[:-1] + E_borders[1:]) 
dE= np.array(binsize)

#------------------------Parameters----------------------------
#Flux
POT=1.1e21 #en 1 an de faiseau
Na=6.0221e23#Avogadro number
M_Ar=39.948 #Mass molaire Argon en g/mol

#Proba oscillation
E=2.5 #GeV
E_samples = np.linspace(0.5, 10, 200) #en GeV
L_ND=0.574 #km
L_FD=1285 #km
th23=0.866
th13=0.15
th12=0.5903
dm31=2.451e-3 #eV^2 
dm21=7.39e-5
d31=1.267*dm31*L_FD/E_samples
d21=1.267*dm21*L_FD/E_samples
delta_CP=[-np.pi/2,0,np.pi/2]
rho=2.848 #g/cm3 avec 2% d'incertitudes relative #effet de la matière
a=rho/(3500*3) #=Gf*Ne/np.sqrt(2) et a est en km-1.g-1.cm-3 

#Spectre
fac_renorm=1e-4*1e-38*POT*Na*40*(2e10+2*3e10+3*4e10+2*4e10)*0.5/M_Ar #7/2 years
 
#-------------------------Functions-----------------------------
def lissage(signal_brut,L): #fonction de moyenne glissante 
    res = np.copy(signal_brut) # duplication des valeurs
    for i in range (1,len(signal_brut)-1): # toutes les valeurs sauf la première et la dernière
        L_g = min(i,L) # nombre de valeurs disponibles à gauche
        L_d = min(len(signal_brut)-i-1,L) # nombre de valeurs disponibles à droite
        Li=min(L_g,L_d)
        res[i]=np.sum(signal_brut[i-Li:i+Li+1])/(2*Li+1)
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
    return np.sinc(x/np.pi)

def interpo(E_interpo,df_flux,df_cross,Prob): #attention implémenter en brut
    flux_interpo=np.interp(E_interpo,df_flux.E,df_flux.flux_mu)
    sigma_interpo=np.interp(E_interpo,df_cross.log_E,df_cross.esig_e)
    Prob_interpo=np.interp(E_interpo,E_samples,Prob)
    return flux_interpo,sigma_interpo,Prob_interpo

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
            
            valeurs = [float(v) for v in line[2:]] #on converti toute les valeurs de la ligne en float et on stock dans une liste
            line_dict = {'id': index}
            for i, val in enumerate(valeurs):
                line_dict[f'bin_{i}'] = val #on creer une nouvelle colonne dans le dictionnaire et on stock la valeur associée
            data_smearing.append(line_dict)
        df_smearing = pd.DataFrame(data_smearing)
    return df_smearing

def spectre_reco(nbr_bin,df_smearing,dN):
    dN_reco = np.zeros(nbr_bin)

    for j in range (nbr_bin): #bin energies vraies
        test_norm=0
        for i in range(nbr_bin): #bin energie reconstruite
            dN_reco[i]=dN_reco[i]+dN[j]*df_smearing[f'bin_{j}'][i]
            test_norm=test_norm+df_smearing[f'bin_{j}'][i]
        #print(test_norm) #vérification que la somme des colonne =1 
    return dN_reco

def eff_func(filename):
    with open(f'DUNE_TDR_data/anc/dune_globes/eff/{filename}', 'r') as f:
        eff = f.read()
        eff=eff.split('=')[1]
        eff=eff.replace('{','')
        eff=eff.replace('}','')
        eff=eff.split(',')
        eff=[float(i) for i in eff]
    return eff

# #Flux analysis
# with uproot.open("DUNE_TDR_data/anc/dune_flux/flux_dune_neutrino_FD.root") as file:
#     #print(file.classnames()) #On regarde le contenu du fichier 
#     nue_flux=file["nue_fluxosc"] #FLux oscillé de nu au FD
#     #print(nue_flux.all_members) #on affiche les donnée de l'histogramme du flux du neutrino muonique

#     borders=nue_flux.axis().edges()
#     nue_flux_val=nue_flux.values()
#     error_flux=nue_flux.errors()

#     hist_flux=file["nue_fluxosc"].to_hist() #Récupération des données de l'histogramme 
#     hist_flux.plot()
#     plt.show()
#     file.close()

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
df_smearing_numu=smearing("dis_numu_sig.txt")
df_smearing_antinumu=smearing("dis_numubar_sig.txt")

#efficacité
eff_nue=eff_func('post_app_FHC_nue_sig.txt')
eff_antinue=eff_func('post_app_RHC_nuebar_sig.txt')
eff_numu=eff_func('post_dis_FHC_numu_sig.txt')
eff_antinumu=eff_func('post_dis_RHC_numubar_sig.txt')

#-------------------CHOIX SPECTRE PRINCIPAL(à changer)---------------------
df_flux=df_flux_nu_FD
df_cross,y=df_cross_cc,y_cc
eff=eff_nue
df_smearing=df_smearing_nue
alpha=1 #nu_mu
beta=0 #nu_e 
L=L_FD
# a=-a
# delta_CP=-np.copy(delta_CP)
#----------------------------------------------------------------

#------------------Implementation-----------------------------------------------

#Proba µe (version approximative de l'article DUNE TDR)
# Pmu_e=[]
# dN=[]
# for CP in delta_CP:
#     factor_matter=sinc(d31-a*L_FD)*d31
#     factor_CP=sinc(a*L_FD)*d21*np.cos(d31+CP)
#     proba=(np.sin(th23)**2)*(np.sin(2*th13)**2)*factor_matter**2+np.sin(2*th23)*np.sin(2*th13)*np.sin(2*th12)*factor_matter*factor_CP+(np.cos(th23)**2)*(np.sin(2*th12)**2)*((sinc(a*L_FD)*d21)**2)
#     Pmu_e.append(proba)

#     #Spectre sans traitement (sans réponse détecteur + sans efficacité)
#     flux_interpo,sigma_interpo,Prob_interpo=interpo(E_centers,df_flux,df_cross,proba) #Récupartion des données interpolées
#     dN.append(fac_renorm*sigma_interpo*E_centers*Prob_interpo*flux_interpo*dE)


#Proba calculé avec le code python prob.py (aide de Pablo)
P=[]
dN=[]
for CP in delta_CP:
    P_val=prob_matter(alpha,beta,L,E_samples,dm21, dm31, th12, th13, th23, CP)
    P.append(P_val)
    flux_interpo,sigma_interpo,Prob_interpo=interpo(E_centers,df_flux,df_cross,P_val) #Récupération des données interpolées
    dN.append(fac_renorm*sigma_interpo*E_centers*Prob_interpo*flux_interpo*dE)


nbr_bin=np.shape(df_smearing)[0]
dN_reco=[]
dN_final=[]
for i in range(3): #pour chaque valeur de delta CP
    dN_reco_val=spectre_reco(nbr_bin,df_smearing,dN[i])
    dN_reco.append(dN_reco_val)

    #Spectre final
    dN_final_val=dN_reco_val*eff
    dN_final.append(dN_final_val)



#-------------------PLOTS-----------------------
#Flux FD
plt.plot(df_flux.E,df_flux.flux_mu*POT,label=r'$\nu_{\mu}$ FHC')
plt.xlim([0,10])
plt.ylabel(r'$\Phi (\nu/m^2/GeV 1.1\times 10^{21} POT)$') #POT=Proton On Target
plt.xlabel('E(GeV)')
plt.title("Unoscillated flux")
plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
plt.show()

#Cross section 
#plt.plot(df_cross.log_E,y)
plt.plot(df_cross.log_E,df_cross.esig_e)
plt.xlim([0,8])
plt.ylabel(r'$\sigma_{\nu_e} /\ 10^{-38} E(cm^2/GeV/nucleons)$')
plt.xlabel('E(GeV)')
plt.title("Charged current electronic neutrino interaction cross section")
plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
plt.legend()
plt.show()

# Probabilité d'oscillation 
plt.plot(E_samples,P[0],label=r'$\delta_{CP}=-\pi/2$')
plt.plot(E_samples,P[1],label=r'$\delta_{CP}=0$')
plt.plot(E_samples,P[2],label=r'$\delta_{CP}=\pi/2$')
plt.xlim([5e-1,8])
plt.xlabel("E(GeV)")
plt.ylabel(r'$P_(\nu_{\mu}\rightarrow \nu_e)$')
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

#Spectre avec réponse du detecteur

#test with E_true=bin 2 reconstructed 
print(df_smearing[:]['bin_2']) #on veut regarder l'énergie reconstruite pour E_true=bin_2
plt.stairs(df_smearing[:]['bin_2'],edges=E_borders) 
plt.ylabel("P(E_rec | E_true = bin 2)")
plt.xlabel("E(GeV)")
plt.title('smearing matrix bin 2')
plt.show()

#Plot Smearing matrix
im=plt.imshow(df_smearing,vmin=0,vmax=1,cmap="viridis")
cbar = plt.colorbar(im)
plt.xlabel("E true")
plt.ylabel("E reco")
plt.title(r'smearing matrix for $\nu_e$')
plt.show()


plt.stairs(0.25*dN_reco[0]/dE[:nbr_bin], edges=E_borders[:nbr_bin+1],label=r'$\delta_{CP}=-\pi/2$')
plt.stairs(0.25*dN_reco[1]/dE[:nbr_bin], edges=E_borders[:nbr_bin+1],label=r'$\delta_{CP}=0$')
plt.stairs(0.25*dN_reco[2]/dE[:nbr_bin], edges=E_borders[:nbr_bin+1],label=r'$\delta_{CP}=\pi/2$')
plt.ylabel('event per 0.25 GeV')
plt.xlabel('E(GeV)')
plt.xlim([0,8])
plt.title(r"$\nu_e$  spectrum smeared during 3.5 years")
plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
plt.legend()
plt.show()

#Efficacité
plt.stairs(eff,edges=E_borders[:nbr_bin+1])
#plt.stairs(0.25*dN_final/dE[:nbr_bin], edges=E_borders[:nbr_bin+1])
plt.ylabel(r'$\epsilon$')
plt.xlabel('E(GeV)')
plt.xlim([0,8])
plt.title("efficiency")
plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
plt.show()

#final plot
plt.stairs(0.25*dN_final[0]/dE[:nbr_bin], edges=E_borders[:nbr_bin+1],label=r'$\delta_{CP}=-\pi/2$')
plt.stairs(0.25*dN_final[1]/dE[:nbr_bin], edges=E_borders[:nbr_bin+1],label=r'$\delta_{CP}=0$')
plt.stairs(0.25*dN_final[2]/dE[:nbr_bin], edges=E_borders[:nbr_bin+1],label=r'$\delta_{CP}=\pi/2$')
plt.ylabel('event per 0.25 GeV')
plt.xlabel('E(GeV)')
plt.xlim([0,8])
plt.legend()
plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
plt.show()