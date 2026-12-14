from prob import *
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator #Pour avoir les sous graduations

POT=1.1e21 #en 1 an de faiseau
L_ND=0.574 #km
L_FD=1285 #km
th23=0.866
th13=0.15
th12=0.5903
dm31=2.451e-3 #eV^2 
dm21=7.39e-5
delta_cp=[-np.pi/2,0,np.pi/2]
E_samples = np.linspace(0.5, 10, 200) #en GeV (même taille que la list du flux)
FLUX_COL = {'e':'flux_e', 'mu':'flux_mu', 'tau':'flux_tau','ebar':'flux_ae', 'mubar':'flux_amu', 'taubar':'flux_atau'}

def flux(filename):
    data_flux=np.loadtxt(f"DUNE_TDR_data/anc/dune_flux/{filename}") #flux sans oscillation
    df_flux=pd.DataFrame({'E':data_flux[:,0],'flux_e':data_flux[:,1],'flux_mu':data_flux[:,2],'flux_tau':data_flux[:,3],'flux_ae':data_flux[:,4],'flux_amu':data_flux[:,5],'flux_atau':data_flux[:,6]})
    return df_flux

df_flux_nu_FD=flux("flux_dune_neutrino_FD_globes.txt")
df_flux_antinu_FD=flux("flux_dune_antineutrino_FD_globes.txt") #flux des antineutrinos electronique au FD
df_flux_nu_ND=flux("flux_dune_neutrino_ND_globes.txt") #flux des neutrinos electronique au ND
df_flux_antinu_ND=flux("flux_dune_antineutrino_ND_globes.txt") #flux des antineutrinos electronique au ND

#Plot flux non oscillé, probabilité d'ocillation et flux oscillé
def plot(alpha,beta,loc,flux_col,HC,isnu): 

    if isnu==True:
        LATEX = {0: r'\bar{\nu_e}', 1: r'\bar{\nu_{\mu}}', 2: r'\bar{\nu_{\tau}}'}
        nom=  {0: 'nu_ebar', 1:'nu_mubar', 2: 'nu_taubar'}
    elif isnu==False:
        LATEX = {0: r'\nu_e', 1: r'\nu_{\mu}', 2: r'\nu_{\tau}'}
        nom=  {0: 'nu_e', 1:'nu_mu', 2: 'nu_tau'}
    
    if loc=='FD':
        plt.plot(df_flux_nu_FD.E,df_flux_nu_FD[FLUX_COL[flux_col]]*POT)
        plt.xlim([0,10])
        plt.ylabel(r'$\Phi (\nu/m^2/GeV 1.1\times 10^{21} POT)$') #POT=Proton On Target
        plt.xlabel('E(GeV)')
        plt.title(rf"Unoscillated flux ${LATEX[alpha]}$ {HC}")
        plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
        plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
        plt.savefig(f'plots/analyse_flux/flux {nom[alpha]} {loc} non oscillé {HC}')
        plt.show()

        flux_interp = np.interp(E_samples,df_flux_nu_FD.E , df_flux_nu_FD[FLUX_COL[flux_col]])
        prob=[]
        for cp in delta_cp:
            prob.append(prob_matter(alpha, beta, L_FD, E_samples, dm21, dm31, th12, th13, th23, cp,is_antineutrino=isnu))

        plt.plot(E_samples,prob[0],label=r'$\delta_{CP}=-\pi/2$')
        plt.plot(E_samples,prob[1],label=r'$\delta_{CP}=0$')
        plt.plot(E_samples,prob[2],label=r'$\delta_{CP}=\pi/2$')
        plt.xlim([5e-1,8])
        plt.ylabel(rf'$P({LATEX[alpha]} \rightarrow {LATEX[beta]})$')
        plt.xlabel('E(GeV)')
        plt.title('Oscillation probability')
        plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
        plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
        plt.legend()
        plt.savefig(f'plots/analyse_flux/prob {nom[alpha]} to {nom[beta]}')
        plt.show()

        plt.plot(E_samples,prob[0]*flux_interp*POT,label=r'$\delta_{CP}=-\pi/2$')
        plt.plot(E_samples,prob[1]*flux_interp*POT,label=r'$\delta_{CP}=0$')
        plt.plot(E_samples,prob[2]*flux_interp*POT,label=r'$\delta_{CP}=\pi/2$')
        plt.xlim([5e-1,8])
        plt.ylabel(r'$\Phi (\nu/m^2/GeV 1.1\times 10^{21} POT)$') #POT=Proton On Target
        plt.xlabel('E(GeV)')
        plt.title(fr"Oscillated flux ${LATEX[alpha]}$ to ${LATEX[beta]}$ {HC}")
        plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
        plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
        plt.legend()
        plt.savefig(f'plots/analyse_flux/flux {nom[alpha]} to {nom[beta]} {loc} oscillé {HC}')
        plt.show()

    else:
        plt.plot(df_flux_nu_ND.E,df_flux_nu_ND[FLUX_COL[flux_col]]*POT)
        plt.xlim([0,10])
        plt.ylabel(r'$\Phi (\nu/m^2/GeV 1.1\times 10^{21} POT)$') #POT=Proton On Target
        plt.xlabel('E(GeV)')
        plt.title(rf"Unoscillated flux ${LATEX[alpha]}$ {HC}")
        plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
        plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
        plt.savefig(f'plots/analyse_flux/flux {nom[alpha]} {loc} non oscillé {HC}')
        plt.show()

        flux_interp = np.interp(E_samples,df_flux_nu_ND.E , df_flux_nu_ND[FLUX_COL[flux_col]])
        prob=[]
        for cp in delta_cp:
            prob.append(prob_matter(alpha, beta, L_ND, E_samples, dm21, dm31, th12, th13, th23, cp,isnu))

        plt.plot(E_samples,prob[0],label=r'$\delta_{CP}=-\pi/2$')
        plt.plot(E_samples,prob[1],label=r'$\delta_{CP}=0$')
        plt.plot(E_samples,prob[2],label=r'$\delta_{CP}=\pi/2$')
        plt.xlim([5e-1,8])
        plt.ylabel(rf'$P({LATEX[alpha]} \rightarrow {LATEX[beta]})$')
        plt.xlabel('E(GeV)')
        plt.title("Oscillation probability")
        plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
        plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
        plt.legend()
        plt.savefig(f'plots/analyse_flux/prob {nom[alpha]} to {nom[beta]}')
        plt.show()

        plt.plot(E_samples,prob[0]*flux_interp*POT,label=r'$\delta_{CP}=-\pi/2$')
        plt.plot(E_samples,prob[1]*flux_interp*POT,label=r'$\delta_{CP}=0$')
        plt.plot(E_samples,prob[2]*flux_interp*POT,label=r'$\delta_{CP}=\pi/2$')
        plt.xlim([5e-1,8])
        plt.ylabel(r'$\Phi (\nu/m^2/GeV 1.1\times 10^{21} POT)$') #POT=Proton On Target
        plt.xlabel('E(GeV)')
        plt.title(fr"Oscillated flux ${LATEX[alpha]}$ to ${LATEX[beta]}$ {HC}")
        plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
        plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
        plt.legend()
        plt.savefig(f'plots/analyse_flux/flux {nom[alpha]} to {nom[beta]} {loc} oscillé {HC}')
        plt.show()

plot(1,1,'FD','mu','FHC',isnu=False) #exemple numu vers nue au FD