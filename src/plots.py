import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator #Pour avoir les sous graduations
from config import *

def plot_spectrum(spectre,spectre_bkg,dE,E_centers,E_borders,name,bkg=False):  
    plt.stairs(0.25*spectre[0]/dE, edges=E_borders,label=r'$\delta_{CP}=-\pi/2$',color='black',linestyle='dashed')
    plt.stairs(0.25*spectre[1]/dE, edges=E_borders,label=r'$\delta_{CP}=0$',color='black',linestyle='solid')
    plt.stairs(0.25*spectre[2]/dE, edges=E_borders,label=r'$\delta_{CP}=\pi/2$',color='black',linestyle='dotted')

    if bkg==True: #option plotting background
        beam=0.25*spectre_bkg[0]/dE
        NC=0.25*spectre_bkg[1]/dE
        numu=0.25*spectre_bkg[2]/dE
        
        plt.stairs(beam,edges=E_borders, baseline=0, fill=True, label='Beam', color='blue')
        plt.stairs(beam+NC, edges=E_borders, baseline=beam,fill=True, label='NC',color='lime')
        plt.stairs(beam+NC+numu,edges=E_borders, baseline=beam+NC,fill=True, label=r'$\nu_\mu$',color='magenta')

    plt.errorbar(E_centers,0.25*spectre[1]/dE, yerr = jnp.sqrt(0.25*spectre[1]/dE),fmt = 'none', ecolor = 'black')

    plt.ylabel('event per 0.25 GeV')
    plt.xlabel('E(GeV)')
    plt.xlim([0,8])
    plt.title(f"{name}")
    plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
    plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
    plt.legend()
    plt.show()

def plot_cross(df_cross,sigE_col):
    #Cross section 
    plt.plot(df_cross.log_E,df_cross[sigE_col])
    plt.xlim([0,8])
    plt.ylabel(r'$\sigma_{\nu_e} /\ 10^{-38} E(cm^2/GeV/nucleons)$')
    plt.xlabel('E(GeV)')
    plt.title("Charged current electronic neutrino interaction cross section")
    plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
    plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
    plt.show()

def plot_prob(E_samples,Prob,name):
    # Probabilité d'oscillation 
    plt.plot(E_samples,Prob[0],label=r'$\delta_{CP}=-\pi/2$')
    plt.plot(E_samples,Prob[1],label=r'$\delta_{CP}=0$')
    plt.plot(E_samples,Prob[2],label=r'$\delta_{CP}=\pi/2$')
    plt.xlim([5e-1,8])
    plt.xlabel("E(GeV)")
    plt.ylabel(f'{name}')
    plt.title("Probabilité d'oscillation")
    plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
    plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
    plt.legend()
    plt.show()    

def plot_flux(df_flux,flux_col): #fichier globes
    #Flux FD
    plt.plot(df_flux.E,df_flux[flux_col]*POT,label=r'$\nu_{\mu}$ FHC')
    plt.xlim([0,10])
    plt.ylabel(r'$\Phi (\nu/m^2/GeV 1.1\times 10^{21} POT)$') #POT=Proton On Target
    plt.xlabel('E(GeV)')
    plt.title("Unoscillated flux")
    plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
    plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
    plt.show()

def plot_flux2(df_flux,flux_col,bords): #fichier root
    plt.stairs(df_flux[flux_col]*POT,edges=bords)
    plt.ylabel(r'$\Phi (\nu/m^2/GeV 1.1\times 10^{21} POT)$') #POT=Proton On Target
    plt.xlabel('E(GeV)')
    plt.title("Unoscillated flux")
    plt.xlim([0,10])
    plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
    plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
    plt.show()

def plot_eff(eff):
    #Efficacité
    plt.stairs(eff,edges=E_borders_reco)
    plt.ylabel(r'$\epsilon$')
    plt.xlabel('E(GeV)')
    plt.xlim([0,10])
    plt.title("efficiency")
    plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
    plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
    plt.show()

def plot_smearing(df_smearing,name):
    #Plot Smearing matrix
    shape=jnp.shape(df_smearing)
    im=plt.imshow(df_smearing,vmin=0,vmax=1,origin='lower',extent=[0, shape[0], 0, shape[1]],cmap="viridis")
    plt.ylabel("E true (bin) ")
    plt.xlabel("E reco (bin)")
    plt.colorbar(label="P(E_rec | E_true)")
    plt.title(f'smearing matrix for {name}')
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

#spectre backgrounds
def plot_bkg(spectre_bkg):
    dN_final_bkg_beam,dN_final_bkg_NC,dN_final_bkg_numu_nubar=0.25*spectre_bkg/dE_reco
    plt.stairs(dN_final_bkg_beam, edges=E_borders_reco,label='bkg beam')
    plt.stairs(dN_final_bkg_NC, edges=E_borders_reco,label='bkg NC')
    plt.stairs(dN_final_bkg_numu_nubar, edges=E_borders_reco,label=r'bkg $\nu_{\mu}$')
    plt.ylabel('event per 0.25 GeV')
    plt.xlabel('E(GeV)')
    plt.xlim([0,8])
    plt.legend()
    plt.gca().xaxis.set_minor_locator(AutoMinorLocator(5))
    plt.gca().yaxis.set_minor_locator(AutoMinorLocator(5))
    plt.show()