import jax.numpy as jnp

#-----------------------Energy binning-----------------------------
binsize_reco = jnp.array([0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 
0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125,
0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 
0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 
0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 
0.125, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])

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
L_ND=0.574 #km
L_FD=1285 #km
th23=0.866 #NO
th23_IO=0.869 #IO
th13=0.15 #NO
th13_IO=0.151 #IO
th12=0.5903 #NO
th12_IO=0.5903 #IO
dm31=2.451e-3 #eV^2 #NO
dm31_IO= -2.512e-3 # IO
dm21=7.39e-5 #NO
dm21_IO=7.39e-5 #IO
delta_CP=jnp.array([-jnp.pi/2,0,jnp.pi/2])
rho=2.848 #g/cm3 avec 2% d'incertitudes relative #effet de la matière
a=rho/(3500*3) #=Gf*Ne/jnp.sqrt(2) et a est en km-1.g-1.cm-3 

#Spectre
fac_renorm=1e-4*1e-38*POT*Na*40*(2e10+2*3e10+3*4e10+2*4e10)*0.5/M_Ar #7/2 years


#------------------------Dictionaries----------------------------
FLUX_COL = {'e':'flux_e', 'mu':'flux_mu', 'tau':'flux_tau','ebar':'flux_ae', 'mubar':'flux_amu', 'taubar':'flux_atau'}
SIG_COL  = {'e':'esig_e', 'mu':'esig_mu', 'tau':'esig_tau','ebar':'esig_ae', 'mubar':'esig_amu', 'taubar':'esig_atau'}
PROB_COL = {'e':0, 'mu':1, 'tau':2, 'ebar':0, 'mubar':1, 'taubar':2}