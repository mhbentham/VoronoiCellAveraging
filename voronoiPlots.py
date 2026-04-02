import glob
import pandas as pd
import os
import numpy as np
import ast
import matplotlib as mpl
import matplotlib.pyplot as plt
import math

D=0.002
rho=996.5
mu=0.0008544
sigma=0.07407


mpl.rcParams['font.family'] = 'DejaVu Serif'  # or 'sans-serif', 'monospace', etc.
mpl.rcParams['font.serif'] = ['Times New Roman']  # or any installed font
plt.rcParams['mathtext.fontset'] = 'cm' 
csv_files = sorted(glob.glob("averagesFolder/*_voronoi_average.csv")) # Adds everything that matches this format
dfs = []
for f in csv_files:
    df = pd.read_csv(f)
    dfs.append(df)

combined_df = pd.concat(dfs, ignore_index=True)

#-------------------------------------------------------------------------------------------------
# Determine volume fraction gradient
combined_df['grad_alpha1'] = np.nan
combined_df['grad_alpha2'] = np.nan
combined_df['grad_alpha3'] = np.nan
combined_df['adjacent'] = combined_df['adjacent'].apply(ast.literal_eval) # converts adjaceny from string to list
combined_df = combined_df.set_index('bub id', drop=False) # 15dec
nbubbles = len(combined_df)
for i in range(nbubbles):
    neighbors = combined_df['adjacent'].iloc[i]
    x1 = combined_df['x_center'].iloc[i]
    #print('x1 is', x1)
    y1 = combined_df['y_center'].iloc[i]
    z1 = combined_df['z_center'].iloc[i]
    alpha1 = combined_df['alpha'].iloc[i]
    dalpha = []
    R = []
    for n in neighbors:
        x2 = combined_df.loc[n, 'x_center']
        y2 = combined_df.loc[n, 'y_center']
        z2 = combined_df.loc[n, 'z_center']
        alpha2 = combined_df.loc[n, 'alpha']
        dx = x2 - x1
        dy = y2 - y1
        dz = z2 - z1
        
        R.append([dx, dy, dz])
        dalpha.append([alpha2 - alpha1])
    R = np.array(R)
    dalpha = np.array(dalpha)
    #print(dalpha)
    #print('R for element {} is in the form: {}'.format(i,R))
    #print('while d_alpha is {}'.format(dalpha))
    grad_alpha, residuals, rank, s = np.linalg.lstsq(R, dalpha, rcond=None)
    #print(grad_alpha[1][0])

    bub_id = combined_df.index[i]
    combined_df.loc[bub_id, 'grad_alpha1'] = grad_alpha[0][0]
    combined_df.loc[bub_id, 'grad_alpha2'] = grad_alpha[1][0]
    combined_df.loc[bub_id, 'grad_alpha3'] = grad_alpha[2][0]
#-------------------------------------------------------------------------------------------------

Ux_g = sum(combined_df['vol'] * combined_df['avg_vx']) / sum(combined_df['vol'])
print(Ux_g)
Dh = combined_df['drag']
Re_g = rho*Ux_g*D/mu
V = math.pi*D**3 / 6
combined_df['Cd_g'] = 4* D* combined_df['drag'] / (3* V *rho*Ux_g**2)

arg1 = (16/Re_g)*(1+0.15*Re_g**0.687)
arg2 = 48/Re_g
g_av = np.mean(combined_df['g'])
Eo_g = rho * g_av * D **2 / sigma
Eo=Eo_g
earth_Eo = rho * 9.81 * D **2 / sigma
#Eo = combined_df['Eo']
arg3 = 8/3 * (Eo/(Eo+4))
arg3_earth = 8/3 * (earth_Eo/(earth_Eo+4))
combined_df['tomi_g'] = np.maximum(np.minimum(arg1, arg2), arg3)
combined_df['tomi_earth'] = np.maximum(np.minimum(arg1, arg2), arg3_earth)

combined_file = "averagesFolder/all_bubbles_voronoi_averages.csv"
combined_df.to_csv(combined_file, index=False)


# Calculate averages
mean_cd = np.mean(combined_df['Cd'])
mean_tomi = np.mean(combined_df['Tomi Cd'])
mean_dij = np.mean(combined_df['Dij Cd'])
mean_baz = np.mean(combined_df['Baz Cd'])
mean_park = np.mean(combined_df['Park Cd'])
mean_wallis = np.mean(combined_df['Wallis Cd'])
mean_Uglob = np.mean(combined_df['Cd_g'])


print("Combined CSV saved as {}".format(combined_file))
print(combined_df)
import matplotlib.pyplot as plt

plt.scatter(combined_df['bub id'], combined_df['Cd'], label='Present', color='k')
plt.scatter(combined_df['bub id'], combined_df['Tomi Cd'], label='Tomi. (1998)', color='r', marker='s')
plt.scatter(combined_df['bub id'], combined_df['Dij Cd'], label='Dij. (2010)', color='b', marker='^')
#plt.scatter(combined_df['bub id'], combined_df['Baz Cd'], label='Baz-Rodriguez (2012)', color='g', marker='x')
#plt.scatter(combined_df['bub id'], combined_df['Park Cd'], label='Park (2017)', color='m', marker='>')
#plt.scatter(combined_df['bub id'], combined_df['Wallis Cd'], label='Wallis (1974)', color='c', marker='D')
plt.scatter(combined_df['bub id'], combined_df['Cd_g'], label='Global U Cd', color='y', marker='+')
plt.scatter(combined_df['bub id'], combined_df['tomi_g'], label='Tomi. Global U Cd', color='m', marker='x')
plt.scatter(combined_df['bub id'], combined_df['tomi_earth'], label='Tomi, g=9.81', color='g', marker='>')

plt.plot([1,nbubbles], [mean_cd, mean_cd], linestyle='--', color='k')
plt.plot([1,nbubbles], [mean_tomi, mean_tomi], linestyle='--', color='r')
plt.plot([1,nbubbles], [mean_dij, mean_dij], linestyle='--', color='b')
plt.plot([1,nbubbles], [mean_Uglob, mean_Uglob], linestyle='--', color='y')
#plt.plot([1,nbubbles], [mean_baz, mean_baz], linestyle='--', color='g')
#plt.plot([1,nbubbles], [mean_park, mean_park], linestyle='--', color='m')
#plt.plot([1,nbubbles], [mean_wallis, mean_wallis], linestyle='--', color='c')

plt.xlabel('Bubble ID', fontsize=16)
plt.ylabel('$C_D$', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.ylim([0.0,0.5])
plt.legend(loc='lower right', fontsize=14, ncols=2)
plt.grid()
plt.show()

plt.scatter(combined_df['alpha'], combined_df['Cd'], label='Present', color='k')
plt.xlabel('Volume Fraction', fontsize=16)
plt.ylabel('$C_D$', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.grid()
plt.show()

plt.scatter(combined_df['Eo'], combined_df['Cd'], label='Present', color='k')
plt.xlabel('Eotvos', fontsize=16)
plt.ylabel('$C_D$', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.grid()
plt.show()

plt.scatter(combined_df['Re_b'], combined_df['Cd'], label='Present', color='k')
plt.xlabel('$Re_b$', fontsize=16)
plt.ylabel('$C_D$', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.grid()
plt.show()

plt.scatter(combined_df['We'], combined_df['Cd'], label='Present', color='k')
plt.xlabel('$We$', fontsize=16)
plt.ylabel('$C_D$', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.grid()
plt.show()