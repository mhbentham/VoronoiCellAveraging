
### THINGS TO DO TO IMPROVE THE CODE:
    # > Create an algorithm that groups the results of multiple cells by considering neighbours
    # > Develop a method that determines the volume fraction gradiant based on the values of
        # neighbouring cells
## NOTE:

## This version of the code has been edited to work even if bubbles.inp is not in the order of the bubble id
# this can occur sometimes for some reason not entirely obvious

# Import important modules -----------------------------------------------------------
import pyvista as pv
from scipy.spatial import Voronoi, ConvexHull, KDTree
import numpy as np
import pandas as pd
import sys
sys.path.append('/home/mep23mhb/Documents/pythonModules')
import postprocess_module as pp
import os
#-------------------------------------------------------------------------------------

# User Defined inputs -----------------------------------------------------------------
t0=30 #40   #starting paraview timestep
deltastep= 200 #interval between timesteps saved into paraview
tzeropath = f'timeseries/pvData_{t0}.vtu'
timesteps = 52 # this is the final timestep
D=0.002
rho=996.5
mu=0.0008544
sigma=0.07407
L = 0.016
xmin, xmax = -L/2, L/2  # x domain bounds
ymin, ymax = -L/2, L/2  # y domain bounds
zmin, zmax = -L/2, L/2  # z domain bounds
#force_ave_window=0.2
# Bubble coordinates:
bubcoorddata=np.loadtxt('bubbles.inp')
bubcoords = bubcoorddata[:, 1:4]
num_bubbles = bubcoords.shape[0]
print(f"Number of bubbles: {num_bubbles}")
#--------------------------------------------------------------------------------------

# Extract the average drag and lift associated with each bubble -----------------------
av_t0=deltastep*t0
av_tn=deltastep*timesteps

bub_data = {}
bub_data["drags"] = []
bub_data["lifts"] = []
for bubble_id in range(1,num_bubbles+1):
   filepath= f"controller/{bubble_id}_lift-results/newtons_control_force.dat"
   df = pp.newtons_cf_df(filepath)
   print(df.head())
   #bub_data[f"bubble_{bubble_id}"] = df
   
   average_forces = pp.step_averaging_window(df, av_t0, av_tn, deltastep)
   print(average_forces)
   drag = - average_forces[0]
   print(f"drag is {drag}")
   lift = - average_forces[1]
   bub_data["drags"].append(drag)
   bub_data["lifts"].append(lift)
#--------------------------------------------------------------------------------------

# Prepare the seed points for the Voroni cells ----------------------------------------
# Dummy points help the formation of finite voronoi cells
# Voroni cells for points at the edge of a domain can extentd to infinity. Adding the
# dummy points will bound those regions, so we can use volume averaging
dummy_points = np.array([
    [xmin, ymin, zmin],
    [xmin, ymin, zmax],
    [xmin, ymax, zmin],
    [xmin, ymax, zmax],
    [xmax, ymin, zmin],
    [xmax, ymin, zmax],
    [xmax, ymax, zmin],
    [xmax, ymax, zmax]
])
# Combine all dummy points and bubcoordinates into a single array:
all_points = np.vstack([bubcoords, dummy_points])
domain_bounds = [xmin, xmax, ymin, ymax, zmin, zmax]
#--------------------------------------------------------------------------------------


# Prepare the mesh and regions for the vornoi cells -----------------------------------
vor = Voronoi(all_points) # divide the region into voroni cells
voronoi_cells = []

for i, region_index in enumerate(vor.point_region[:len(bubcoords)]):
    # :len(bubcoords) caps the points so we dont consider voroni points)
    region = vor.regions[region_index] # Gets list of vertex indices that define the
    # bubble's voroni cell
    # Maps each point in the all_points array to a region index in 
    if -1 in region or len(region) == 0: # -1 in region means the voronoi cell goes to infinity
        print(f"Skipping infinite or empty region {i}")
        continue
    vertices = vor.vertices[region] #grabs coordinates of voroni cell's corners
    hull = ConvexHull(vertices) # This computes the region as a closed 3D polyhedron
    faces = []
    for simplex in hull.simplices:
        #hull.simplices grabs the vertex indices associated with each phase
        faces.append(3)  # each face is a triangle so add number of vertices before faces
        faces.extend(simplex) # add the vertex indices to faces list
    faces = np.array(faces) # convert to a numpy array, the array conists of lists and
    # each list corresponds to a voroni region made up of triangular faces
    mesh = pv.PolyData(vertices, faces) # creates a Pyvista PolyData object from the vertices and face connectivity
    mesh_clipped = mesh.clip_box(bounds=domain_bounds, invert=False, crinkle=True) # clips the voronoi cell mesh
    voronoi_cells.append(mesh_clipped)  # stores the final vornoi cell mesh in voronoi cells for volume calculations and visualisations
# --------------------------------------------------------------------------------------

# Preprocess the plotting for visualization --------------------------------------------
dataset0 = pv.read(tzeropath)   # Load initial dataset from paraview
plotter = pv.Plotter()      # Initialize the plotter
plotter.add_mesh(dataset0.outline(), color='k') # Add the domain outline to plotter
plotter.add_points(bubcoords, color='red', point_size=5, render_points_as_spheres=True)
# ^ Add the bubble center coordinates as points

# Add static Voronoi cells (wireframe or surface)
voronoi_actors = []
# for cell in voronoi_cells:
#     actor = plotter.add_mesh(cell, color='blue', opacity=0.3, style='surface', line_width=1)
#     voronoi_actors.append(actor)
#plotter.show(auto_close=False, interactive_update=True)
scr1_contour_actor = None # initialise the levelset contour actor for visualization
#--------------------------------------------------------------------------------------

# Setup for time stepping -------------------------------------------------------------
tree = KDTree(bubcoords)
# ^ Creates a spatial index of all bubble coordinates. Partitions the space into nested
# boxes such that nearest neighbour and radius searches can be performed quickly. Used 
# to find nearest bubble to a specified point for example



#--------------------------------------------------------------------------------------
results = {str(i+1): [] for i in range(len(bubcoords))} # initialises the empty list


_, indices = tree.query(dataset0.points)

dataset0.point_data["kd_bubble_id"] = indices  # assign bubble index to each point
plotter.add_mesh(dataset0, scalars="kd_bubble_id", show_edges=False, opacity=0.2)
plotter.add_points(bubcoords, color="red", point_size=5)
plotter.show(auto_close=False, interactive_update=True)

# Create a region dependency list -----------------------------------------------------
## WORK IN PROGRESS
mesh=dataset0

# Assign each element to a bubble
cell_bubbles = np.zeros(mesh.n_cells, dtype=int) # create array of voronoi id for each element
for cell_id in range(mesh.n_cells):         
    point_ids = mesh.get_cell(cell_id).point_ids   # lists points that make up the element
    point_bubbles = indices[point_ids]  # assign each mesh point to a voroni id
    bubble_id = np.bincount(point_bubbles).argmax() #counts how many points belong to each voronoi cell
    cell_bubbles[cell_id] = bubble_id   #cell id matches most popular voronoi cell id of the elements points
# Following the above routine each cell is associated with a voroni cell id

# Build point-to-bubble mapping
point_to_bubbles = [set() for _ in range(mesh.n_points)] # create a list for each mesh point
for cell_id in range(mesh.n_cells):
    bubble = cell_bubbles[cell_id]   # gets voroni_id associated with each cell
    for point_id in mesh.get_cell(cell_id).point_ids:
        point_to_bubbles[point_id].add(bubble) # maps the point id to the voronoi
# point to bubbles is created so that each point is either shared by a few bubbles
# or only owned by one bubble
# Build adjacency
adjacency = {i+1: set() for i in range(num_bubbles)}
for bubbles in point_to_bubbles: # loop over all points in the domain
    bubbles = {b + 1 for b in bubbles} # 15 Dec
    for b in bubbles: #loop over each bubble associated with that point
        adjacency[b].update(bubbles - {b})  #for the current bubble b, add all other bubbles to the adjacency list
                                            # for this bubble, and remove the current bubble
print(adjacency)
# # -------------------------------------------------------------------------------------
        
# Now we want to process the transient behaviour --------------------------------------
for step in range(t0, timesteps+1):
    dataset = pv.read(f'timeseries/pvData_{step}.vtu') # open the next step
    print(f"Processing timestep {step}")    
    if scr1_contour_actor:
        plotter.remove_actor(scr1_contour_actor) # remove scr1 contour from previous step

    # Add the scr1 contour to the current step
    scr1_contour = dataset.contour([0.0], scalars="scr1")
    if scr1_contour.n_points > 0: # check if the contour is empty 
        scr1_contour_actor = plotter.add_mesh(scr1_contour, scalars="scr2", opacity=0.5)
    else:
        scr1_contour_actor = None

    # Per-bubble data processing
   ## points = dataset.points # Extracts all node coordinates
   ## _, point_bubble_indices = tree.query(points)  # Get the bubble index for each node in the domain
    # dataset.point_data["kd_bubble_id"] = indices  # assign bubble index to each point
    # plotter.add_mesh(dataset, scalars="kd_bubble_id", show_edges=False, opacity=0.1)
    
    #-----------------------------
    # Compute cell centres
    cell_centers = dataset.cell_centers().points   # (Ncells, 3)

    # KDTree query for each cell centre
    _, cell_bubble_indices = tree.query(cell_centers)
    #-----------------------------
    for i in range(len(bubcoords)): # for each bubble
        #assigned_to_current = point_bubble_indices == i # get all the nodes close to the current bubble
        ##assigned_to_current = cell_bubble_indices == i # get all the nodes close to the current bubble
        ##inside = dataset.extract_points(assigned_to_current)  # all these nodes are in the cell considered
        cell_mask = cell_bubble_indices == i
        if np.any(cell_mask):
            inside = dataset.extract_cells(np.where(cell_mask)[0])
        else:
            inside = None

        if inside.n_points > 0:
            inside_cell = inside.point_data_to_cell_data() # grab the cell data belonging to said point
            scr1_all = inside['scr1']
            scr2_all = inside['scr2']
            scr1_cell = inside_cell['scr1']
            scr2_cell = inside_cell['scr2']
            velocity_mask = scr1_cell > 0

            cell_grid = inside_cell.compute_derivative(scalars='velocity', gradient=True, vorticity=False)
            grad = cell_grid['gradient'].reshape(-1, 3, 3)
            volumes = cell_grid.compute_cell_sizes()['Volume']
            du_dy = grad[:, 0, 1]
            avg_du_dy = np.sum(du_dy * volumes) / np.sum(volumes)

            velocity_cell = inside_cell['velocity']
            vx, vy, vz = velocity_cell[:, 0], velocity_cell[:, 1], velocity_cell[:, 2]

            if np.any(velocity_mask):
                liq_volumes = volumes[velocity_mask]
                gas_volumes = volumes[~velocity_mask]
                avg_vx = np.sum(vx[velocity_mask] * liq_volumes) / np.sum(liq_volumes)
                avg_vy = np.sum(vy[velocity_mask] * liq_volumes) / np.sum(liq_volumes)
                avg_vz = np.sum(vz[velocity_mask] * liq_volumes) / np.sum(liq_volumes)
                alpha = np.sum(gas_volumes) / np.sum(volumes)
                cell_vol = np.sum(volumes)
            else:
                avg_vx = avg_vy = avg_vz = alpha = np.nan

            avg_scr1 = np.mean(scr1_all)
            avg_scr2 = np.mean(scr2_all)
            
            scr1_mask = inside['scr1'] < 0 + 1e-4
            # -------------------------------------------------------------------
            ## 15 Dec
            cellbub = None

            if np.any(scr1_mask):
                scr2_vals, counts = np.unique(
                    inside['scr2'][scr1_mask].astype(int),
                    return_counts=True
                )
                # remove background / liquid label
                valid = scr2_vals > 0
                scr2_vals = scr2_vals[valid]
                counts = counts[valid]

                if len(scr2_vals) > 0:
                    cellbub = int(scr2_vals[np.argmax(counts)])
            # -------------------------------------------------------------------
            if cellbub != i+1:
                print(
                f"Voronoi cell {i+1}: "
                f"contains CFD bubble {cellbub}")
            scr2_mask = inside['scr2'] == (cellbub)            
            dh_mask = scr1_mask & scr2_mask
            
            print(
            f"step {step}, bubble {i+1}: "
            f"n_points={inside.n_points}, "
            f"scr1~0={np.sum(scr1_mask)}, "
            f"scr2match={np.sum(scr2_mask)}, "
            f"dh={np.sum(dh_mask)}")
            scr2_vals, counts = np.unique(inside['scr2'], return_counts=True)
            scr2_map = dict(zip(scr2_vals.astype(int), counts))
            print(f"step {step}, bubble {i+1}, scr2 distribution:", scr2_map)
            
            if np.any(dh_mask):
                ycoords=inside.points[dh_mask,1]
                ymin=np.min(ycoords)
                ymax=np.max(ycoords)
                ydel =ymax-ymin
                print(f"Timestep {step}: scr1=0 y-min = {ymin:.5f}, y-max = {ymax:.5f}, ydel= {ydel:.5f}, bubble={i+1}")


            key = str(cellbub) if cellbub is not None else f"unassigned_{i}" ## 15 Dec
            
            results[str(key)].append({
                "timestep": step,
                "x_center": bubcoords[i][0],
                "y_center": bubcoords[i][1],
                "z_center": bubcoords[i][2],
                "avg_vx": avg_vx,
                "avg_vy": avg_vy,
                "avg_vz": avg_vz,
                "avg_scr1": avg_scr1,
                "avg_scr2": avg_scr2,
                "avg_du_dy": avg_du_dy,
                "alpha": alpha,
                "y_D"   : ydel,
                "vol"   : cell_vol
            })
        else:
            results[str(key)].append({
                "timestep": step,
                "x_center": bubcoords[i][0],
                "y_center": bubcoords[i][1],
                "z_center": bubcoords[i][2],
                "avg_vx": np.nan,
                "avg_vy": np.nan,
                "avg_vz": np.nan,
                "avg_scr1": np.nan,
                "avg_scr2": np.nan,
                "avg_du_dy": np.nan,
                "alpha": np.nan,
                "y_D"   : np.nan,
                "vol"   : np.nan
            })

    plotter.render()

#plotter.close()


os.makedirs("averagesFolder", exist_ok=True) # make directory for storing results

for i in range(1, num_bubbles+1):
    # Add drag and lift values to each timestep entry
    for entry in results[str(i)]:
        entry['drag'] = bub_data["drags"][i - 1]
        entry['lift'] = bub_data["lifts"][i - 1]

    df_results = pd.DataFrame(results[str(i)])
    df_results.to_csv(f"averagesFolder/{i}_timestep_voronoi_averages.csv", index=False)
    print(f"Saved box-averaged quantities at each time step to 'averagesFolder/{i}_timestep_box_averages.csv'")

    # Create the time averaged dataframe-----------------------------------------
    df_avg = df_results.drop(columns=['timestep']).mean(numeric_only=True)
    df_avg = df_avg.to_frame().T
    #----------------------------------------------------------------------------
    # Add the adjacency list:
    df_avg['adjacent'] = [list(adjacency[i])]
    
    import math
    u = df_avg['avg_vx'].values[0]
    sr = df_avg['avg_du_dy'].values[0]
    Dh = df_avg['y_D'].values[0]
    print("Dh is ", Dh)
    V = math.pi*D**3 / 6
    
    D = D
    A = math.pi*D**2 / 4
    Fd = bub_data["drags"][i-1]
    print(f"Fd is {Fd}")
    Fl = bub_data["lifts"][i-1]
    print(f"Fd is {Fl}")
    g = Fd / (rho*V)
    print(f"g is {g}")
    df_avg['g'] = g

    Cd = 2*Fd / (rho*u**2 * A)
    df_avg['Cd']=Cd

    Re_b = rho*u*D/mu
    We = rho * u ** 2 * D / sigma
    df_avg['We'] = We
    print('Re_b: {}'.format(Re_b))
    df_avg['Re_b'] = Re_b
    Eo = (rho* g * D **2)/ sigma
    df_avg['Eo'] = Eo
    Eo_h = (rho* g * Dh **2)/ sigma
    df_avg['Eo_h'] = Eo_h
    #Eo = Eo_h
    #Ga = np.sqrt((g * D ** 3 * rho ** 2) / (mu ** 2))
    Ga_h = rho*Dh*np.sqrt(g*D) / mu
    Ga = rho*D*np.sqrt(g*D) / mu
    #Ga = Ga_h
    print('Eo: {}'.format(Eo))
    arg1 = (16/Re_b)*(1+0.15*Re_b**0.687)
    arg2 = 48/Re_b
    arg3 = 8/3 * (Eo/(Eo+4))
    tomi_cd=max(min(arg1,arg2),arg3)
    df_avg['Tomi Cd'] = tomi_cd
    
    dij_1 = 1 + (2 * Re_b)/(16 + Re_b + 3.315 * Re_b ** 0.5)
    dij_2 = (4 * Eo) / (Eo + 9.5) 
    dij_cd = (((16/Re_b) * dij_1) ** 2 + dij_2 ** 2) ** 0.5
    df_avg['Dij Cd'] = dij_cd
    
    baz_1 = 1728 / (Ga ** 2 + 26.52012 * Ga)
    baz_2 = Eo / (Eo+6)
    baz_cd = baz_1 + (8/3) * baz_2
    df_avg['Baz Cd'] = baz_cd
    
    park1 = 192 / Ga**2
    park2 = 64.0773 * Ga ** (-4/3)
    park3 = Eo/(1.01*Eo + 6)
    park_cd = park1 + park2 + (8/3) * park3
    df_avg['Park Cd'] = park_cd
    
    wallis1= min(max(16/Re_b,13.6/(Re_b ** 0.8)), 48/Re_b)
    wallis2 = min(Eo/3, (2/3) * np.sqrt(Eo), 8/3)
    wallis_cd = max(wallis1, wallis2)
    df_avg['Wallis Cd'] = wallis_cd

    Cl = Fl/(V * u * sr * rho)
    print(Fl, V, u, sr, rho)
    df_avg['Cl']=Cl

    f = 0.00105 * Eo_h ** 3 - 0.0159 * Eo_h ** 2 - 0.0204 * Eo_h + 0.474
    if Eo_h < 4.0:
        tomi_cl = min(0.228 * math.tanh(0.121 * Re_b), f)
    else:
        tomi_cl = f
    df_avg['Tomi_Cl']=tomi_cl
    df_avg['bub id'] = i   
    

    df_avg.to_csv(f"averagesFolder/{i}_voronoi_average.csv", index=False)
    print(f"Saved box-time-averaged quantities  step to 'averagesFolder/{i}_box_average.csv'")
#------------------------------------------------------------------------------
