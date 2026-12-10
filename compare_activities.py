import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# Note: this file is used to explore the wifi signal print of different activities. it uses the data from the website https://www.kaggle.com/datasets/guozhenjennzhu/csi-bench
# ==========================================
# 1. LOAD THE METADATA
# ==========================================
# Replace this with the actual name of the CSV file
metadata_csv = 'data/archive/Multitask/HumanActivityRecognition/metadata/sample_metadata.csv'  # <--- UPDATE THIS LINE
df = pd.read_csv(metadata_csv)

print("📂 Metadata loaded successfully!")

# ==========================================
# 2. PICK TWO ACTIVITIES TO COMPARE
# ==========================================
# Let's grab the first file path for 'jumping', 'running', 'seated-breathing', and 'walking'
try:
    jump_row = df[df['activity'] == 'jumping'].iloc[0]
    walk_row = df[df['activity'] == 'walking'].iloc[0] 
    run_row = df[df['activity'] == 'running'].iloc[0] 
    seated_breathing_row = df[df['activity'] == 'seated-breathing'].iloc[0] 

except IndexError:
    print("⚠️ Couldn't find one or more specified activities. Check the exact spelling in your CSV!")
    print("Available activities:", df['activity'].unique())

base_data_folder = os.path.join('data', 'archive', 'Multitask')
# ==========================================
# 3. LOAD THE ACTUAL CSI DATA
# ==========================================
def load_csi_data(file_path):
    # Metadata paths start with ../../ and are relative to the Multitask folder.
    relative_path = file_path.replace('\\', '/').lstrip('./')
    while relative_path.startswith('../'):
        relative_path = relative_path[3:]
    file_path = os.path.normpath(os.path.join(base_data_folder, relative_path))
   
    if file_path.endswith('.npy'):
        data = np.load(file_path)
    elif file_path.endswith('.csv'):
        data = pd.read_csv(file_path).select_dtypes(include=[np.number]).values
    elif file_path.endswith('.mat'):
        import scipy.io as sio
        mat = sio.loadmat(file_path)
        key = [k for k in mat.keys() if not k.startswith('__')][0]
        data = mat[key]
    elif file_path.endswith(('.h5', '.hdf5')):
        import h5py
        with h5py.File(file_path, 'r') as h5_file:
            datasets = []
            h5_file.visititems(
                lambda _name, obj: datasets.append(obj[()])
                if isinstance(obj, h5py.Dataset) else None
            )
            if not datasets:
                raise ValueError(f'No datasets found in {file_path}')
            data = datasets[0]
    else:
        raise ValueError(f'Unsupported CSI file type: {file_path}')
    
    # Get the amplitude (magnitude) and remove empty dimensions
    return np.abs(np.squeeze(data))

csi_jump = load_csi_data(jump_row['file_path'])
csi_walk = load_csi_data(walk_row['file_path'])
csi_run = load_csi_data(run_row['file_path'])
csi_seated_breathing = load_csi_data(seated_breathing_row['file_path'])

# If the data is 3D (Time, Antenna, Subcarrier), grab the first antenna
if len(csi_jump.shape) == 3: csi_jump = csi_jump[:, 0, :]
if len(csi_walk.shape) == 3: csi_walk = csi_walk[:, 0, :]
if len(csi_run.shape) == 3: csi_run = csi_run[:, 0, :]
if len(csi_seated_breathing.shape) == 3: csi_seated_breathing = csi_seated_breathing[:, 0, :]

# Limit to 200 time steps so the plot is clean and readable
csi_jump = csi_jump[:200, :]
csi_walk = csi_walk[:200, :]
csi_run = csi_run[:200, :]
csi_seated_breathing = csi_seated_breathing[:200, :]
# ==========================================
# 4. PLOT SIDE-BY-SIDE
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.patch.set_facecolor('#1a1a1a') # Dark background

for ax, data, title in zip(axes, [csi_jump, csi_walk], ['JUMPING Signal Print', 'WALKING Signal Print']):
    ax.imshow(data.T, aspect='auto', cmap='magma', origin='lower')
    ax.set_title(title, color='white', fontsize=14, fontweight='bold')
    ax.set_xlabel("Time (Packets)", color='gray', fontsize=12)
    ax.set_ylabel("Subcarrier Index", color='gray', fontsize=12)
    ax.set_facecolor('#1a1a1a')
    ax.tick_params(colors='gray')

plt.tight_layout()
plt.show()
