import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# ==========================================
# 1. POINT TO YOUR DATA
# ==========================================
# Change this to the actual path of a SMALL sample file in your CSI-Bench folder
# Examples: 'sample_data.npy', 'data/train_001.csv', etc.
file_path = 'your_sample_file_here.npy'  # <--- UPDATE THIS LINE

print(f"🔍 Inspecting: {file_path}")

# ==========================================
# 2. SMART LOADER (Handles .npy or .csv)
# ==========================================
if file_path.endswith('.npy'):
    # Load NumPy array
    data = np.load(file_path)
elif file_path.endswith('.csv'):
    # Load CSV and keep only numeric columns
    df = pd.read_csv(file_path)
    data = df.select_dtypes(include=[np.number]).values
else:
    raise ValueError("Unsupported file type. Please use .npy or .csv")

print(f"✅ Success! Data shape is: {data.shape}")
print("   (Shape format is typically: [Time_Packets, Antennas, Subcarriers] OR [Time_Packets, Subcarriers])")

# ==========================================
# 3. PREPARE DATA FOR PLOTTING
# ==========================================
# CSI data is often 3D: (Time, Antennas, Subcarriers). 
# We need 2D: (Time, Subcarriers). Let's grab the first antenna and take the magnitude.
if len(data.shape) == 3:
    # Take magnitude (absolute value) of the first antenna's complex data
    csi_to_plot = np.abs(data[:, 0, :])
else:
    # Already 2D, just use it
    csi_to_plot = np.abs(data)

# Limit to first 150 time steps so the plot is readable
csi_to_plot = csi_to_plot[:150, :]

# ==========================================
# 4. VISUALIZE THE "RADAR SNAPSHOT"
# ==========================================
plt.figure(figsize=(10, 5))
plt.imshow(csi_to_plot.T, aspect='auto', cmap='magma', origin='lower',
           extent=[0, csi_to_plot.shape[0], 1, csi_to_plot.shape[1]])

plt.title(f"WiFi CSI Snapshot: {os.path.basename(file_path)}", color='white', fontsize=14, fontweight='bold')
plt.xlabel("Time (Packet Index)", color='gray', fontsize=12)
plt.ylabel("Subcarrier Index", color='gray', fontsize=12)

# Make background dark for that sci-fi feel
plt.gca().set_facecolor('#1a1a1a')
plt.gcf().set_facecolor('#1a1a1a')
plt.tick_params(colors='gray')

plt.colorbar(label='Signal Amplitude')
plt.tight_layout()
plt.show()