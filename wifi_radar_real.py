import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# ==========================================
# 1. LOAD REAL CSV DATA
# ==========================================
# Replace this with the actual path to your downloaded CSV file
# file_path = 'data/002.csv' 
file_path = 'data/archive/Multitask/HumanActivityRecognition/metadata/sample_metadata.csv'

print("Loading data... (this might take a few seconds for large files)")
try:
    # Load the CSV. We assume rows are time steps, columns are subcarriers.
    # If your CSV has a header or label column, we drop it.
    df = pd.read_csv(file_path)
    
    # Convert to numpy array and take only numeric values
    csi_amplitude = df.select_dtypes(include=[np.number]).values
    
    # Limit to first 200 frames so the animation isn't 10 minutes long
    csi_amplitude = csi_amplitude[:200, :]
    print(f"Successfully loaded data shape: {csi_amplitude.shape}")
    
except FileNotFoundError:
    print(f"❌ Error: Could not find '{file_path}'.")
    print("Please download a CSV from Kaggle and update the file_path variable.")
    # Fallback to dummy data so the script still runs and shows you the UI
    csi_amplitude = np.random.normal(1.0, 0.1, (200, 30))

# ==========================================
# 2. BUILD THE RADAR VISUALIZER
# ==========================================
num_frames, num_subcarriers = csi_amplitude.shape

fig, ax = plt.subplots(figsize=(10, 6))
fig.patch.set_facecolor('#1a1a1a')
ax.set_facecolor('#1a1a1a')

radar_display = ax.imshow(np.zeros((num_subcarriers, 1)), 
                          aspect='auto', 
                          cmap='magma', 
                          vmin=np.percentile(csi_amplitude, 10), # Auto-scale to data
                          vmax=np.percentile(csi_amplitude, 90),
                          extent=[0, num_frames, 1, num_subcarriers],
                          origin='lower')

ax.set_title("📡 LIVE WiFi CSI RADAR: Loading real data...", color='white', fontsize=14, fontweight='bold')
ax.set_xlabel("Time (Packets)", color='gray', fontsize=12)
ax.set_ylabel("Subcarrier Index", color='gray', fontsize=12)
ax.tick_params(colors='gray')

def update(frame_idx):
    current_data = csi_amplitude[:frame_idx+1, :].T
    radar_display.set_array(current_data)
    
    # Simple heuristic: if the mean amplitude spikes, call it "motion"
    current_mean = np.mean(current_data)
    baseline_mean = np.mean(csi_amplitude[:20, :]) # First 20 frames as baseline
    
    if current_mean > baseline_mean * 1.2:
        ax.set_title("📡 LIVE WiFi CSI RADAR: ⚠️ MOTION DETECTED ⚠️", color='#ff4444', fontsize=14, fontweight='bold')
    else:
        ax.set_title("📡 LIVE WiFi CSI RADAR: Scanning...", color='white', fontsize=14, fontweight='bold')
        
    return radar_display,

ani = animation.FuncAnimation(fig, update, frames=num_frames, interval=50, blit=False)
plt.tight_layout()
plt.show()