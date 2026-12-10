import scipy.io as sio
import numpy as np

# Load the .mat file (change 'widar3_data.mat' to your actual filename)
data = sio.loadmat('widar3_data.mat')

# Extract CSI data - the key name varies by dataset, try 'csi_data', 'data', or 'CSI'
# This assumes shape: (num_packets, num_antennas, num_subcarriers)
csi_raw = data['csi_data']  # Adjust key name based on dataset

# Take amplitude from first antenna, shape becomes (time, subcarriers)
csi_amplitude = np.abs(csi_raw[:, 0, :])

# Now feed csi_amplitude into the visualizer!