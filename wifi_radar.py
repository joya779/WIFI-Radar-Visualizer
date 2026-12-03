import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# ==========================================
# 1. SIMULATE REALISTIC WIFI CSI DATA
# ==========================================
# Imagine a 20MHz WiFi channel with 30 subcarriers (like an ESP32 or Intel 5300)
num_subcarriers = 30
num_frames = 200  # Time steps (like frames in a video)

# Create a grid to hold our CSI Amplitude data
csi_data = np.zeros((num_frames, num_subcarriers))

#note: Base ambient noise (the room is empty, slight static), change scale to 0.2
noise = np.random.normal(loc=1.0, scale=0.05, size=(num_frames, num_subcarriers))
csi_data += noise

# SIMULATE A PERSON WALKING IN AT FRAME 60, LEAVING AT FRAME 140
# When a human moves, they scatter WiFi waves, causing "ripples" 
# that shift across different subcarriers (Doppler effect).
for frame in range(60, 140):
    # The "person" moves, shifting the interference peak across subcarriers
    movement_progress = (frame - 60) / 80.0  
    peak_subcarrier = int(5 + movement_progress * 20)  # Moves from subcarrier 5 to 25
    
    # Add a "ripple" of signal disruption at this location
    for sc in range(num_subcarriers):
        distance_from_peak = abs(sc - peak_subcarrier)
        if distance_from_peak < 8:
            # The closer to the peak, the stronger the disruption
            disruption = 0.8 * np.exp(- (distance_from_peak ** 2) / 8.0)
            # Add some random fluctuation to make it look like real RF noise
            csi_data[frame, sc] += disruption + np.random.normal(0, 0.1)

# ==========================================
# 2. BUILD THE RADAR VISUALIZER
# ==========================================
fig, ax = plt.subplots(figsize=(10, 6))
fig.patch.set_facecolor('#1a1a1a') # Dark background for sci-fi feel
ax.set_facecolor('#1a1a1a')

#note: We will update this image in real-time
radar_display = ax.imshow(np.zeros((num_subcarriers, 1)), 
                          aspect='auto', 
                          cmap='jet', # 'magma', 'coolwarm' or 'jet' looks very sci-fi
                          vmin=0.5, vmax=2.5,
                          extent=[0, num_frames, 1, num_subcarriers],
                          origin='lower')

# Formatting the radar screen
ax.set_title("📡 LIVE WiFi CSI RADAR: Waiting for activity...", 
             color='white', fontsize=14, fontweight='bold')
ax.set_xlabel("Time (Packets Received)", color='gray', fontsize=12)
ax.set_ylabel("WiFi Subcarrier Index", color='gray', fontsize=12)
ax.tick_params(colors='gray')

# Add a status text that updates
status_text = ax.text(10, 25, "STATUS: ROOM EMPTY", color='lime', fontsize=12, fontweight='bold')

# ==========================================
# 3. ANIMATION LOOP
# ==========================================
def update(frame_idx):
    # Grab the data up to the current frame
    current_data = csi_data[:frame_idx+1, :].T  # Transpose for correct orientation
    
    # Update the radar image
    radar_display.set_array(current_data)
    
    # Update the title and status based on what's happening
    if 60 <= frame_idx <= 140:
        ax.set_title("📡 LIVE WiFi CSI RADAR: ⚠️ MOTION DETECTED ⚠️", 
                     color='#ff4444', fontsize=14, fontweight='bold')
        status_text.set_text("STATUS: HUMAN PRESENCE DISRUPTING SIGNAL")
        status_text.set_color('red')
    else:
        ax.set_title("📡 LIVE WiFi CSI RADAR: Scanning...", 
                     color='white', fontsize=14, fontweight='bold')
        status_text.set_text("STATUS: ROOM EMPTY")
        status_text.set_color('lime')
        
    return radar_display, status_text

# Create the animation (interval=50ms makes it play at ~20 frames per second)
ani = animation.FuncAnimation(fig, update, frames=num_frames, interval=50, blit=False)

plt.tight_layout()
plt.show()