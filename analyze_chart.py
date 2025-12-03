import cv2
import numpy as np
import os

# --- Configuration ---
DOJI_MAX_BODY_H = 2  # Max height for a Doji

print("Loading color chart image for analysis...")
chart_file = os.path.join('charts', 'aapl_chart_color.png')
image = cv2.imread(chart_file)
output_image = image.copy() 

if image is None:
    print(f"Error: Could not load image from {chart_file}")
    exit()

# --- 1. Define Color Ranges (BGR) ---
lower_green = np.array([0, 100, 0])
upper_green = np.array([50, 255, 50])
lower_red = np.array([0, 0, 100])
upper_red = np.array([50, 50, 255])

# --- 2. Create Masks ---
mask_green = cv2.inRange(image, lower_green, upper_green)
mask_red = cv2.inRange(image, lower_red, upper_red)

# --- 3. Get all component bounding boxes ---
def get_components(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    components = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        components.append({
            'x': x, 'y': y, 'w': w, 'h': h,
            'cx': x + w // 2, # Center x
            'cy': y + h // 2  # Center y
        })
    return components

up_bodies = get_components(mask_green)
down_bodies = get_components(mask_red)
all_bodies = sorted(up_bodies + down_bodies, key=lambda k: k['x']) 

print(f"Found {len(all_bodies)} total bodies.")

# --- 4. Re-assemble Candles and Analyze ---
dojis_found = 0

for body in all_bodies:
    body_h = body['h']
    
    # --- 5. Pattern Recognition Logic (Doji) ---
    if body_h <= DOJI_MAX_BODY_H:
        dojis_found += 1
        cv2.circle(
            output_image,
            (body['cx'], body['cy']), 
            10,                      
            (0, 255, 255),           # Yellow color
            2                        
        )

# --- 6. Save the Result ---
output_file = os.path.join('charts', 'aapl_chart_patterns.png')
cv2.imwrite(output_file, output_image)

print(f"\nFound {dojis_found} Dojis.")
print(f"--- Successfully saved pattern image to {output_file} ---")