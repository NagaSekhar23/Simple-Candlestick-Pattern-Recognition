import cv2
import numpy as np
import os

print("--- Running Script 2: analyze_chart_spinningtop.py ---")

# --- Configuration ---
CHART_FILE = os.path.join('charts', 'aapl_chart_color.png')
OUTPUT_FILE = os.path.join('charts', 'aapl_chart_patterns_spinningtop.png')

# Pattern settings
# A "Spinning Top" is a candle with a small body
SPINNING_TOP_MAX_BODY_H = 8  # <-- Use 8 pixels as our definition

def load_chart_image(filename):
    """Loads the chart image from the file."""
    print(f"Loading chart image from {filename}...")
    image = cv2.imread(filename)
    if image is None:
        raise FileNotFoundError(f"Could not load image. Make sure '{filename}' exists.")
    
    print("Image loaded successfully.")
    return image

def analyze_image_for_patterns(image):
    """Analyzes the chart image, draws detections, and returns the new image."""
    print("Analyzing image for candlestick patterns...")
    output_image = image.copy() # Create a copy to draw on
    
    # --- Color definitions (BGR) ---
    lower_green = np.array([0, 100, 0])
    upper_green = np.array([50, 255, 50])
    lower_red = np.array([0, 0, 100])
    upper_red = np.array([50, 50, 255])

    # --- Masks ---
    mask_green = cv2.inRange(image, lower_green, upper_green)
    mask_red = cv2.inRange(image, lower_red, upper_red)

    # --- Find all bodies (contours) ---
    def get_components(mask):
        """Finds all separate shapes in a mask and returns their bounding boxes."""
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
    
    print(f"Found {len(all_bodies)} total candle bodies.")

    # --- Generate signals and draw on image ---
    patterns_found = 0
    for body in all_bodies:
        body_h = body['h']
        
        # --- THIS IS THE ONLY CHANGE ---
        # Pattern logic: Is it a Spinning Top?
        if body_h <= SPINNING_TOP_MAX_BODY_H:
            patterns_found += 1
            # Draw a yellow circle on the output image
            cv2.circle(
                output_image,
                (body['cx'], body['cy']), # Center of the body
                10,                      # Radius of circle
                (0, 255, 255),           # Yellow color
                2                        # Thickness
            )

    print(f"Found and marked {patterns_found} Spinning Top patterns.")
    return output_image

# --- Main execution ---
if __name__ == "__main__":
    try:
        chart_image = load_chart_image(CHART_FILE)
        annotated_image = analyze_image_for_patterns(chart_image)
        
        # Save the final image with detections
        cv2.imwrite(OUTPUT_FILE, annotated_image)
        print(f"--- Successfully saved pattern detection image to {OUTPUT_FILE} ---")
        
    except Exception as e:
        print(f"\n--- AN ERROR OCCURRED ---")
        print(f"Error details: {e}")