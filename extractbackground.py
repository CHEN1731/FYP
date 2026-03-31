import cv2
import numpy as np
import os

#folder locations
INPUT_FOLDER = 'd:/NTU/Fyp/data/Multimap/Eunos_44/20250310' #change location one by one
OUTPUT_FOLDER = 'd:/NTU/Fyp/data/Extractedmap/Eunos_44/20250310'
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# --- HSV RANGES (OpenCV: H in [0,179], S,V in [0,255]) ---
lower_dark_red = np.array([160, 100, 50])
upper_dark_red = np.array([180, 255, 120])
lower_red = np.array([0, 100, 100])
upper_red = np.array([10, 255, 255])
lower_yellow = np.array([15, 100, 100])
upper_yellow = np.array([25, 255, 255])
lower_green = np.array([40, 50, 50])
upper_green = np.array([85, 255, 255])
# Store colors and their names in a list for easy looping

# --- remove noise ---
def remove_small_noise(mask, min_area=50):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean_mask = np.zeros_like(mask)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] > min_area:
            clean_mask[labels == i] = 255
    return clean_mask

# --- BATCH PROCESSING LOOP ---
all_files = os.listdir(INPUT_FOLDER)
print(f"Found {len(all_files)} files. Starting processing...")

for filename in all_files:
    if filename.endswith((".png", ".jpg", ".jpeg")):
        input_path = os.path.join(INPUT_FOLDER, filename)
        image = cv2.imread(input_path)

        if image is None:
            continue

        hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # 1. Create masks
        mask_dark_red = cv2.inRange(hsv_image, lower_dark_red, upper_dark_red)
        mask_red = cv2.inRange(hsv_image, lower_red, upper_red)
        mask_yellow = cv2.inRange(hsv_image, lower_yellow, upper_yellow)
        mask_green = cv2.inRange(hsv_image, lower_green, upper_green)

        # 2. Combine masks
        combined_mask = cv2.bitwise_or(mask_dark_red, mask_red)
        combined_mask = cv2.bitwise_or(combined_mask, mask_yellow)
        combined_mask = cv2.bitwise_or(combined_mask, mask_green)

        #3.  (Clean speckles)
        clean_mask = remove_small_noise(combined_mask, min_area=20)

        # 4. Fill Gaps (Morphological Closing)
        kernel = np.ones((5,5), np.uint8)
        filled_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel)

        # 5. Apply mask to original image
        result = cv2.bitwise_and(image, image, mask=filled_mask)

        #6. Post-process Gray Removal
        result_hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV)
        s_channel = result_hsv[:, :, 1] 
        v_channel = result_hsv[:, :, 2] 
        is_gray = (s_channel < 60) & (v_channel > 0) #definition 
        # become black background
        result[is_gray] = [0, 0, 0]

        # 7. Save
        output_filename = f"masked_{filename}"
        output_path = os.path.join(OUTPUT_FOLDER, output_filename)
        cv2.imwrite(output_path, result)
        
        # print(f"Processed {filename}")

print("--- Batch processing complete! ---")
