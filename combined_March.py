import cv2
import numpy as np
import pandas as pd
import glob
import os
import shutil
import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial import distance

# ==========================================
# PART 1: CONFIGURATION
# ==========================================
REGIONS_CONFIG = {
    "Eunos": r"d:/NTU/Fyp/data/Extractedmap/Eunos_44", #change location or add on location
}
FINAL_OUTPUT_FILE = r"d:/NTU/Fyp/data/Event/Final_Events_Eunos.xlsx"
BASE_VIS_FOLDER = r"d:/NTU/Fyp/data/Trackedmap"

# --- Definition ---
TIME_INTERVAL_MINUTES = 5   
DEFINITION_MIN_AREA = 25    
MAX_TRACK_DISTANCE = 105    
# Spatial independence threshold: blobs within 100 px are merged as one congestion zone
SPATIAL_MERGE_DIST = 100 
# Temporal independence threshold: events with gaps < 15 min are stitched as one event
TEMPORAL_MERGE_GAP = 15 
# Minimum duration threshold: events < 10 min are treated as noise and discarded
MIN_DURATION_THRESHOLD = 10

# Google Maps Zoom 15 @ Singapore ---
# Google Maps Mercator Projection 
#  distance ~4.773 米/像素
METERS_PER_PIXEL = 4.773  
# area ~22.78 平方米/像素
AREA_CONVERSION = METERS_PER_PIXEL ** 2 

# HSV 颜色
GREEN_L = np.array([35, 50, 50]);   GREEN_H = np.array([100, 255, 255])
YELLOW_L = np.array([15, 50, 50]);  YELLOW_H = np.array([35, 255, 255]) 
RED_L1 = np.array([0, 50, 50]);     RED_H1 = np.array([10, 255, 255])
RED_L2 = np.array([170, 50, 50]);   RED_H2 = np.array([180, 255, 255])

# ==========================================
# HELPER: Spatial Merge Function
# ==========================================
def merge_nearby_rects(rects, areas, types, threshold=100):
    if not rects: return [], [], []
    merged_rects = []
    merged_areas = []
    merged_types = []
    used = [False] * len(rects)
    
    for i in range(len(rects)):
        if used[i]: continue
        x1, y1, w1, h1 = rects[i]
        current_cluster = [i]
        used[i] = True
        
        min_x, min_y = x1, y1
        max_x, max_y = x1 + w1, y1 + h1
        total_area = areas[i]
        type_score = 1 if types[i] == "Severe (Red)" else 0
        
        for j in range(i + 1, len(rects)):
            if used[j]: continue
            x2, y2, w2, h2 = rects[j]
            cx1, cy1 = x1 + w1//2, y1 + h1//2
            cx2, cy2 = x2 + w2//2, y2 + h2//2
            
            dist = np.sqrt((cx1-cx2)**2 + (cy1-cy2)**2)
            if dist < threshold:
                used[j] = True
                min_x = min(min_x, x2); min_y = min(min_y, y2)
                max_x = max(max_x, x2 + w2); max_y = max(max_y, y2 + h2)
                total_area += areas[j]
                type_score += (1 if types[j] == "Severe (Red)" else 0)
        
        new_w = max_x - min_x
        new_h = max_y - min_y
        merged_rects.append((min_x, min_y, new_w, new_h))
        merged_areas.append(total_area)
        final_type = "Severe (Red)" if type_score >= (len(current_cluster)/2) else "Moderate (Yellow)"
        merged_types.append(final_type)
        
    return merged_rects, merged_areas, merged_types

# ==========================================
# PART 2: TRACKER (with drift and origin tracking)
# ==========================================
class LifecycleTracker:
    def __init__(self, maxDist=50):
        self.nextObjectID = 0
        self.objects = {} 
        self.object_props = {} 
        self.disappeared = {} 
        self.finished_events = [] 
        self.maxDist = maxDist
        self.maxDisappear = 2 

    def update(self, rects, areas, types, frame_time_min):
        if len(rects) == 0:
            for objectID in list(self.disappeared.keys()):
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.maxDisappear:
                    self.deregister(objectID)
            return self.objects

        inputCentroids = np.zeros((len(rects), 2), dtype="int")
        for (i, (startX, startY, w, h)) in enumerate(rects):
            inputCentroids[i] = (int(startX + w/2.0), int(startY + h/2.0))

        if len(self.objects) == 0:
            for i in range(0, len(inputCentroids)): 
                self.register(inputCentroids[i], areas[i], types[i], frame_time_min)
            return self.objects

        objectIDs = list(self.objects.keys())
        objectCentroids = list(self.objects.values())
        D = distance.cdist(np.array(objectCentroids), inputCentroids)
        
        used_old = set()
        used_new = set()

        rows = D.min(axis=1).argsort()
        for row in rows:
            if row in used_old: continue
            col = D[row].argmin()
            if col in used_new: continue
            if D[row, col] > self.maxDist: continue

            objectID = objectIDs[row]
            self.objects[objectID] = inputCentroids[col]
            self.disappeared[objectID] = 0
            
            props = self.object_props[objectID]
            if types[col] != props['current_state']:
                props['state_history'].append(types[col])
                props['current_state'] = types[col]
            
            if areas[col] > props['max_size']: props['max_size'] = areas[col]
            props['last_seen'] = frame_time_min
            props['last_centroid'] = inputCentroids[col] # new location
            used_old.add(row)
            used_new.add(col)

        for row in range(len(objectIDs)):
            if row not in used_old:
                objectID = objectIDs[row]
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.maxDisappear:
                    self.deregister(objectID)

        for col in range(len(inputCentroids)):
            if col not in used_new:
                self.register(inputCentroids[col], areas[col], types[col], frame_time_min)
        
        return self.objects

    def register(self, centroid, area, c_type, start_time):
        self.objects[self.nextObjectID] = centroid
        self.disappeared[self.nextObjectID] = 0
        self.object_props[self.nextObjectID] = {
            'start_time': start_time,
            'last_seen': start_time,
            'max_size': area,
            'current_state': c_type,
            'state_history': [c_type],
            'start_centroid': centroid, # born point
            'last_centroid': centroid   # last point
        }
        self.nextObjectID += 1

    def deregister(self, objectID):
        props = self.object_props[objectID]
        duration = props['last_seen'] - props['start_time'] + TIME_INTERVAL_MINUTES
        
        # drift distance (Start vs End)
        start_pt = props['start_centroid']
        end_pt = props['last_centroid']
        drift = np.sqrt((start_pt[0] - end_pt[0])**2 + (start_pt[1] - end_pt[1])**2)
        
        # actual area
        real_area_m2 = props['max_size'] * AREA_CONVERSION

        self.finished_events.append({
            'Event_ID': objectID,
            'Start_Time': props['start_time'],
            'Start_Time_HM': minutes_to_hhmm(props['start_time']),
            'End_Time': props['last_seen'],
            'End_Time_HM': minutes_to_hhmm(props['last_seen']),
            'Duration': duration,
            'Max_Size_Px': props['max_size'],       # original pixel area
            'Max_Size_M2': round(real_area_m2, 2),  # actual area
            'Spatial_Drift': drift,               # drift
            'Centroid_X': end_pt[0],
            'Centroid_Y': end_pt[1],
            'Lifecycle_Flow': " -> ".join(props['state_history'])
        })
        del self.objects[objectID]
        del self.disappeared[objectID]
        del self.object_props[objectID]

# ==========================================
# HELPER: Temporal Independence & Classification Logic
# ==========================================
def classify_congestion(duration, drift):
    """Classify congestion event based on duration and spatial drift."""
    if duration <= 15:
        return "Short-term Incident" #suddenly
    elif drift > 150: 
        return "Moving Congestion"   # wave
    else:
        return "Recurrent Bottleneck" # fixed

def enforce_temporal_independence(events_list, time_gap_threshold=15, dist_threshold=100):
    if not events_list: return []
    events_list.sort(key=lambda x: x['Start_Time'])
    merged_events = []
    
    if len(events_list) > 0:
        current_event = events_list[0]
        
        for i in range(1, len(events_list)):
            next_event = events_list[i]
            
            time_gap = next_event['Start_Time'] - current_event['End_Time']
            dist = np.sqrt((current_event['Centroid_X'] - next_event['Centroid_X'])**2 + 
                           (current_event['Centroid_Y'] - next_event['Centroid_Y'])**2)
            
            if 0 < time_gap <= time_gap_threshold and dist <= dist_threshold:
                current_event['End_Time'] = max(current_event['End_Time'], next_event['End_Time'])
                current_event['Duration'] = current_event['End_Time'] - current_event['Start_Time'] + TIME_INTERVAL_MINUTES
                
                current_event['Max_Size_Px'] = max(current_event['Max_Size_Px'], next_event['Max_Size_Px'])
                current_event['Max_Size_M2'] = max(current_event['Max_Size_M2'], next_event['Max_Size_M2'])

                current_event['Spatial_Drift'] = max(current_event['Spatial_Drift'], next_event['Spatial_Drift'])
                current_event['Lifecycle_Flow'] += " -> (Gap) -> " + next_event['Lifecycle_Flow']
            else:
                merged_events.append(current_event)
                current_event = next_event
        merged_events.append(current_event)
    return merged_events

def minutes_to_hhmm(minutes):
    h = minutes // 60
    m = minutes % 60
    return f"{h:02d}:{m:02d}"
# ==========================================
# PART 3: MAIN LOOP
# ==========================================
all_independent_events = []
global_daily_stats = [] 

print(f"🚀 start")
for area_name, area_root_path in REGIONS_CONFIG.items():
    if not os.path.exists(area_root_path): continue
    
    date_folders = sorted([f for f in os.listdir(area_root_path) if os.path.isdir(os.path.join(area_root_path, f))])
    
    for date_str in date_folders:
        full_path = os.path.join(area_root_path, date_str)
        try:
            dt_obj = datetime.datetime.strptime(date_str, "%Y%m%d") 
            day_type = "Weekend" if dt_obj.weekday() >= 5 else "Weekday"
        except: continue

        day_vis_folder = os.path.join(BASE_VIS_FOLDER, area_name, date_str)
        if os.path.exists(day_vis_folder): shutil.rmtree(day_vis_folder)
        os.makedirs(day_vis_folder, exist_ok=True)
        
        tracker = LifecycleTracker(maxDist=MAX_TRACK_DISTANCE)
        image_files = sorted(glob.glob(os.path.join(full_path, "*.png")))
        
        for idx, img_path in enumerate(image_files):
            filename = os.path.basename(img_path)
            try:
                time_str = filename.split('_')[-1].split('.')[0]
                hour = int(time_str[:2])
                minute = int(time_str[2:])
                relative_time_min = hour * 60 + minute
            except:
                relative_time_min = idx * TIME_INTERVAL_MINUTES
                print(f"⚠️ fail：{filename}，use fallback")

            img = cv2.imread(img_path)
            if img is None: continue
            vis_img = img.copy()
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            
            # Global Ratio
            mask_red_raw = cv2.bitwise_or(cv2.inRange(hsv, RED_L1, RED_H1), cv2.inRange(hsv, RED_L2, RED_H2))
            mask_yellow_raw = cv2.inRange(hsv, YELLOW_L, YELLOW_H)
            mask_green_raw = cv2.inRange(hsv, GREEN_L, GREEN_H)
            
            px_red = cv2.countNonZero(mask_red_raw)
            px_total = px_red + cv2.countNonZero(mask_yellow_raw) + cv2.countNonZero(mask_green_raw)
            congestion_ratio = px_red / px_total if px_total > 0 else 0
            
            global_daily_stats.append({
                'Area': area_name,
                'Date': date_str,
                'Time_Min': relative_time_min,
                'Time': minutes_to_hhmm(relative_time_min),
                'Total_Road_Px': px_total,
                'Red_Px': px_red,
                'Congestion_Ratio': congestion_ratio
            })

            # --- tracker logic ---
            mask_combined = cv2.bitwise_or(mask_red_raw, mask_yellow_raw)
            contours, _ = cv2.findContours(mask_combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            raw_rects = []
            raw_areas = []
            raw_types = []
            
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > DEFINITION_MIN_AREA:
                    x, y, w, h = cv2.boundingRect(cnt)
                    c_mask = np.zeros(mask_combined.shape, dtype="uint8")
                    cv2.drawContours(c_mask, [cnt], -1, 255, -1)
                    r_p = cv2.countNonZero(cv2.bitwise_and(mask_red_raw, mask_red_raw, mask=c_mask))
                    y_p = cv2.countNonZero(cv2.bitwise_and(mask_yellow_raw, mask_yellow_raw, mask=c_mask))
                    c_type = "Severe (Red)" if r_p >= y_p else "Moderate (Yellow)"
                    
                    raw_rects.append((x, y, w, h))
                    raw_areas.append(area)
                    raw_types.append(c_type)
            
            merged_rects, merged_areas, merged_types = merge_nearby_rects(raw_rects, raw_areas, raw_types, threshold=SPATIAL_MERGE_DIST)
            objects = tracker.update(merged_rects, merged_areas, merged_types, relative_time_min)
            
            # draw red box 
            for i, (x, y, w, h) in enumerate(merged_rects):
                color = (0, 0, 255) if merged_types[i] == "Severe (Red)" else (0, 255, 255)
                cv2.rectangle(vis_img, (x, y), (x+w, y+h), color, 2)
            for objID, centroid in objects.items():
                cv2.putText(vis_img, f"{objID}", (centroid[0], centroid[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.imwrite(os.path.join(day_vis_folder, f"tracked_{filename}"), vis_img)

        # result
        for objID in list(tracker.objects.keys()):
            tracker.deregister(objID)
            
        # --- classification ---
        day_raw_events = tracker.finished_events
        day_cleaned_events = enforce_temporal_independence(day_raw_events, 
                                                           time_gap_threshold=TEMPORAL_MERGE_GAP, 
                                                           dist_threshold=SPATIAL_MERGE_DIST)
        
        for event in day_cleaned_events:
            if event['Duration'] >= MIN_DURATION_THRESHOLD:
                # category
                event['Congestion_Type'] = classify_congestion(event['Duration'], event['Spatial_Drift'])
                event['Area'] = area_name
                event['Date'] = date_str
                event['Day_Type'] = day_type
                all_independent_events.append(event)
            
    print(f"✅ {area_name} success")

# ==========================================
# PART 4: SAVE OUTPUT
# ==========================================
df_events = pd.DataFrame(all_independent_events)
df_stats = pd.DataFrame(global_daily_stats)
        
if not df_events.empty:
    with pd.ExcelWriter(FINAL_OUTPUT_FILE) as writer:
        # Sheet 1: Congestion events (include Type, Drift, Severity_Px, Severity_M2)
        df_events.to_excel(writer, sheet_name='Independent_Events', index=False)
        
        # Sheet 2: Overall condition (Congestion Ratio)
        df_stats.to_excel(writer, sheet_name='Daily_Global_Stats', index=False)
        
        # Sheet 3: Summary 
        summary = df_events.groupby(['Area', 'Day_Type', 'Congestion_Type']).agg(
            Total_Events=('Event_ID', 'count'),
            Avg_Severity_Px=('Max_Size_Px', 'mean'),
            Avg_Severity_M2=('Max_Size_M2', 'mean'), # actual area
            Avg_Duration=('Duration', 'mean')
        ).reset_index()
        summary.to_excel(writer, sheet_name='Type_Summary', index=False)
        
    print(f"🎉 success analysis！Excel save: {FINAL_OUTPUT_FILE}")
else:
    print("⚠️ no result")