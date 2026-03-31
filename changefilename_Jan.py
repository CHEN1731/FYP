import os
import shutil

SOURCE_ROOT = r"d:/NTU/Fyp/data/original" 
TARGET_ROOT = r"d:/NTU/Fyp/data/Multimap"

GRID_MAPPING = {
    "grid_13": "Yishun_13",
    "grid_22": "ChoaChuKang_22",
    "grid_23": "YioChuKang_23",
    "grid_24": "Punggol_24",
    "grid_32": "BukitBatok_32",
    "grid_33": "Bishan_33",
    "grid_34": "Bedok_34",
    "grid_42": "Clementi_42",
    "grid_43": "DhobyGhaut_43",
    "grid_44": "Eunos_44",
}

print(f"Scanning: {SOURCE_ROOT}")

if not os.path.exists(SOURCE_ROOT):
    print(f"❌ Fail: Recheck: {SOURCE_ROOT}")
    exit()

files_found = 0
files_moved = 0

for root, dirs, files in os.walk(SOURCE_ROOT):
    for file in files:
        #  (Grid_42 vs grid_42)
        filename_lower = file.lower()
        
        # Only Png
        if filename_lower.endswith(".png"):
            files_found += 1
            
            # 1. Extract Grid ID
            # if "Grid_42.png" -> key change "grid_42"
            grid_key = filename_lower.split('.')[0] 
            
            is_debug = files_found < 5 

            if is_debug:
                print(f"\n👀 discover new file: {file}")
                print(f" analyse Key: {grid_key}")

            # 2. check
            if grid_key in GRID_MAPPING:
                area_name = GRID_MAPPING[grid_key]
                
                # 3. find date and time
                # if file location: .../20250310/00-00-22/grid_42.png
                parent_folder = os.path.basename(root) # 00-00-22
                grandparent_folder = os.path.basename(os.path.dirname(root)) # 20250310
                
                if is_debug:
                    print(f"   file location: .../{grandparent_folder}/{parent_folder}/")

                # check date and time
                if len(grandparent_folder) == 8 and grandparent_folder.isdigit():
                    date_folder = grandparent_folder
                    
                    # check time (-)
                    if "-" in parent_folder:
                        try:
                            t_parts = parent_folder.split('-')
                            # extract HHMM
                            new_filename = f"{t_parts[0]}{t_parts[1]}.png"
                            
                            # 4. move
                            target_dir = os.path.join(TARGET_ROOT, area_name, date_folder)
                            os.makedirs(target_dir, exist_ok=True)
                            
                            src_path = os.path.join(root, file)
                            dst_path = os.path.join(target_dir, new_filename)
                            
                            shutil.copy2(src_path, dst_path)
                            files_moved += 1
                            
                            if files_moved % 10 == 0:
                                print(f"✅ success move {files_moved} : {dst_path}")
                                
                        except Exception as e:
                            print(f"⚠️ time wrong: {parent_folder}, wrong: {e}")
                    else:
                        print(f"⚠️ skip '{parent_folder}' fomrat 00-00-22")
              
print("-" * 30)
if files_found == 0:
    print("❌ Result: cannot find any！")
    print("👉 double check？")
elif files_moved == 0:
    print("❌ find but cannot move")
    print("👉 recheck")
else:
    print(f"🎉 success find {files_found} ，move {files_moved} ")