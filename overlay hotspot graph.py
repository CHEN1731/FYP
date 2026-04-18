import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from PIL import Image

# ============================================================
# 你需要改这两个路径
# ============================================================
SCREENSHOT_PATH = r"d:\NTU\Fyp\data\Multimap\YiuChuKang_23\20250321\0008.png"   # 原始截图（或masked后的）
EXCEL_PATH      = r"d:\NTU\Fyp\data\Event\Final_Events_YiuChuKang.xlsx"    # 对应region的Excel
REGION_NAME     = "Yio Chu Kang"                  # 用于标题
OUTPUT_PATH     = f"{REGION_NAME}_KDE_overlay.png"

# ============================================================
# 1. 读取原图
# ============================================================
img = Image.open(SCREENSHOT_PATH)
img_array = np.array(img)
h, w = img_array.shape[:2]

# ============================================================
# 2. 读取Excel，筛选Recurrent Bottleneck的centroid
# ============================================================
df = pd.read_excel(EXCEL_PATH, sheet_name="Independent_Events")
rb = df[df["Congestion_Type"] == "Recurrent Bottleneck"]

# 你的Excel里centroid列名可能是这些，根据实际情况改
# 常见的列名：Centroid_X / Centroid_Y 或 Start_X / Start_Y
cx = rb["Centroid_X"].values
cy = rb["Centroid_Y"].values

# ============================================================
# 3. 画图：原图当底 + KDE叠加
# ============================================================
fig, ax = plt.subplots(figsize=(12, 8))

# 底图：原始截图
ax.imshow(img_array, extent=[0, w, h, 0], aspect='auto')

# KDE计算
xy = np.vstack([cx, cy])
kde = gaussian_kde(xy, bw_method=0.15)  # bw_method控制平滑度，可调

# 生成网格
xx, yy = np.meshgrid(np.linspace(0, w, 300), np.linspace(0, h, 300))
zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)

# 叠加KDE热力图，alpha控制透明度
ax.contourf(xx, yy, zz, levels=15, cmap="Reds", alpha=0.45) # can change

# 散点（可选，去掉这行就只有热力没有点）
ax.scatter(cx, cy, s=3, c="black", alpha=0.3, zorder=5) #can change

ax.set_xlim(0, w)
ax.set_ylim(h, 0)  # Y轴翻转，让图片方向正确
ax.set_xlabel("Map X Coordinate")
ax.set_ylabel("Map Y Coordinate")
ax.set_title(f"Spatial Hotspot Density of Recurrent Bottlenecks — {REGION_NAME}")

plt.tight_layout()
plt.savefig(OUTPUT_PATH, dpi=200, bbox_inches="tight")
plt.show()

print(f"Saved to {OUTPUT_PATH}")