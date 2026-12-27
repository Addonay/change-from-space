"""The Sentinel-2 bands the model sees.

OSCD ships all 13 bands, but the L2A archive we run on has no B10 (cirrus), and the
three 60 m bands (B01, B09, B10) carry little about buildings. We keep the ten bands at
10 m and 20 m, resampled to the 10 m grid.
"""

BANDS = ("B02", "B03", "B04", "B08", "B05", "B06", "B07", "B8A", "B11", "B12")
TEN_M = {"B02", "B03", "B04", "B08"}
RGB = ("B04", "B03", "B02")

IDX = {b: i for i, b in enumerate(BANDS)}

# Scene classification (SCL) classes we trust as clear ground.
# 4 vegetation, 5 not vegetated, 6 water, 7 unclassified, 11 snow.
# Dropped: 0 no data, 1 saturated, 2 dark area, 3 cloud shadow, 8-9 cloud, 10 cirrus.
SCL_CLEAR = (4, 5, 6, 7, 11)
