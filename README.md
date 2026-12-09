# Assam flood map (2D)

Top view of all 35 Assam districts: Sentinel-2 ground, land cover (ESA WorldCover 2021, or our Sentinel-2 crop model where it exists) and Sentinel-1 radar flood depth (FwDET on FABDEM 30 m) day by day through the 2022 monsoon. MODEL output, not official.

- `build_state.py` stitches the district packages of the 3D/4D twin (themonkkey/assam-twin, themonkkey/assam-25d-data) into one Web Mercator image per layer (`data/`).
- `index.html` shows the state images; zoomed in, each district's own 30 m grids load from assam-25d-data.
- Click a district to open the same place in the 3D/4D twin.
