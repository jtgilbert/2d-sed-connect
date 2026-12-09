# 2d-sed-connect
2-Dimension sediment connectivity framework

Steps:
- Run hydro analyses on DEM and extract a drainage network.
- Use network tools to segment and attribute it, and add topology.

For hillslope-channel connectivity:
- Rasterize the bankfull network and use it as input for debris flow function (debris flows must reach channel to 'count'). Buffer by bankfull channel + DEM resolution to 'exaggerate' it a bit and ensure connection with steep hillslopes.
- Run the debris flow function
  - Paths are counted only when they reach a channel; flows that run out of energy between cells stop before the next cell.
- Combine the debris flow outputs and the rasterized channel into a single raster 'destination' file to use as an input to the hsca function (make a function for this?).
- Run the hsca function to find the hillslope areas connected to debris flow paths and channels (using d-infinity flow direction).
- (I THINK) merge the hsca and destination (or maybe just debris flow?) rasters to come up with the total connected area (via debris flows). (Could use the same combine raster function to produce this.)