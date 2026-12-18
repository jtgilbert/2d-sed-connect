# 2d-sed-connect
2-Dimension sediment connectivity framework

Steps:
- Run hydro analyses on DEM and extract a drainage network.
- Use network tools to segment and attribute it, and add topology. (In order to find GSDs you need the flow_scale field; because it uses a 10m DEMs there's always errors in those output attributes that need manually fixed.)

For hillslope-channel connectivity:
- Data prep: (*tip: if you save you're resampled DEM to a specific 'connectivity' directory, all of the other intermediate rasters will be saved there as well)
  - Resample DEM to desired resolution
  - Run hydro_analysis script using both D8 and Dinf algorithms.
  - Create a drainage area raster from the flow accumulation raster generated.
  - Extract a network from the drainage_area (or D8 flow accumulation raster). Use the network tools repo to segment the network to desired length, and attribute it with topology attributes, drainage area, slope, width (0.177 * A^0.397 * P^0.453; this requires estimate of P from PRISM) and flow scaling.
  - Buffer the channel network (by width field), and convert to raster with resolution and extent of DEM.
  - Rasterize the channel network where the pixel value is the ID of each reach.

- Run the hillslope_connectivity script to find connected hillslopes, their areas, and the channel network segments they are connected to.

For channel network connectivity:


For sediment cascade analysis:

