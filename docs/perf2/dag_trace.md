# Traced stage graph (60x40, seed dagtrace, 16823 accesses)

| stage | depends on (stage: owners) |
|---|---|
| assemble | — |
| world_tectonics | — |
| continental_blocks | — |
| macro_elevation | — |
| v2_raster | — |
| sea_level_landmasses | — |
| validate | assemble: project.biomes, project.boundaries, project.config, project.env, project.geometry, project.hist, project.hydro, project.layers, project.plates, project.terrain, project.topo<br>sea_level_landmasses: project.geo<br>v3_sea: project.hist |
| geo_history | assemble: project.crust_model, project.motion, project.plate_model |
| mountain_plan | assemble: project.layers, project.plate_model |
| v3_raster | — |
| v3_sea | — |
| v46_terrain | assemble: project.crust_model, project.motion, project.plate_model<br>v3_sea: project.hist |
| v4_climate | — |
| v4_evolution | — |
| v4_network | assemble: project.config, project.geometry<br>v3_sea: project.hist<br>v46_terrain: project.terrain |
| v45_months | v4_network: hydro.layers |
| v45_soils | v4_network: hydro.layers |
| v45_water | — |
| v45_wetness | v4_network: project.hydro |
| v53_earth | assemble: project.geometry<br>v3_sea: project.hist<br>v45_wetness: project.env<br>v4_network: hydro.layers, project.hydro |
| v54_atmosphere | assemble: project.config, project.geometry<br>v3_sea: project.hist<br>v45_wetness: project.env<br>v46_terrain: project.terrain<br>v4_network: hydro.layers, project.hydro |
| v47_topoclimate | v3_sea: project.hist<br>v45_wetness: project.env<br>v46_terrain: project.terrain<br>v4_network: hydro.layers, project.hydro, terrain.layers<br>v53_earth: project.earth<br>v54_atmosphere: project.atmosphere |
| v51_volcanism | assemble: project.biomes, project.config, project.geometry<br>v3_sea: project.hist<br>v45_wetness: project.env<br>v46_terrain: project.terrain<br>v47_topoclimate: project.topo<br>v4_network: hydro.layers, project.hydro<br>v53_earth: project.earth<br>v54_atmosphere: project.atmosphere |
| v50_biomes | assemble: project.geometry<br>v3_sea: project.hist<br>v45_wetness: project.env<br>v46_terrain: project.terrain<br>v47_topoclimate: project.topo<br>v4_network: hydro.layers, project.hydro<br>v51_volcanism: project.volcanism<br>v53_earth: project.earth<br>v54_atmosphere: project.atmosphere |
| v52_resources | assemble: project.config, project.geometry<br>v3_sea: project.hist<br>v45_wetness: project.env<br>v46_terrain: project.terrain<br>v47_topoclimate: project.topo<br>v4_network: hydro.layers, project.hydro<br>v50_biomes: project.biomes<br>v51_volcanism: project.volcanism<br>v53_earth: project.earth |
| v551_minerals | assemble: project.config, project.geometry<br>sea_level_landmasses: project.geo<br>v3_sea: project.hist<br>v45_wetness: project.env<br>v46_terrain: project.terrain<br>v47_topoclimate: project.topo<br>v4_network: hydro.layers, project.hydro<br>v50_biomes: project.biomes<br>v51_volcanism: project.volcanism<br>v52_resources: project.resources<br>v53_earth: project.earth<br>v54_atmosphere: project.atmosphere |
| v55_biosphere | assemble: project.config, project.geometry<br>sea_level_landmasses: project.geo<br>v3_sea: project.hist<br>v45_wetness: project.env<br>v47_topoclimate: project.topo<br>v4_network: hydro.layers, project.hydro<br>v50_biomes: project.biomes<br>v51_volcanism: project.volcanism<br>v52_resources: project.resources<br>v53_earth: project.earth<br>v54_atmosphere: project.atmosphere |
| naming | assemble: project.config |

## Feedback (a later stage rewrites what an earlier one read)

- v3_sea → validate: project.hist
- v45_wetness → validate: project.env
- v46_terrain → validate: project.terrain
- v47_topoclimate → validate: project.topo
- v4_network → validate: project.hydro
- v50_biomes → v51_volcanism: project.biomes
- v50_biomes → validate: project.biomes
