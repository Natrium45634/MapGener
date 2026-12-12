## Fast mode (5000 yr)

### B01: reference `ref/B01_ref32` (dt 7.8125 yr)
Self-convergence against `ref/B01_ref16` (thresholds / 3): FAIL; reference not converged in: firn_mass_rel, region_mass_rel_max, region_runoff_rel_max

| run | dt cap | controller | split | spin-up s | steps acc/rej | mass_rel | area_rel | region_mass_rel_max | runoff_rel | iou_body | sle_abs_m | firn_mass_rel | thickness_mae_rel | margin_p95_hex | traj_mass_rel_max | verdict | failed (ref converged) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B01_legacy | 250 | legacy | lie | 1.76 | 28/0 | 0.13 | 0.336 | 1.29 | 1.66 | 0.722 | 0.00228 | 0.223 | 0.191 | 1.4 | 0.136 | FAIL | mass_rel, area_rel, runoff_rel, iou_body, iou_display, standalone_area_rel, firn_age_rel, local_mass_rel, thickness_mae_rel, thickness_p95_rel, margin_p95_hex, band_lat_max_rel, band_alt_max_rel, traj_mass_rel_max, traj_area_rel_max |
| B01_v2 | 250 | adaptive_v2 | lie | 1.76 | 28/0 | 0.13 | 0.336 | 1.29 | 1.66 | 0.722 | 0.00228 | 0.223 | 0.191 | 1.4 | 0.136 | FAIL | mass_rel, area_rel, runoff_rel, iou_body, iou_display, standalone_area_rel, firn_age_rel, local_mass_rel, thickness_mae_rel, thickness_p95_rel, margin_p95_hex, band_lat_max_rel, band_alt_max_rel, traj_mass_rel_max, traj_area_rel_max |
| B01_strang | 250 | legacy | strang | 2.76 | 28/0 | 0.0487 | 0.179 | 0.524 | 0.268 | 0.82 | 0.000856 | 0.202 | 0.226 | 2 | 0.0659 | FAIL | mass_rel, area_rel, runoff_rel, iou_body, iou_display, standalone_area_rel, firn_age_rel, local_mass_rel, thickness_mae_rel, thickness_p95_rel, margin_p95_hex, band_lat_max_rel, band_alt_max_rel, traj_mass_rel_max, traj_area_rel_max |
| B01_ref2 | 125 | legacy | lie | 1.97 | 47/0 | 0.0291 | 0.12 | 0.525 | 0.582 | 0.877 | 0.000512 | 0.188 | 0.0734 | 1.55 | 0.0544 | FAIL | mass_rel, area_rel, runoff_rel, iou_body, iou_display, standalone_area_rel, firn_age_rel, thickness_mae_rel, margin_p95_hex, band_lat_max_rel, band_alt_max_rel, traj_mass_rel_max, traj_area_rel_max |
| B01_ref4 | 62.5 | legacy | lie | 3.13 | 86/0 | 0.0174 | 0.0254 | 0.192 | 0.114 | 0.973 | 0.000305 | 0.142 | 0.0115 | 1 | 0.0174 | FAIL | mass_rel, area_rel, runoff_rel, traj_mass_rel_max, traj_area_rel_max |
| B01_ref8 | 31.2 | legacy | lie | 4.71 | 165/0 | 0.00403 | 0.00135 | 0.0824 | 0.00122 | 0.998 | 7.1e-05 | 0.0624 | 0.00107 | 1 | 0.00403 | FAIL | — |
| B01_t250 | 250, then 3.91 (last 250 yr) | legacy | lie | 3.71 | 91/0 | 0.00134 | 0.018 | 0.965 | 0.024 | 0.971 | 2.35e-05 | 0.0224 | 0.0491 | 2 | 0.136 | FAIL | runoff_rel, standalone_area_rel, margin_p95_hex, traj_mass_rel_max, traj_area_rel_max |
| B01_t500 | 250, then 7.81 (last 500 yr) | legacy | lie | 3.2 | 90/0 | 0.000422 | 0.00652 | 0.911 | 0.0126 | 0.982 | 7.43e-06 | 0.0156 | 0.0439 | 2 | 0.136 | FAIL | standalone_area_rel, margin_p95_hex, traj_mass_rel_max, traj_area_rel_max |
| B01_t1000 | 250, then 15.6 (last 1e+03 yr) | legacy | lie | 2.88 | 88/0 | 0.00685 | 0.00708 | 0.825 | 0.0232 | 0.983 | 0.000121 | 0.00952 | 0.0432 | 2 | 0.136 | FAIL | runoff_rel, standalone_area_rel, margin_p95_hex, traj_mass_rel_max, traj_area_rel_max |

### B05: reference `ref/B05_ref8` (dt 1.953125 yr)
Self-convergence against `ref/B05_ref4` (thresholds / 3): FAIL; reference not converged in: margin_p95_hex, region_mass_rel_max, region_runoff_rel_max, standalone_area_rel

| run | dt cap | controller | split | spin-up s | steps acc/rej | mass_rel | area_rel | region_mass_rel_max | runoff_rel | iou_body | sle_abs_m | firn_mass_rel | thickness_mae_rel | margin_p95_hex | traj_mass_rel_max | verdict | failed (ref converged) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B05_legacy | 250 | legacy | lie | 80.2 | 324/4 | 0.000654 | 0.00295 | 0.141 | 0.0592 | 0.997 | 0.00231 | 0.0189 | 0.00163 | 1 | 0.00133 | FAIL | runoff_rel |
| B05_v2 | 250 | adaptive_v2 | lie | 59.3 | 194/11 | 0.00415 | 0.00918 | 0.304 | 0.203 | 0.99 | 0.0147 | 0.0415 | 0.0049 | 1 | 0.00523 | FAIL | runoff_rel, firn_mass_rel |
| B05_strang | 250 | legacy | strang | 149 | 980/4 | 0.000653 | 0.0059 | 0.0626 | 0.049 | 0.993 | 0.00231 | 0.00758 | 0.00644 | 1 | 0.00132 | FAIL | runoff_rel |
| B05_strang_v2 | 250 | adaptive_v2 | strang | 85 | 526/8 | 0.000261 | 0.0101 | 0.145 | 0.0561 | 0.988 | 0.000925 | 0.0184 | 0.0127 | 1 | 0.00182 | FAIL | runoff_rel |
| B05_t250 | 250, then 3.91 (last 250 yr) | legacy | lie | 104 | 372/4 | 0.000273 | 8.56e-05 | 0.0219 | 0.00206 | 0.999 | 0.000966 | 0.00378 | 0.000774 | 1 | 0.00133 | FAIL | — |
| B05_v2_t250 | 250, then 3.91 (last 250 yr) | adaptive_v2 | lie | 68 | 250/10 | 0.000599 | 0.000764 | 0.0314 | 0.00987 | 0.999 | 0.00212 | 0.00626 | 0.00183 | 3 | 0.00523 | FAIL | — |
| B05_t500 | 250, then 7.81 (last 500 yr) | legacy | lie | 84.2 | 356/4 | 9.07e-05 | 0.000542 | 0.0611 | 0.0127 | 0.999 | 0.000321 | 0.00829 | 0.000849 | 1 | 0.00133 | FAIL | — |
| B05_v2_t500 | 250, then 7.81 (last 500 yr) | adaptive_v2 | lie | 68.9 | 242/10 | 0.000404 | 0.000938 | 0.0678 | 0.0173 | 0.998 | 0.00143 | 0.0095 | 0.00142 | 2 | 0.00523 | FAIL | — |
| B05_ref2 | 7.81 | legacy | lie | 132 | 643/0 | 0.000142 | 0.000555 | 0.0603 | 0.0131 | 0.999 | 0.000503 | 0.00808 | 0.000464 | 1 | 0.00029 | FAIL | — |

### B03: reference `ref/B03_ref4` (dt 1.953125 yr)
Self-convergence against `ref/B03_ref2` (thresholds / 3): FAIL; reference not converged in: margin_p95_hex, region_runoff_rel_max, standalone_area_rel

| run | dt cap | controller | split | spin-up s | steps acc/rej | mass_rel | area_rel | region_mass_rel_max | runoff_rel | iou_body | sle_abs_m | firn_mass_rel | thickness_mae_rel | margin_p95_hex | traj_mass_rel_max | verdict | failed (ref converged) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B03_legacy | 250 | legacy | lie | 632 | 620/16 | 0.00025 | 0.000217 | 0.0156 | 0.00187 | 1 | 0.0109 | 0.00348 | 0.000468 | 1 | 0.000634 | FAIL | — |
| B03_v2 | 250 | adaptive_v2 | lie | 433 | 227/26 | 0.000141 | 0.000991 | 0.203 | 0.0246 | 0.998 | 0.00617 | 0.0179 | 0.00191 | 1 | 0.000634 | FAIL | region_mass_rel_max, runoff_rel, local_mass_rel |
| B03_v2c62 | 62.5 | adaptive_v2 | lie | 330 | 227/26 | 0.000141 | 0.000991 | 0.203 | 0.0246 | 0.998 | 0.00617 | 0.0179 | 0.00191 | 1 | 0.000634 | FAIL | region_mass_rel_max, runoff_rel, local_mass_rel |
| B03_v2_t250 | 250, then 3.91 (last 250 yr) | adaptive_v2 | lie | 350 | 283/25 | 0.00049 | 2.82e-05 | 0.206 | 0.000561 | 0.998 | 0.0215 | 0.00275 | 0.00171 | 2 | 0.000634 | FAIL | region_mass_rel_max, local_mass_rel |
| B03_t250 | 250, then 3.91 (last 250 yr) | legacy | lie | 729 | 652/16 | 0.000279 | 0.000225 | 0.0147 | 0.00189 | 1 | 0.0122 | 0.0013 | 0.00045 | 1 | 0.000634 | FAIL | — |

## Full mode (to the equilibrium of the legacy run)

### B01: reference `full/B01_full_ref16` (dt 15.625 yr)
Self-convergence against `full/B01_full_ref8` (thresholds / 3): FAIL; reference not converged in: firn_mass_rel, margin_p95_hex, region_mass_rel_max, region_runoff_rel_max

| run | dt cap | controller | split | spin-up s | steps acc/rej | mass_rel | area_rel | region_mass_rel_max | runoff_rel | iou_body | sle_abs_m | firn_mass_rel | thickness_mae_rel | margin_p95_hex | traj_mass_rel_max | verdict | failed (ref converged) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B01_full_legacy | 250 | legacy | lie | 5.2 | 217/0 | 0.0163 | 0.00973 | 0.697 | 0.0158 | 0.982 | 0.000287 | 0.0302 | 0.0435 | 2 | 0.135 | FAIL | mass_rel, standalone_area_rel, traj_mass_rel_max, traj_area_rel_max |

### B05: reference `full/B05_full_ref2` (dt 7.8125 yr)
Self-convergence: not checked (one reference only).

| run | dt cap | controller | split | spin-up s | steps acc/rej | mass_rel | area_rel | region_mass_rel_max | runoff_rel | iou_body | sle_abs_m | firn_mass_rel | thickness_mae_rel | margin_p95_hex | traj_mass_rel_max | verdict | failed (ref converged) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B05_full_legacy | 250 | legacy | lie | 1.11e+03 | 3204/4 | 0.000542 | 0.00195 | 0.0517 | 0.0418 | 0.998 | 0.00285 | 0.0099 | 0.0007 | 1 | 0.00104 | FAIL | region_mass_rel_max, runoff_rel, region_runoff_rel_max |
| B05_full_v2 | 250 | adaptive_v2 | lie | 631 | 1634/41 | 0.00316 | 0.00727 | 0.182 | 0.173 | 0.992 | 0.0166 | 0.0305 | 0.00337 | 1.7 | 0.00494 | FAIL | region_mass_rel_max, runoff_rel, region_runoff_rel_max, firn_mass_rel, margin_p95_hex |
