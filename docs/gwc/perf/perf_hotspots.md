# cProfile hotspots (top by tottime), base 5d910fd vs new

## calWarm — base

```
== by tottime ==
         27552203 function calls (27444251 primitive calls) in 200.531 seconds

   Ordered by: internal time
   List reduced from 4002 to 60 due to restriction <60>

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        1   25.190   25.190  102.317  102.317 climate.py:406(world_climate)
      257   22.108    0.086   22.108    0.086 {built-in method scipy.sparse.linalg._dsolve._superlu.gstrf}
       96   14.455    0.151   20.241    0.211 ocean.py:348(ridge)
   627453   10.599    0.000   10.599    0.000 {method 'reduce' of 'numpy.ufunc' objects}
      446    8.749    0.020    8.749    0.020 {method 'solve' of 'SuperLU' objects}
    11604    4.974    0.000    4.974    0.000 noise.py:38(corner)
        3    4.882    1.627   53.835   17.945 ocean.py:370(run_ocean)
     8353    4.236    0.001    4.236    0.001 {built-in method scipy.sparse._sparsetools.csc_matvec}
       53    4.057    0.077    8.067    0.152 lava.py:126(simulate)
   166040    3.488    0.000    3.488    0.000 {built-in method scipy.ndimage._nd_image.geometric_transform}
      355    3.245    0.009    3.245    0.009 {built-in method scipy.ndimage._nd_image.euclidean_feature_transform}
    54660    3.177    0.000    3.177    0.000 {method 'at' of 'numpy.ufunc' objects}
     1500    2.846    0.002    2.846    0.002 {built-in method scipy.sparse._sparsetools.csr_matvec}
      709    2.598    0.004    2.696    0.004 climate.py:99(fu_share)
       80    2.503    0.031    2.724    0.034 crust.py:123(_nearest_nucleus)
      296    2.494    0.008   12.030    0.041 model.py:402(advance)
   258936    2.360    0.000    2.360    0.000 {built-in method numpy.array}
       60    1.976    0.033    8.852    0.148 history.py:619(erode)
    11509    1.792    0.000    1.802    0.000 history.py:130(forward)
       61    1.769    0.029    1.968    0.032 history.py:519(_pairs)
      106    1.668    0.016    1.796    0.017 backend.py:225(_ridge_values)
     2901    1.585    0.001    6.692    0.002 noise.py:24(__call__)
   231950    1.387    0.000    1.387    0.000 {built-in method numpy.zeros}
   932663    1.333    0.000    1.333    0.000 {built-in method numpy.asarray}
       61    1.282    0.021   10.859    0.178 history.py:360(snapshot)
     2465    1.279    0.001    1.279    0.001 {method 'argsort' of 'numpy.ndarray' objects}
       22    1.217    0.055    1.606    0.073 skeleton.py:144(accumulate)
   329998    1.157    0.000    1.157    0.000 {method 'astype' of 'numpy.ndarray' objects}
     2983    1.154    0.000    1.154    0.000 {built-in method scipy.sparse._sparsetools.coo_tocsr}
        1    1.123    1.123    2.307    2.307 production.py:106(land_production)
      120    1.088    0.009    1.088    0.009 {built-in method scipy.sparse._sparsetools.csr_matmat}
       61    1.071    0.018    2.535    0.042 history.py:306(coverage)
     1745    1.062    0.001    1.109    0.001 transport.py:78(_edges)
```

## polN1 — base

```
== by tottime ==
         64368692 function calls (64187055 primitive calls) in 821.054 seconds

   Ordered by: internal time
   List reduced from 4000 to 60 due to restriction <60>

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
    23066  270.941    0.012  270.941    0.012 {built-in method scipy.sparse.linalg._dsolve._superlu.gssv}
     1684   43.066    0.026  486.275    0.289 transport.py:127(step)
    47816   34.820    0.001   77.590    0.002 transport.py:90(_coefficients)
     1684   30.804    0.018  624.891    0.371 model.py:402(advance)
    26434   28.515    0.001   30.444    0.001 transport.py:78(_edges)
     1685   27.036    0.016   48.909    0.029 smb.py:144(annual)
        1   27.027   27.027   91.170   91.170 climate.py:406(world_climate)
  1675833   21.989    0.000   21.989    0.000 {method 'reduce' of 'numpy.ufunc' objects}
      258   19.872    0.077   19.872    0.077 {built-in method scipy.sparse.linalg._dsolve._superlu.gstrf}
    47816   17.786    0.000   30.911    0.001 model.py:329(zb_of)
    21204   15.243    0.001   15.281    0.001 environment.py:473(positive_degree_days)
       96   11.379    0.119   15.954    0.166 ocean.py:348(ridge)
    95632   10.334    0.000   11.535    0.000 model.py:316(f_sub)
    24750    9.784    0.000   81.607    0.003 transport.py:106(residual)
   257131    9.370    0.000    9.370    0.000 {method 'copy' of 'numpy.ndarray' objects}
     1684    7.833    0.005    8.035    0.005 firn.py:43(step)
    46844    7.157    0.000    7.157    0.000 {built-in method scipy.sparse._sparsetools.coo_tocsr}
   467923    7.019    0.000    7.141    0.000 _methods.py:96(_clip)
      447    7.007    0.016    7.007    0.016 {method 'solve' of 'SuperLU' objects}
   172450    6.631    0.000    6.631    0.000 {method 'at' of 'numpy.ufunc' objects}
     8304    5.703    0.001    5.950    0.001 model.py:251(body_fraction)
     3368    5.307    0.002    5.325    0.002 firn.py:116(accumulation_mwe)
    23517    5.111    0.000    5.111    0.000 {built-in method scipy.sparse._sparsetools.csr_sort_indices}
    13068    5.090    0.000    5.090    0.000 noise.py:38(corner)
   927689    4.834    0.000    4.834    0.000 {built-in method numpy.array}
   357981    4.421    0.000    4.421    0.000 {built-in method numpy.zeros}
    10104    4.287    0.000    6.240    0.001 model.py:434(blend)
    29882    4.243    0.000    4.243    0.000 {built-in method scipy.sparse._sparsetools.csc_matvec}
     4968    4.030    0.001   10.061    0.002 model.py:262(facet_cover)
    19698    3.994    0.000    4.678    0.000 _linalg.py:2434(lstsq)
        3    3.647    1.216   40.699   13.566 ocean.py:370(run_ocean)
   109183    3.442    0.000    3.442    0.000 {built-in method scipy.ndimage._nd_image.geometric_transform}
    20220    3.384    0.000    4.136    0.000 smb.py:139(_phase)
```

## polN1 — new

```
== by tottime ==
         69154265 function calls (68972628 primitive calls) in 615.448 seconds

   Ordered by: internal time
   List reduced from 4028 to 60 due to restriction <60>

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
    23324  197.516    0.008  197.516    0.008 {built-in method scipy.sparse.linalg._dsolve._superlu.gstrf}
     1684   28.974    0.017  350.329    0.208 transport.py:263(step)
     1685   26.005    0.015   47.974    0.028 smb.py:144(annual)
    47816   20.456    0.000   53.725    0.001 transport.py:226(_coefficients)
        1   19.512   19.512   72.562   72.562 climate.py:406(world_climate)
    23513   18.274    0.001   18.274    0.001 {method 'solve' of 'SuperLU' objects}
  1819714   16.412    0.000   16.412    0.000 {method 'reduce' of 'numpy.ufunc' objects}
    21204   15.257    0.001   15.294    0.001 environment.py:473(positive_degree_days)
    47816   14.044    0.000   25.382    0.001 model.py:422(zb_of)
     1684   13.555    0.008  446.765    0.265 model.py:495(advance)
    26434   10.815    0.000   22.384    0.001 transport.py:191(_edges)
    95632    9.386    0.000   10.406    0.000 model.py:403(f_sub)
    46844    6.558    0.000    6.558    0.000 {built-in method scipy.sparse._sparsetools.coo_tocsr}
    61245    6.323    0.000   11.686    0.000 transport.py:138(edges_of)
    11100    5.620    0.001    5.620    0.001 {built-in method numpy._core._multiarray_umath._unique_hash}
    23517    5.018    0.000    5.018    0.000 {built-in method scipy.sparse._sparsetools.csr_sort_indices}
   172450    4.564    0.000    4.564    0.000 {method 'at' of 'numpy.ufunc' objects}
   980475    4.503    0.000    4.503    0.000 {built-in method numpy.array}
    29882    4.449    0.000    4.449    0.000 {built-in method scipy.sparse._sparsetools.csc_matvec}
   464641    4.306    0.000    4.422    0.000 _methods.py:96(_clip)
    24750    4.214    0.000   53.818    0.002 transport.py:242(residual)
        3    3.962    1.321   28.868    9.623 ocean.py:400(run_ocean)
    10104    3.512    0.000    4.003    0.000 model.py:552(blend)
    20220    3.459    0.000    4.233    0.000 smb.py:139(_phase)
   284995    3.436    0.000    3.436    0.000 {method 'copy' of 'numpy.ndarray' objects}
    19698    3.402    0.000    3.976    0.000 _linalg.py:2434(lstsq)
   425711    3.334    0.000    3.334    0.000 {built-in method numpy.zeros}
   109183    3.274    0.000    3.274    0.000 {built-in method scipy.ndimage._nd_image.geometric_transform}
       62    2.920    0.047    5.650    0.091 lava.py:126(simulate)
   319229    2.689    0.000    5.545    0.000 _sputils.py:263(get_index_dtype)
      336    2.641    0.008    2.641    0.008 {built-in method scipy.ndimage._nd_image.euclidean_feature_transform}
     1500    2.583    0.002    2.583    0.002 {built-in method scipy.sparse._sparsetools.csr_matvec}
      147    2.444    0.017    2.630    0.018 backend.py:225(_ridge_values)
```

## w500x300 — base

```
== by tottime ==
         97881290 function calls (97519298 primitive calls) in 731.343 seconds

   Ordered by: internal time
   List reduced from 4010 to 60 due to restriction <60>

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
     8282   71.100    0.009   71.100    0.009 {built-in method scipy.sparse.linalg._dsolve._superlu.gssv}
      805   48.007    0.060  383.600    0.477 model.py:402(advance)
     9892   43.163    0.004   44.274    0.004 transport.py:78(_edges)
  2975687   32.681    0.000   32.681    0.000 {method 'reduce' of 'numpy.ufunc' objects}
      805   26.770    0.033  219.031    0.272 transport.py:127(step)
    17369   23.674    0.001   45.179    0.003 transport.py:90(_coefficients)
      258   23.562    0.091   23.562    0.091 {built-in method scipy.sparse.linalg._dsolve._superlu.gstrf}
       96   18.479    0.192   25.724    0.268 ocean.py:348(ridge)
        1   17.028   17.028  101.381  101.381 climate.py:406(world_climate)
      805   15.871    0.020   16.161    0.020 firn.py:43(step)
   226641   15.448    0.000   15.448    0.000 {method 'copy' of 'numpy.ndarray' objects}
     3884   12.001    0.003   12.558    0.003 model.py:251(body_fraction)
     9087   10.924    0.001   77.972    0.009 transport.py:106(residual)
      447   10.901    0.024   10.901    0.024 {method 'solve' of 'SuperLU' objects}
     1610   10.743    0.007   10.756    0.007 firn.py:116(accumulation_mwe)
      806   10.118    0.013   19.047    0.024 smb.py:144(annual)
      159    9.699    0.061   19.534    0.123 lava.py:126(simulate)
   164224    8.216    0.000    8.216    0.000 {method 'at' of 'numpy.ufunc' objects}
  1148147    8.127    0.000    8.127    0.000 {built-in method numpy.array}
   452635    7.960    0.000    8.106    0.000 _methods.py:96(_clip)
    11660    7.196    0.001    8.958    0.001 niche.py:22(trapezoid)
        1    7.115    7.115   17.300   17.300 production.py:106(land_production)
    17369    6.450    0.000   13.564    0.001 model.py:329(zb_of)
    11616    6.431    0.001    6.451    0.001 environment.py:473(positive_degree_days)
     2335    6.096    0.003   15.017    0.006 model.py:262(facet_cover)
    16668    5.915    0.000    5.915    0.000 noise.py:38(corner)
   407839    5.899    0.000    5.899    0.000 {built-in method numpy.zeros}
        3    5.803    1.934   64.532   21.511 ocean.py:370(run_ocean)
       23    5.351    0.233    5.384    0.234 pmge_binding.py:273(sample)
    34738    4.742    0.000    5.311    0.000 model.py:316(f_sub)
      806    4.632    0.006    4.635    0.006 firn.py:85(hl_rates)
    14042    4.570    0.000    4.570    0.000 {built-in method scipy.sparse._sparsetools.csc_matvec}
   236988    4.187    0.000    4.187    0.000 {built-in method scipy.ndimage._nd_image.geometric_transform}
```

## w500x300 — new

```
== by tottime ==
         99577135 function calls (99215143 primitive calls) in 460.632 seconds

   Ordered by: internal time
   List reduced from 4038 to 60 due to restriction <60>

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
     8540   67.824    0.008   67.824    0.008 {built-in method scipy.sparse.linalg._dsolve._superlu.gstrf}
  3027931   21.837    0.000   21.837    0.000 {method 'reduce' of 'numpy.ufunc' objects}
        1   18.728   18.728   76.020   76.020 climate.py:406(world_climate)
     8729   12.910    0.001   12.910    0.001 {method 'solve' of 'SuperLU' objects}
      159    9.864    0.062   19.913    0.125 lava.py:126(simulate)
      806    9.778    0.012   18.175    0.023 smb.py:144(annual)
      805    8.211    0.010  102.601    0.127 transport.py:263(step)
  1165274    7.764    0.000    7.765    0.000 {built-in method numpy.array}
      805    7.261    0.009  151.456    0.188 model.py:495(advance)
    17369    6.827    0.000   18.502    0.001 transport.py:226(_coefficients)
    11660    6.472    0.001    7.862    0.001 niche.py:22(trapezoid)
        1    6.328    6.328   15.688   15.688 production.py:106(land_production)
    11616    6.147    0.001    6.165    0.001 environment.py:473(positive_degree_days)
        3    5.277    1.759   38.073   12.691 ocean.py:400(run_ocean)
       23    5.154    0.224    5.201    0.226 pmge_binding.py:273(sample)
   434740    5.001    0.000    5.001    0.000 {built-in method numpy.zeros}
    17369    4.707    0.000    8.720    0.001 model.py:422(zb_of)
    14042    4.314    0.000    4.314    0.000 {built-in method scipy.sparse._sparsetools.csc_matvec}
   164224    4.184    0.000    4.184    0.000 {method 'at' of 'numpy.ufunc' objects}
   236988    4.067    0.000    4.067    0.000 {built-in method scipy.ndimage._nd_image.geometric_transform}
       61    3.980    0.065    4.310    0.071 history.py:519(_pairs)
     9892    3.683    0.000    7.811    0.001 transport.py:191(_edges)
   141936    3.681    0.000    3.936    0.000 legendre.py:829(legval)
    34738    3.659    0.000    4.019    0.000 model.py:403(f_sub)
       94    3.549    0.038    3.821    0.041 crust.py:123(_nearest_nucleus)
   240051    3.420    0.000    3.420    0.000 {method 'copy' of 'numpy.ndarray' objects}
      302    3.199    0.011    3.207    0.011 _linalg.py:374(solve)
     7496    3.179    0.000    4.461    0.001 support.py:150(_on)
   451107    3.170    0.000    3.313    0.000 _methods.py:96(_clip)
     6009    3.072    0.001    3.072    0.001 {built-in method numpy._core._multiarray_umath._unique_hash}
   639938    2.958    0.000    4.397    0.000 bodies.py:635(mean)
     7496    2.860    0.000    7.322    0.001 support.py:166(h_geom_on)
        1    2.775    2.775    3.259    3.259 ecology.py:61(run)
```

