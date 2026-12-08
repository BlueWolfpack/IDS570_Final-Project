|model                         | features| nonzero| accuracy| f1_ecological| f1_management| macro_f1|
|:-----------------------------|--------:|-------:|--------:|-------------:|-------------:|--------:|
|Baseline (always ecological)  |       NA|      NA|    0.500|         0.667|         0.000|    0.333|
|L2, cues removed (main)       |      180|     180|    0.771|         0.778|         0.765|    0.771|
|L1, cues removed              |      180|      31|    0.586|         0.540|         0.623|    0.582|
|L2, cues kept (leakage check) |      201|     201|    0.786|         0.805|         0.762|    0.784|
