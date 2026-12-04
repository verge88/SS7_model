# Resume of V6 after job timeout

Original run 47365192404: all checks and all ten world jobs succeeded.
Evaluation job 145153903387 downloaded all ten artifacts and was cancelled
at its 15-minute timeout during Python evaluation, before output upload.
There is no completed V6 metric set from that run.

Recovery uses exact artifact IDs in memory-resume-source.json, same original
training, calibration and test seeds, same data, feature sets, estimator
parameters, optimization and metrics. The only change in memory_diagnosis.py
is optional single-arm execution and progress logging. Two independent
45-minute jobs evaluate the 340- and 347-feature arms. They record SHA256
for each extracted data, column, edge and transport file; the aggregate
checks both manifests, common metadata, physical outputs and model
thresholds before combining outputs. Artifact download integrity is
checked by Actions. No new data generation, no threshold tuning on test,
no new technical scenarios or model claims. If one arm fails, the other
artifact is retained; aggregate requires both arms. V6 remains exploratory
and based on uncalibrated memory simulation.
