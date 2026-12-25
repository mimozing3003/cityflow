# Cohort definitions

I24 version 1.1.1 is a local instrumented-vehicle archive described by M. Nice. It is distinct from roadside I-24 MOTION. The fixed index identifies 9 training, 3 validation, 3 test and 1 stress sessions. Distinct starts total 55,953, 14,738, 16,444 and 37,096 respectively. The test sample unit for generalization is a drive.

TGSIM I-294 supplies model development and 547 test windows. I-90/I-94 and Foggy Bottom supply 8,132 and 25,957 external windows. Use the exact files identified by their hashes. The 155 I-294 test tracks share recording conditions.

CARLA 0.9.16 Town10HD_Opt is simulated telemetry. Training, original evaluation and additional evaluation use different scene starts and traffic seeds. Runs within one map do not constitute independent cities. Artificial perturbations test sensitivity only. Archived controlled tensors, pilot, and legacy screenshots are excluded from the two paired cohorts.
