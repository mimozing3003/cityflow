![TrajPilot CityFlow. Recorded speeds for the car ahead and the following vehicle during a Town03 braking experiment.](research/v2_live/brake_results/cover.svg)

<div align="center">

**[Latest report](research/v2_live/recovery_results/recovery.pdf)　·　[Explore the model](research/v2_live/balanced.py)　·　[Reproduce the runs](research/v2_live/BALANCED.md)　·　[Project guide](PROJECT_GUIDE.md)**

</div>

# TrajPilot CityFlow

**Where will a vehicle be three seconds from now if the car ahead suddenly brakes?**

The orange line above is the lead car in CARLA run 5803. The cyan line is the following car. The time between their slowdowns is where information about the vehicle ahead can help a forecast.

TrajPilot predicts 30 future positions from observed motion. A separate evaluation compares those positions with the path the car actually took. The forecast cannot see the brake command. Autopilot and scripted inputs drive the vehicles.

## Latest　/　V2 Plus 6

**16 fresh runs**　·　**4 maps**　·　**6,256 forecasts**　·　**26,873 highway windows**

| CARLA endpoint error (m) | V2 Plus 4 | V2 Plus 5 | V2 Plus 6 |
| :-- | --: | --: | --: |
| All forecasts | 3.310 | 3.406 | **2.537** |
| First 0.5 s of braking | 13.273 | 10.739 | **9.648** |
| First 3 s of braking | 5.450 | 5.021 | **4.840** |
| First 3 s after release | 7.114 | 7.078 | **5.397** |

Seven ego brake events qualified. Some routes repeat training histories. On Town02, absent from forest training, mean endpoint error fell from 3.208 m with V2 Plus 4 to 2.901 m. Recovery worsened in two events versus V2 Plus 4. The road update improved on V2 Plus 5 for I-90/I-94 and I-24 GPS but lost 0.004 m on I-294.

[Five-page report](research/v2_live/recovery_results/recovery.pdf)　/　[Run scores](research/v2_live/recovery_results/scores.csv)　/　[Road scores](research/v2_live/recovery_results/highways.csv)　/　[Reproduce](research/v2_live/BALANCED.md)

## 01　/　Earlier V2 Plus 5 braking trial

**12 live runs**　·　**3 CARLA maps**　·　**15 surrounding cars per run**　·　**4,692 forecasts**

| Three-second endpoint error | V2 Plus 4 | V2 Plus 5 | Change |
| :-- | --: | --: | --: |
| Before an unexpected brake | 12.629 m | **11.510 m** | 8.9% lower |
| First half-second | 13.167 m | **10.600 m** | 19.5% lower |
| First three seconds | 5.589 m | **5.159 m** | 7.7% lower |
| After release | **8.182 m** | 8.391 m | 2.6% higher |
| All forecasts | **3.561 m** | 3.627 m | 1.8% higher |

**V2 Plus 4 led the earlier 12-run trial.** The experimental V2 Plus 5 limits projected travel at high speed and reacts to sharp speed drops. It improved the first half-second across five braking events. One Town03 run explains most of the gain before braking. A shorter forecast does not establish that the model predicted the driver's intent.

[Run ledger](research/v2_live/brake_results/checks.csv)　/　[All versions](research/v2_live/brake_results/scores.csv)　/　[Speed and error traces](research/v2_live/brake_results/traces.csv)

## 02　/　V2 Plus 5 in real traffic

The road configuration starts from the V2 Plus 2 highway predictor. Its extra rule tests whether a vehicle ahead is slowing while the gap closes. Each candidate shares the recording and seven consecutive timestamps with the target vehicle.

| TGSIM dataset | Windows | Traffic rule off | Traffic rule on | Forecasts changed |
| :-- | --: | --: | --: | --: |
| I-294 | 547 | 1.619 m | 1.619 m | 0 |
| I-90/I-94 | 8,132 | 1.580 m | **1.538 m** | 222 |

On I-90/I-94 the rule helped 204 of the 222 forecasts it changed. On I-294 the rule never activated. These are filtered highway tracks from five recordings, so the findings need replication on other roads.

[Highway comparison](research/v2_live/brake_results/road.csv)　/　[Paired errors](research/v2_live/brake_results/pairs.csv)　/　[Dataset audit](TGSIM_FEATURE_SEMANTICS_AUDIT.md)

## 03　/　Run it locally

From the repository root, use Python with NumPy, pandas and matplotlib to run the tests and rebuild the graphs from the published measurements.

~~~bash
python -m unittest discover -s research/v2_live
python research/v2_live/balanced_report.py research/v2_live/recovery_results
python research/v2_live/evidence.py research/v2_live/brake_results
python research/v2_live/telemetry.py research/v2_live/brake_results
~~~

For fresh simulation or training, follow the [environment and data instructions](research/v2_live/BALANCED.md). Raw recordings and local checkpoints are separate from the repository.

## 04　/　Experiment archive

| Version | Research question | Evidence |
| :-- | :-- | :-- |
| V2 Plus | Can residual predictions improve on constant velocity? | [Paired trials](research/v2_live/results/CARLA.pdf) |
| V2 Plus 2 | Does the result transfer between maps and roads? | [Cross-domain tests](research/v2_live/multimap/comparison.pdf) |
| V2 Plus 3 | What changes during hard braking? | [Traffic experiments](research/v2_live/traffic_results/traffic.pdf) |
| V2 Plus 4 | When does a nearby car help? | [Interaction study](research/v2_live/interaction_results/interactions.pdf) |
| V2 Plus 5 | How quickly can the forecast respond? | [Unexpected braking](research/v2_live/brake_results/evaluation.pdf) |

The V1 reference uses the I-294 ridge reconstruction. The original I-24 checkpoint was unavailable. Compare versions within each experiment because conditions change across reports. These experiments measure prediction error, not driving safety.

[Paper readiness](PAPER_READINESS_AUDIT.md)　·　[Statistical protocol](CLUSTERED_STATISTICAL_PROTOCOL.md)　·　[Original setup and audits](PROJECT_GUIDE.md)　·　[MIT license](LICENSE)
