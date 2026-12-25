# CARLA transfer follow-up

[Manuscript](TrajPilot_CityFlow_Research_Paper_2026.docx) · [Episode results](episodes.csv) · [Speed groups](groups.csv) · [Paired bootstrap](paired.csv) · [Context outage](outage.csv)

The historical pilot and the following comparison use different origins. All five forecasts were computed during the same eight held-out CARLA 0.9.16 episodes. Training used eight separate episodes. Traffic Manager drove throughout.

| Forecast | Mean ADE, m | Mean FDE, m |
|---|---:|---:|
| Frozen I-24 GRU | 6.626 | 13.318 |
| Missing-flag intervention, diagnostic only | 4.659 | 9.751 |
| Frozen with stationary hold | 4.451 | 9.372 |
| Constant velocity | 1.288 | 3.496 |
| CARLA residual GRU with stationary hold | 0.811 | 2.217 |

The adapted model beat CV in all eight episodes. Paired mean FDE difference was −1.280 m, with a 95% episode bootstrap interval from −1.650 to −0.926 m. All scenes share one map and driving policy. Adjacent forecasts overlap. A below-0.5 m/s hold misses departures. On 146 slow origins followed by at least 5 cm endpoint displacement, its mean FDE reached 6.185 m.

## What changed

On 16,444 distinct I-24 test starts with saved targets and weights fixed, FDE rose from 0.666 m to 1.754 m with normalized context values zeroed, then to 5.616 m when their missing flags were set. The live flag intervention reduced the frozen error but did not close the gap. The original model already predicted about 12 m of motion during persistent stops before world projection. This implicates missing-input sensitivity and excessive motion extrapolation. The experiments cannot uniquely attribute all of the error.

The new 5,628-parameter predictor uses local planar velocity and its change, a CV residual bounded coordinatewise by observed speed times squared forecast time divided by three, and a stationary hold. The frozen full and physical-only road GRUs remain separate. The legacy diagnostic is excluded.

## Run

Use a dedicated empty CARLA 0.9.16 server on Town10HD_Opt. The experiment reloads the entire map each episode. From the repository root with the simulator environment described in [the protocol](../REPRODUCE_2026.md), launch the new interactive model with the bundled weights.

~~~powershell
python carla_demo/08_run_demo.py --residual --frames 600 --evidence ../demo
~~~

Omit --residual for legacy replay. Comparisons require the full checkpoint and normalization files under data. Record into a fresh directory. Use the same PowerShell variables as the protocol.

~~~powershell
& $Sim carla_demo/episodes.py dev "$Run/transfer"
& $Sim carla_demo/residual.py "$Run/transfer"
& $Sim carla_demo/episodes.py test "$Run/transfer"
& $Sim carla_demo/context_probe.py "$Data/processed/i24_sequences" "$Run/i24/errors.csv.gz" "$Run/transfer/outage.csv"
& $Sim carla_demo/verify_transfer.py "$Run/transfer"
& $Base scripts/score_transfer.py "$Run/transfer"
~~~

The first launch of seed 205 timed out before spawning. We restarted the server and resumed indices 5 through 7 with identical seeds, model and split. The timeout is now 120 seconds. To resume a failed launch use --index with the same zero-based episode index.

Training used 24 epochs and seed 2026. Episode seeds 100–107 and 200–207 use disjoint spawn indices. Each evaluation file stores 450 poses, 421 online forecast sets and frame IDs. The first 29 ticks accumulate history and the last 30 predictions lack full future support. The score script checks CV paths and evaluates 391 origins per episode. Replay from saved poses matched all 3,368 adapted paths. Fresh simulator executions may differ. The local evidence archive contains per-origin arrays, camera samples, logs and weights. The public Word file uses compressed figures.
