# Forecasting during braking with traffic

See traffic_results/traffic.pdf. The CSVs contain unrounded scores, event traces and traffic checks. Regenerate the PDF with python traffic_report.py traffic_results in this directory. Run unit tests with python -m unittest discover here.

The archived Town03 episode 2506 was inspected during development. Its whole-run regression hid different effects before, during and after braking. It is present in scores.csv and trace.csv for diagnosis only. All report comparisons exclude it.

V2 Plus 3 adds two fixed rules to V2 Plus 2. From 12 to 18 m/s it gradually shifts up to 65% weight to V2 Plus. When speed falls twice consecutively and the 0.3 s average deceleration exceeds 3 m/s², it caps projected travel using constant deceleration until rest. The cap ramps to full strength at 5 m/s². The estimate is limited to 8 m/s². Motion constraints are reapplied. This is a position-only forecast. It has no access to the brake command, planned route, neighbours or future state.

Each map uses two brake timings at spawn 30 and a control at spawn 16. From tick 150 or 95 through tick 350, braking begins on the first tick with prior speed at least 6 m/s. Brake input is 0.65 for 35 ticks. Forecast index zero in each event is the first observation after the command. Before, braking and recovery each contain 30 forecasts. The first two phases straddle onset and recovery starts at release. Whole-run means include stopped periods. The nine planned runs are seeds 3601–3609. Town05 missed both planned braking triggers. Seed 3610 was added afterwards at tick 50 as a supplemental check only. The client returned exit code 1 after saving this capture. All frames, predictions and traffic records passed replay checks. Background cars follow Traffic Manager. near_fraction uses horizontal distance within 30 m, which need not indicate interaction.

## Reproduce locally

Use the CARLA Python environment and dedicated server setup in README.md, and the frozen inputs from MULTIMAP.md. Set $base to outputs, $old to live01, $multi to multi02 and $out to an empty folder. Private datasets, weights and raw captures are excluded. The prior simulator tree must be exported as online.npz. Run from this folder.

~~~powershell
foreach ($seed in 3601..3610) {
  & $sim traffic.py $seed $out $base $old $multi
  if ($LASTEXITCODE) { throw "Capture failed $seed" }
}
& $sim traffic_scores.py $out $base $old $multi
python traffic_report.py $out
~~~

Use the capture environment for numerical replay. Map loads, physics and Traffic Manager may vary across machines. No statistical independence of overlapping windows or safety conclusion is assumed.
