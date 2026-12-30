# V2 Plus 4 traffic experiment

See interaction_results/interactions.pdf. Regenerate the graphs with python scene_report.py interaction_results. Only paired aggregate scores, diagnostic time series, checks and hashes are included. The saved checkpoints and raw trajectories remain local.

## Design

Freeze the rules before collecting runs 4701–4709. The earlier Town03 3601 trace motivated the recovery rule. No fitting or parameter search used the new traces. Every map has one scripted ego brake, one scripted lead brake and one autopilot control. The lead starts 17 m ahead on a straight section selected by map geometry. All 15 surrounding cars are Tesla Model 3 actors. The target follows the same control as the others until the script applies a 0.65 brake command for 35 ticks. Forecasts do not affect control. The model receives only positions collected so far.

The recent 95th percentile speed over up to 120 samples sets a target during strong acceleration. This favours recovery toward prior cruising speed. V2 Plus 4 also checks the nearest aligned vehicle in a forward corridor using seven position samples. If the gap is closing or the other car slows, its projected motion limits travel. The model assumes a six-metre centre separation and reapplies the existing limits. No neighbours keeps the new recovery rule without this interaction. All previous versions retain their original 30-frame histories. The comparison measures the whole update, including extra information. It does not isolate architecture from input quality.

Scores use metres. Each run gets equal weight. Relative to the first observation after a brake command, before is ticks -20 through -1, braking is 0 through 29, and recovery is 35 through 64. The recovery comparison uses only ego brake runs. The lead anticipation metric uses frames with a lead speed drop of at least 0.5 m/s before the first such ego speed drop, relative to the preceding tick, capped at 30 frames. Town05 had no eligible frame. The other two runs contribute seven and six overlapping forecasts. This is exploratory. It does not demonstrate general braking intent prediction. The model can mistake adjacent or vertically separated roads for the same lane and cannot anticipate a hidden command reliably.

## Reproduce

Use the environments from README.md, prior artifacts from MULTIMAP.md and a dedicated CARLA 0.9.16 server on 2250 with Traffic Manager port 8250 available. Set $sim to the Python 3.12 simulator executable, $base to outputs, $old to live01, $multi to multi02 and $out to a new empty directory. Run in this folder.

~~~powershell
python -m unittest discover
foreach ($seed in 4701..4709) {
  & $sim scenes.py $seed $out $base $old $multi
  if ($LASTEXITCODE) { throw "Capture failed $seed" }
}
& $sim scene_scores.py $out $base $old $multi
python scene_report.py $out
~~~

The scoring script checks continuity, identities, timing, traffic motion and predictions before exporting tables. Replaying a capture requires the same interaction.py bytes including line endings. New physics runs may differ. The V1 reference is the archived I-294 ridge rebuild. The original I-24 checkpoint was unavailable.
