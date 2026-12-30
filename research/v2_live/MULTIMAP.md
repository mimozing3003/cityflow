# V2 Plus 2 evaluation

See multimap/comparison.pdf and the paired sim.csv and road.csv. Run comparison.py with the multimap directory to regenerate plots from the included scores. No checkpoints or raw records are bundled.

The simulator forest fits older runs 100–107 and 1701–1708. Former test runs 200–207 now select the blend and are excluded from reported scores. The road forest fits only I-294 runs below 35. Runs 35–37 select the blend, runs 38 onward are held out, and overlapping track IDs are purged across partitions. The other sites use the same road blend. We compare to the saved I-294 V1 ridge rebuild, V2 pilot and V2 Plus. Original I-24 paper weights were unavailable. Both blends include simulator experience.

Each 80-tree forest learns 30 XY corrections to constant velocity from speed and trailing velocity changes. Validation selects minimum leaf size and blend weights by FDE. The weights were frozen before new tests. The model setting is supplied by the operator. Neither setting uses future observations or selects weights on a test map.

The first road audit revealed a nonlinear lateral bound issue after blending. We reapplied the existing motion limits to every new blended forecast during scoring. This affected 49 live and 61 road windows. The live logs contain the original blends. The updated online implementation includes this final step and was checked against replay on every frame. These exploratory results include this post-capture correction. The road benchmarks have been used in earlier work. The small gains require independent replication.

## Reproduction

Use the environments in README.md with scikit-learn 1.6.1 and joblib in the training environment. Set $base to the private outputs directory, $old to the prior live01 directory, $raw to the TGSIM parent directory and $out to an empty directory. The required private inputs also include Marked_revision/sources.json, private/index.csv, the three reference site NPZ files, transfer/dev and transfer/test logs. Use only trusted local joblib files. Start the dedicated simulator as described in README.md. From this script directory run

~~~powershell
python adapt.py $base $old $raw $out
python maps.py $out export
foreach ($seed in 2501..2509) {
  & $sim maps.py $out $seed $base $old
  if ($LASTEXITCODE) { throw "Failed run $seed" }
}
& $sim verify_capture.py $base $old $out
python score_maps.py $base $old $raw $out sim
python score_maps.py $base $old $raw $out road
python comparison.py $out
~~~

The server reloads each map with one vehicle. Same spawn indices on different maps represent different locations. Within each map the speed reductions are 5%, 25% and 10%, respectively. The third run adds a brake command at tick 200 for 35 ticks. Seeds and fresh starts separate runs but do not establish statistical independence of overlapping windows. No claims about collision avoidance or real driving follow from this experiment.
