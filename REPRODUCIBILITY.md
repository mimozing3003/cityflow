# Reproducing the proceedings draft

Start from this branch including its verified-2026 parent. Follow REPRODUCE_2026.md for the two Python environments, local inputs, ignored demo files and dedicated 0.9.16 server. Use the version snapshots under reports. These record installed distributions, not portable installers. Define $Data, $Run, $Sim and $Base as in that guide, use an empty run folder and stop at any failed command. The controlled check also requires the V12 history and future CSVs and X and Y tensors under processed/carla_adaptation. See scripts/proceedings.py for exact names.

~~~powershell
& $Base -m pytest -q -p no:cacheprovider
& $Sim scripts/replay_i24.py $Data "$Run/i24"
& $Base scripts/corridors.py "$Data/raw" "$Run/corridors"
& $Base scripts/longitudinal.py "$Run/corridors" "$Run/analysis"
& $Base scripts/boost_comparison.py "$Run/corridors" "$Run/analysis"
# Start the dedicated server as described in REPRODUCE_2026.md before live collection.
& $Sim carla_demo/episodes.py dev "$Run/transfer"
& $Sim carla_demo/residual.py "$Run/transfer"
& $Sim carla_demo/episodes.py test "$Run/transfer"
& $Sim carla_demo/episodes.py confirm "$Run/transfer"
& $Sim scripts/proceedings.py "$Run/transfer" $Data "$Run/analysis"
$Plot = (Resolve-Path scripts/proceedings_figures.py).Path
Push-Location $Run
try { & $Base $Plot } finally { Pop-Location }
~~~

For fixed-data replay use the archived transfer folder including residual.pt and skip the four collection and training commands. Fresh traffic and latency vary. Run the client only against a disposable server because each episode reloads the map. Stop that server after use. Check for all six additional runs and both stats files. Use the separately archived camera PNGs for exhibit 20. The plotting script writes generated_catalog.json. The editorial catalog additionally assigns print numbers and captions.

Read paper/tables/t01–t03 against i24 counts, distinct-origin errors and refits, t04 against kcl and boost, t05 and t07 against the two means files, t06 against the stats files. Use all 391 complete origins per episode and equal episode weights. The paired bootstrap uses 20,000 draws with seed 2026. Road uncertainty uses 2,000 draws with seed 42 and pooled windows after track resampling.

Extract paper/LNCS_source.zip into an empty directory, enter latex and run tectonic main.tex. The archive includes the figures and Springer files needed by the source. Alternatively use pdflatex, bibtex, then pdflatex twice. The plain source listing on GitHub requires the figure files from the archive. Review the editable DOCX separately.
