# Internal review for conference submission

Recommendation is major revision. These are editorial judgments. No external peer review or publisher acceptance has taken place.

| Area | /10 | Evidence and limitation |
|---|---:|---|
| Research novelty | 5 | Matched availability probes isolate a failure, residual GRUs are established |
| Problem significance | 8 | Missing sensors materially affect FDE, downstream consequences unmeasured |
| Literature review | 6 | Twelve bibliography entries include local documentation, limited recent benchmark coverage |
| Mathematical correctness | 8 | Discrete path checks and paired estimates tested, no model of lateral feasibility |
| Dataset validity | 7 | Rebuilt histories and targets, external cohort selection remains |
| Feature equivalence | 6 | Physical and masked features separated, sensor semantics differ |
| Model methodology | 7 | Fixed development split and CV baseline, single adapted seed |
| Experimental design | 7 | Separate additional scenes and ablations, same map throughout |
| Statistical rigor | 6 | Holm and episode bootstrap, six additional episodes give low power |
| CARLA verification | 8 | Synchronized RGB and recorded forecasts, simulator states unusually precise |
| Reproducibility | 7 | Matched reruns and buildable source, private checkpoint dependencies |
| Scientific figures | 8 | Twenty catalogued exhibits including twelve in print, camera examples are illustrative |
| Academic writing | 7 | Qualified conclusions and negative results, human line edit pending |
| Springer template compliance | 7 | Official LNCS class and bibliography style, venue rules and Word template unconfirmed |

## Major concerns and required revisions

Repeat on unseen maps with independent traffic policies and measured sensor errors. Predefine the comparison family and sample size before more trials. Confirm the original source cohort permissions and checkpoint training history. The additional CV comparison has adjusted p = 0.125. A bootstrap interval excluding zero does not reverse that decision. A 5 cm artificial perturbation reverses the ranking. The hold rule has no demonstrated advantage.

Reject claims of universal transfer, causal identification, safety certification, new state of the art or statistically confirmed superiority in the additional cohort. Cross-corridor failures and the one-drive stress split limit external validity.

## Editorial checks and acceptance risks

Confirm the venue, series, length, anonymization and supplementary policy before formatting the final copy. Verify spelling, affiliation, correspondence, ORCID if required, author contributions, funding, interests, ethics, permissions and AI disclosure. Obtain human review of every paragraph, equations, bibliography and images. Inspect pagination in the author's Word version. These open gates preclude a camera-ready designation.
