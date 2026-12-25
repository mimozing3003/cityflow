# Models and use

Forecast 30 future planar displacements from 30 observations at 10 Hz. Report Euclidean ADE over all horizons and endpoint FDE in metres. For live episodes CV uses the last displacement. Corridors average five intervals. The controlled check uses final speed in the forward direction. Training targets and positions used for grading never enter the online predictor.

* Frozen I-24 full GRU uses 16 normalized features and availability channels. Preserve its own training CSV and feature order. A flag probe does not restore missing sensor measurements.
* Physical-only GRU uses the first eight variables with its own masks and embedded statistics. Distinguish this frozen model from three distinct-start refits with seeds 42 through 44.
* CARLA residual GRU uses motion history in a local frame and a CV reference. Seed 2026, AdamW at 0.003, 24 epochs on seeds 100–107. See carla_demo/residual.py for preprocessing and hold. No road checkpoint was updated.
* Corridor ridge and fixed XGBoost predict residual displacement. The optional projection bounds longitudinal acceleration between −5 and +3.5 m/s², with a low-speed hold. Those limits define an experiment.

Only for offline forecasting research. Position differencing magnifies noise. No controller, onboard safety validation or protection against unseen domains is provided.
