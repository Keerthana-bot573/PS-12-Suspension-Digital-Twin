# PS 12 – AI-Enabled Suspension Digital Twin

## What this prototype does
- Quarter-car 2-DOF suspension simulation (sprung/unsprung masses).
- Timestamp sorting, duplicate handling, uniform resampling and dropout flags.
- Butterworth low-pass filtering.
- Multi-condition scenario evaluation (road, speed, load, damping).
- Random Forest model predicting RMS body acceleration, an objective vibration proxy.
- Streamlit dashboard showing sensor/model traces, estimated road and suspension states, confidence proxy and residuals.

## Important data honesty
The project supports real recorded sensor data, but a public dataset download is not a live vehicle stream. The included default dashboard mode is a simulated demonstration. Uploaded real data is clearly identified. The ML model is trained on physics-generated labelled scenarios until measured suspension ground-truth labels are provided. Do not describe those synthetic labels as real driver comfort ratings.

## Public datasets
1. **Zenodo – In-vehicle Sensing Datasets (Florida)**, DOI: 10.5281/zenodo.10044775. Contains 6-DOF IMU, GPS and OBD streams in separate files, with asynchronous sampling. Download using:
   `python download_dataset.py`
   Dataset page: https://zenodo.org/records/10044775
2. **LiRA-CD – Live Road Assessment Custom Dataset**, DTU, DOI: 10.11583/DTU.c.6659909. Vehicle CAN/accelerometer/GPS and road survey reference data. HDF5/text/CSV formats. Dataset page: https://orbit.dtu.dk/en/datasets/live-road-assessment-custom-dataset-lira-cd/
3. **Quanser active suspension acceleration dataset**, DOI: 10.17632/v886n2rwp4.1. Includes body acceleration/displacement and wheel/tire position under step, bump and other road disturbances. Dataset page: https://data.mendeley.com/datasets/v886n2rwp4/1
4. **ISO 8608 suspension benchmark dataset**, DOI: 10.5281/zenodo.17242919. Contains road profiles and measured suspension responses. Dataset reference: https://doi.org/10.5281/zenodo.17242919

The most useful pairing is the Zenodo/LiRA vehicle IMU data for road/sensor processing plus Quanser/ISO suspension data for suspension-model validation. Verify each dataset's license and cite it in your report.

## Setup (Windows / VS Code)
1. Install Python 3.10 or newer.
2. Extract this project ZIP.
3. Open the extracted folder in VS Code.
4. Open Terminal and run:

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

For macOS/Linux activation:
`source .venv/bin/activate`

## Download real vehicle data
Run:
`python download_dataset.py`

The Zenodo archive is large (~82 MB). It will be extracted under `data/raw/extracted`. The source stores IMU, GPS and OBD records separately. Inspect the extracted file names and upload a suitable CSV to the dashboard. Select the timestamp, vertical acceleration and optional speed columns in the app.

For JSONL or HDF5 files, convert the desired signals to CSV first. Keep timestamps in seconds (or convert milliseconds to seconds), acceleration in m/s², and speed in km/h. Use vertical-axis acceleration where possible.

## Live sensor mode
To obtain truly live data, connect an IMU (e.g. phone accelerometer app exporting/streaming CSV, or an ESP32 + MPU6050/ICM-20948) and stream timestamp, vertical acceleration and speed to a CSV/serial/MQTT adapter. The included app currently accepts recorded CSV uploads; a live streaming adapter is a next integration step, not falsely represented as already implemented.

## Sensor CSV format
Minimum:
- `timestamp` – seconds from start (monotonic)
- `accel_z` – vertical acceleration in m/s²

Optional:
- `speed_kmh`

Multiple synchronized acceleration channels can be added to the pipeline's fusion function.

## Model and metric limitations
- Quarter-car model assumes linear spring/damper/tire and fixed parameters.
- The ML target is RMS vertical acceleration, not subjective comfort.
- ISO 2631 comfort assessment requires frequency weighting and appropriate measurement setup; this prototype's RMS is a transparent proxy, not a certified ISO score.
- Road profile inferred from body acceleration alone is an ill-posed inverse problem. The app uses a selected road scenario for the physics input unless actual road-profile/unsprung measurements are available.
- Confidence displayed is tree-to-tree prediction agreement, not calibrated statistical confidence.

## Files
- `app.py` – dashboard
- `physics_twin.py` – quarter-car simulation
- `sensor_pipeline.py` – sync/filter/dropout/fusion
- `train_model.py` – ML training
- `download_dataset.py` – Zenodo download helper
