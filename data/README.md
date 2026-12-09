# Dataset Setup — NASA C-MAPSS (`FD001`)

Raw dataset files are excluded from version control via `.gitignore`. Follow the steps below to download and place the required files before running the notebook.

## 1. Where to Download
Download the **CMAPSS Jet Engine Simulated Data** archive:
* **Kaggle Mirror:** Search for *NASA C-MAPSS Jet Engine Simulated Data* (`CMAPSSData.zip`).

## 2. Required Files
Extract the archive and place the following three `FD001` files inside this `data/` directory.

## 3. File Format & Column Schema
All `.txt` files are space-separated (`sep=r'\s+'`) with no header row and **26 columns**:

| Column Index | Assigned Name | Description |
| :--- | :--- | :--- |
| `1` | `unit_number` | Engine unit ID (`1` to `100`) |
| `2` | `time_in_cycles` | Sequential operational flight cycle (`1, 2, 3, ...`) |
| `3 – 5` | `op_setting_1` to `op_setting_3` | Operational flight conditions (Altitude, Mach number, TRA) |
| `6 – 26` | `sensor_1` to `sensor_21` | 21 engine sensor measurements |

> **Schema Note:** The original NASA `readme.txt` contains a typo labeling Column 26 as *"sensor measurement 26"*. There are 21 sensor channels in total (`sensor_1` through `sensor_21`) occupying columns 6 through 26.
