# Airline Satisfaction

The GUI has two pages. **Predict** estimates post-flight passenger satisfaction with the saved
neural network. **Agency insights** explores observed survey responses by cabin, travel purpose,
loyalty, delay, and service rating.

## Run the GUI

Use Python 3.11. Keep the original training data in `data/train.csv` at the repository root.
The CSV is git-ignored. The app uses it for insights and for the training medians of three
optional prediction fields. The trained model is included under `artifacts/neural_network/`.

From the repository root, run:

```sh
python -m venv venv
```

Activate the environment with `.\venv\Scripts\Activate.ps1` in PowerShell or
`source venv/bin/activate` on macOS and Linux. Then run:

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The saved network achieved 96.58% accuracy with the full feature set on the held-out test data.
Predictions from a partially filled form use the available answers and training defaults,
so the reported test accuracy applies to the original evaluation inputs.

The notebooks under `notebooks/` contain the original EDA and model experiments.
