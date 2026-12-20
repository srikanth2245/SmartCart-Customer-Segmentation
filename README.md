# SmartCart | Retail customer segmentation

Which shoppers might benefit from a bundle, a coupon or early access? This Streamlit app groups customers by purchasing behavior, compares clustering methods and exports suggested campaign experiments. The included example is fictional.

## Findings
|Segment|Customers|Mean spending|Mean deal purchases|Historical response|
|---|---:|---:|---:|---:|
|Light shoppers|1,081|118.50|1.86|8.7%|
|High spenders|786|1,241.31|1.43|22.5%|
|Deal buyers|373|678.87|5.55|16.9%|

High spenders account for 71.9% of recorded spending. Deal buyers purchase nearly as frequently as high spenders, but spend less and use more offers. Response was excluded from fitting. These associations do not establish campaign impact.

## Run on Windows
Extract the ZIP. Open the folder containing app.py in VS Code. Use Python 3.12 and PowerShell.
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Try One customer or upload example.csv under Batch CSV. Downloaded files identify rows by position. Use the same time windows and spending units as training. Avoid personal identifiers. Outside range flags values beyond individual training minima or maxima and cannot detect all unusual combinations.

## GitHub and deployment
Upload the extracted files at repository root, including pipeline.joblib, example.csv, comparison.csv and segments.csv. Keep the raw dataset local. Choose main, app.py and Python 3.12 for Streamlit. Only load trusted joblib artifacts. The app reads the bundled model, never an uploaded model.

## Reproduce
Run python -m unittest in the installed environment. For retraining only, place the original smartcart_customers.csv beside engine.py. Run python engine.py to rebuild the comparison, summary and fitted model. Run python stability.py to reproduce the resampling check. Restart the app after rebuilding. The written findings describe the original run. See INTERVIEW.md for reasoning and limitations.
