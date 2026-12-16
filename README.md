# Kindergarten Enrollment Analytics Website

A Streamlit analytics website built around the `kindergarten_enrolment.csv` dataset.

## Features
- Summary cards for the selected regions and academic years
- Enrollment trend chart for Total, Male, and Female fields
- Male/female comparison chart
- Regional comparison for the latest selected academic year
- Region filters and table search
- CSV download for the filtered table
- Optional upload of a replacement CSV with the same required columns

## Dataset structure
The bundled CSV has 216 records and 13 columns:
- `Region_Code`
- `Total_2019_2020` through `Total_2022_2023`
- `Male_2019_2020` through `Male_2022_2023`
- `Female_2019_2020` through `Female_2022_2023`

The app preserves the numeric values as supplied. It does not assume that they are student headcounts or assign region names.

## Run locally (Windows)
1. Install Python 3.10 or newer.
2. Extract this ZIP file.
3. Open the extracted folder in VS Code.
4. Open the VS Code terminal.
5. Create and activate a virtual environment (optional but recommended):

   ```powershell
   py -m venv .venv
   .venv\\Scripts\\activate
   ```

6. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

7. Start the website:

   ```powershell
   streamlit run app.py
   ```

8. Open the local URL shown in the terminal (usually http://localhost:8501).

## Deploy with Streamlit Community Cloud
1. Push the extracted project files to a GitHub repository.
2. Open https://share.streamlit.io/
3. Connect your GitHub account and select the repository.
4. Set the main file path to `app.py`.
5. Deploy.

Keep `app.py`, `requirements.txt`, and `kindergarten_enrolment.csv` in the repository root.
