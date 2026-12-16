# KinderInsights — Kindergarten Enrollment Analytics

A Streamlit dashboard based on the public `kindergarten_enrolment` GitHub repository.

## Features
- Summary cards for the selected regions and academic years
- Enrollment trend chart for Total, Male, and Female values
- Male/female comparison chart
- Regional comparison for the latest selected academic year
- Region and academic-year filters
- Searchable data table
- CSV download for filtered records
- Optional upload of a replacement CSV with the same required columns

## Dataset
The app expects `kindergarten_enrolment.csv` with these columns:
- `Region_Code`
- `Total_2019_2020` through `Total_2022_2023`
- `Male_2019_2020` through `Male_2022_2023`
- `Female_2019_2020` through `Female_2022_2023`

If the CSV is in the same folder as `app.py`, the app uses that local copy. If it is not present, the app reads the CSV from the original GitHub repository. An uploaded CSV takes priority.

## Run on Windows
1. Install Python 3.10 or newer.
2. Extract the ZIP file.
3. Open the extracted folder in VS Code.
4. Open Terminal in VS Code and run:

   ```powershell
   py -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   streamlit run app.py
   ```

5. Open the local URL shown in the terminal, normally `http://localhost:8501`.

## Deploy on Streamlit Community Cloud
1. Push `app.py`, `requirements.txt`, and optionally `kindergarten_enrolment.csv` to the root of a GitHub repository.
2. Visit https://share.streamlit.io/
3. Connect GitHub and choose the repository.
4. Set **Main file path** to `app.py`.
5. Click **Deploy**.

The dashboard reports numeric values as supplied and does not infer region names or reinterpret the values as student headcounts.
