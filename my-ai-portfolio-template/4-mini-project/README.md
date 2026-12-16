# Fundraising Insights

A Streamlit app for exploring donation CSVs, calculating fundraising metrics with pandas, and preparing thank-you letters and monthly board summaries. Generative AI requests are made only through the Groq API.

## Features

- Upload a CSV and preview donation data.
- Validate required columns and report empty, malformed, or invalid donation data.
- Filter by campaign and donation date.
- Calculate campaign and monthly totals, unique donors, repeat-donor rate, and average gift size with pandas.
- Visualize campaign and monthly donation totals.
- Generate a campaign-specific thank-you letter with a first-time or repeat-donor tone.
- Generate a board summary from precomputed monthly metrics.
- Preview and bulk-download placeholder-based letters as a CSV.

The repeat-donor rate is calculated as the number of unique donor references with more than one donation in the filtered records divided by all unique donor references in those records. The CSV's reporting window therefore affects that rate.

## CSV format

Required columns:

| Column | Description |
| --- | --- |
| `donation_id` | Unique donation identifier |
| `donor_ref` | Pseudonymous donor reference; do not upload unnecessary personal data |
| `campaign` | Campaign name |
| `amount` | Non-negative donation amount |
| `donated_on` | Donation date, parseable by pandas |

Other columns are accepted. Invalid amounts, dates, or required values cause the upload to be rejected with an explanation.

## Run locally

1. Use Python 3.10 or later.
2. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Configure the Groq key using either method:

   - Create a local `.env` file containing `GROQ_API_KEY=your_key` (never commit it), or
   - Create `.streamlit/secrets.toml` containing:

     ```toml
     GROQ_API_KEY = "your_key"
     ```

   `GROQ_MODEL` can optionally override the default `llama-3.3-70b-versatile` model.
4. Start the app:

   ```bash
   streamlit run app.py
   ```

Without a key, CSV validation and pandas analytics remain available; AI features are disabled.

## Deploy

1. Push `app.py`, `requirements.txt`, and this README to a GitHub repository. Do not commit `.env`, `.streamlit/secrets.toml`, or API keys.
2. In Streamlit Community Cloud, create an app from the repository and select `app.py` as the entry point.
3. In the app's **Settings → Secrets**, add:

   ```toml
   GROQ_API_KEY = "your_key"
   ```

4. Deploy and upload a CSV through the app.

## Privacy and responsible AI

- Donation counts, totals, averages, repeat-donor rates, filtering, and monthly/campaign aggregates are computed locally with pandas, never by the LLM.
- The board-summary prompt contains only precomputed monthly aggregates.
- The thank-you-letter prompt contains only the selected donation's campaign, amount, date, a computed first-time/repeat status, and impact text entered by the operator. It does not include the CSV, donor reference, or other donor rows.
- Bulk letters are produced locally from a template and are not sent to Groq. They use `[Donor Name]` and `[Organization Name]` placeholders because the required CSV does not contain donor names.
- Enter only verified campaign impact. Review AI-generated content before sending; generated text may be inaccurate despite these safeguards.
- Keep uploaded CSVs and API credentials secure and follow your organization's data-retention policies.

## Testing

Manual checks before use:

1. Upload a valid CSV and compare the displayed metrics and group totals with an independent pandas calculation.
2. Try an empty CSV, missing required columns, invalid dates, and invalid/negative amounts; each should show a clear error.
3. Try no matching filters and confirm the app reports that no records match.
4. With a valid Groq key, generate both first-time and repeat-donor letters and a monthly summary. Review accuracy and tone.
5. Download bulk letters and confirm each donor has one letter, correct campaign/gift details, a tone appropriate to repeat status, and placeholders instead of a donor name.
6. Temporarily use an invalid API key or an unavailable network to confirm AI errors appear clearly while pandas analytics remain usable.
