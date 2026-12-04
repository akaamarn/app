# Ask Your Spend: Streamlit app

Everything is in **`app.py`**: the data check agent, approval queue, cleaning step, question agent, verification
agent, Excel export and the UI. The Scorpio Q3 sample is embedded, so the app runs with no other files.

## Run

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

**Using a language model (optional).** Set one of these keys before running and questions are read by the model:

```bash
export ANTHROPIC_API_KEY=...    # or
export OPENAI_API_KEY=...
export AYS_MODEL=...            # optional model override
```

- The model only turns the question into a structured plan. pandas computes every number, and the verification agent re-checks it.
- With no key, or if the model call fails, the app uses keyword + fuzzy matching. It works fully offline.

**Settings**
- `AYS_WORKSPACE`: where data versions, the review list and the audit log are stored. The default is `./ays_workspace`.
- `AYS_REVIEWER`: the default reviewer name.

**Tests (headless):** `pip install pytest && pytest test_app.py`

## What's where

| Tab | What it does |
|---|---|
| Ask | A question box with example questions. Each answer shows a plain sentence, big numbers, an Excel button per number, "Based on N invoices", "How this was calculated", a Verified tick, cleaning that affected the answer, a yellow warning with both numbers if a pending item changes it, what it assumed, follow-up options if unclear, and "This looks wrong" |
| Data (Excel) | Raw and cleaned data side by side. Flagged rows are highlighted (yellow = open issue, green = fixed, grey = excluded). Both download as Excel |
| Calculations | Every calculation behind every answer: code, checks, rows, workbook |
| Findings | Everything the data check flagged, plus business insights (concentration, single-supplier categories, plant split, money at stake). Each insight is built from verified answers |
| Approval queue | Every flag and every "This looks wrong" report. Approve or reject with a note. The FX rate is editable here, and any decision can be undone. Each decision creates a new data version and recalculates every answer and workbook |
| Audit log | Every question (how it was understood, the code, verification, data version) and every decision (who, when, note). Downloadable |
| Report | A short spend summary to forward, with open issues at the end. Downloads as .md |
| Evaluation | Baseline questions: naive raw-file answer vs agent answer vs independent check, with what went wrong in the raw version |
| Blueprint | Empty for now |

## Notes
- **Starting state.** On first run the sample starts with the PM's decisions applied:
  - duplicates excluded but still listed for AP
  - the Acme name variants merged
  - INR converted at 95.1 (assumption)
  - negative amounts treated as credit notes (assumption)
  - INV-1009 left pending

  To start with nothing approved, use **Sidebar → Reset the sample**. An uploaded file always starts with everything pending.
- **Relative dates** ("last quarter", "past 2 months") are measured from the date in the sidebar, which defaults to today.
- **Unverified answers are withheld.** If the independent re-calculation disagrees, no number is shown and the failure is logged.
- **Excel button for every number.** Every number in the app has one: answers, the both-numbers warning, Findings insights, Report lines, the Evaluation (naive numbers as live formulas on the raw rows), and each data-check finding's "$ change" in the queue. Each finding's figure is also re-checked independently from the raw file.
- **Uploads.**
  - A new upload re-runs the data check and fills the queue, with nothing approved.
  - Re-uploading the same file switches back to it without losing decisions.
  - A different file with the same name is stored separately.
  - Use the sidebar "Dataset" picker to switch between datasets.
- **Question handling:**
  - **Thresholds.** "invoices above 100k", "over $50,000", "between 10k and 50k" are read as USD and applied after currency conversion.
  - **Other currencies.** "in rupees" shows each figure also in INR at the approved rate. USD stays the reporting currency.
  - **Unknown terms.** A word that isn't a supplier, category or plant in the data ("IT software") gets a follow-up question, never a silent total.
