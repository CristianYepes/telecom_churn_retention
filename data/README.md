# Data

The data is **not included** in this repository. It was provided by the GCI World 2026 course
(Matsuo-Iwasawa Lab, The University of Tokyo) as the records of "Company A", an anonymous US wireless
carrier, under data-protection terms that do not allow redistribution.

To reproduce the analysis, place the two files in this folder:

| File | Content |
|---|---|
| `Record.csv` | Usage and billing history, one row per customer, including the `churn` label |
| `Client.csv` | Customer, handset and household information, one row per customer |

Both files share `Customer_ID`. Together they hold 100,000 customers × 100 columns.
`src/lib.py` (`load_and_join`) joins them one-to-one and fails loudly if any row is lost or duplicated.
