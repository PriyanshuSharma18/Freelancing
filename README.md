# AI Jobs Scraper (Multi-Site)

This project scrapes freelance/remote jobs from multiple sources, classifies them into AI-related categories, and generates JSON/CSV/HTML outputs.

## Features

- Multi-site scraping with `requests` + `BeautifulSoup`
- Optional Playwright scraping for JS-heavy sites
- Azure OpenAI-based job classification (with fallback keyword classifier)
- HTML dashboard for quick review
- CSV + JSON export

## Sources

### Always scraped (no Playwright required)

- Freelancer.in
- WeWorkRemotely
- Remote.co
- RemoteOK
- Guru
- PeoplePerHour
- SimplyHired (may return 403 depending on network/Cloudflare)

### Scraped when Playwright is available

- Upwork
- Fiverr

## Main Script

- `new_free.py`  or free_scrap.py(recommended)

It performs:
1. Scraping
2. Classification
3. Export (JSON, CSV, HTML)

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

If you want Playwright sites too:

```bash
playwright install chromium
```

## Azure OpenAI Configuration

The script supports:
- Environment variables
- Built-in defaults in code (as currently configured)

Optional env vars:

- `AZURE_OPENAI_API_KEY`
- `AZURE_OPENAI_ENDPOINT`
- `AZURE_OPENAI_API_VERSION`
- `AZURE_OPENAI_DEPLOYMENT` (or `AZURE_DEPLOYMENT_NAME`)

## Run

```bash
python new_free.py
```

## Outputs

Generated files:

- `optimized_ai_jobs_api.json`
- `optimized_ai_jobs_api.csv`
- `api_ai_jobs_report.html`
- `checkpoint_api.pkl`

Open dashboard in browser:

`api_ai_jobs_report.html`

## Notes / Troubleshooting

- If classification shows many `Fallback keyword match...`, check Azure credentials/deployment name and API logs.
- Remote.co or SimplyHired may timeout/403 due to network or anti-bot protections.
- If you want a full fresh run, delete `checkpoint_api.pkl` before running.

