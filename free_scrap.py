print("DEBUG: free_scrap.py start")
import json
import re
import time
import requests
from bs4 import BeautifulSoup
import hashlib
from collections import defaultdict
import threading
from concurrent.futures import ThreadPoolExecutor
import pickle
import httpx
import os
from openai import AzureOpenAI

# Playwright import with graceful fallback
try:
    from playwright.sync_api import sync_playwright
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False
    print("⚠️  Playwright not installed. Run: pip install playwright && playwright install chromium")
    print("   Playwright-based scrapers will be skipped.")

# ------------------------
# API CLIENT SETUP
# ------------------------
httpx_client = httpx.Client(verify=False)

# Use environment variables only; do not hardcode secrets in source.
client = AzureOpenAI(
    api_key=os.environ.get("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT"),
    api_version="2024-12-01-preview",
    http_client=httpx_client
)

# ============================================================
# CONFIG - ALL SITES
# ============================================================
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"}
MAX_PAGES = 5
BATCH_SIZE = 50
MAX_WORKERS = 5
MAX_JOBS_PER_CATEGORY = 100

# --- Freelancer.in ---
FREELANCER_IN_URL = "https://www.freelancer.in"
FREELANCER_IN_CATEGORIES = [
    "ai-agents", "ai-chatbot-development", "ai-model-development",
    "large-language-models-llms"
]

# --- We Work Remotely (BeautifulSoup) ---
WWR_BASE_URL = "https://weworkremotely.com"
WWR_CATEGORIES = [
    "remote-back-end-programming-jobs",
    "remote-full-stack-programming-jobs",
    "remote-devops-sysadmin-jobs",
    "all-other-remote-jobs",
]

# --- Remote.co (BeautifulSoup) ---
REMOTECO_BASE_URL = "https://remote.co"
REMOTECO_CATEGORIES = [
    "developer",
    "it",
]

# --- RemoteOK (requests: public API + AI jobs HTML) ---
REMOTEOK_AI_JOBS_URL = "https://remoteok.com/remote-ai-jobs"
REMOTEOK_API_URL = "https://remoteok.com/api"

# --- Guru (requests + BeautifulSoup; /d/jobs/... 404s — use mobile find URL) ---
GURU_AI_JOBS_URL = "https://www.guru.com/m/find/freelance-jobs/artificial-intelligence-(ai)/"

# --- PeoplePerHour (requests; listings are SSR on this path) ---
PEOPLEPERHOUR_AI_JOBS_URL = "https://www.peopleperhour.com/freelance-jobs/artificial-intelligence"

# --- SimplyHired (requests; often Cloudflare-403 without a real browser) ---
SIMPLYHIRED_AI_SEARCH_URL = "https://www.simplyhired.com/search?q=artificial+intelligence"

# --- Playwright-powered sites (Upwork/Fiverr — often blocked; optional) ---
PLAYWRIGHT_SITES = {
    "Upwork": {
        "url": "https://www.upwork.com/nx/search/jobs/?q=artificial%20intelligence&sort=recency",
        "wait": "[data-test='job-tile-list'], .job-tile, article, section",
        "challenge_wait": 15,  # Cloudflare challenge
    },
    "Fiverr": {
        "url": "https://www.fiverr.com/search/gigs?query=artificial+intelligence&source=top-bar",
        "wait": ".gig-card-layout, .gig-wrapper, [class*='gig-card'], article",
        "challenge_wait": 15,  # Bot detection page
    },
}


# ============================================================
# UTILITY
# ============================================================
def create_job_hash(job):
    job_string = f"{job['title']}{job['url']}"
    return hashlib.md5(job_string.encode()).hexdigest()


def save_checkpoint(data, filename):
    with open(filename, 'wb') as f:
        pickle.dump(data, f)


def load_checkpoint(filename):
    try:
        with open(filename, 'rb') as f:
            return pickle.load(f)
    except Exception:
        return None


def deduplicate_jobs(jobs):
    seen = set()
    unique = []
    for job in jobs:
        h = create_job_hash(job)
        if h not in seen:
            seen.add(h)
            unique.append(job)
    return unique


# ============================================================
# BEAUTIFULSOUP SCRAPERS (requests-based, fast)
# ============================================================

# --- 1. Freelancer.in ---
def scrape_freelancer_in(category):
    print(f"🔍 [Freelancer.in] Scraping: {category}")
    jobs = []
    seen = set()

    for page in range(1, MAX_PAGES + 1):
        try:
            url = (f"{FREELANCER_IN_URL}/jobs/{category}/{page}/"
                   if page > 1 else f"{FREELANCER_IN_URL}/jobs/{category}/")
            resp = requests.get(url, headers=HEADERS, verify=False, timeout=10)
            if resp.status_code != 200:
                continue

            soup = BeautifulSoup(resp.content, 'html.parser')
            cards = soup.find_all('div', class_=['JobSearchCard-item'])
            if not cards:
                break

            for card in cards:
                if len(jobs) >= MAX_JOBS_PER_CATEGORY:
                    break
                try:
                    a = card.find('a')
                    if not a:
                        continue
                    job = {
                        'title': a.get_text(strip=True),
                        'url': FREELANCER_IN_URL + a.get('href', ''),
                        'skills': [t.get_text(strip=True) for t in card.find_all('span', class_='text')[:5]],
                        'source_category': category,
                        'source_site': 'Freelancer.in'
                    }
                    h = create_job_hash(job)
                    if h not in seen:
                        seen.add(h)
                        jobs.append(job)
                except Exception:
                    continue

            if len(jobs) >= MAX_JOBS_PER_CATEGORY:
                break
            time.sleep(0.5)
        except Exception as e:
            print(f"  ❌ Error page {page}: {e}")
            continue

    jobs = jobs[:MAX_JOBS_PER_CATEGORY]
    print(f"  ✅ {len(jobs)} jobs from Freelancer.in/{category}")
    return jobs


# --- 2. We Work Remotely ---
def scrape_weworkremotely(category):
    print(f"🔍 [WWR] Scraping: {category}")
    jobs = []
    seen = set()

    try:
        url = f"{WWR_BASE_URL}/categories/{category}"
        resp = requests.get(url, headers=HEADERS, timeout=15)
        if resp.status_code != 200:
            print(f"  ❌ WWR returned {resp.status_code}")
            return jobs

        soup = BeautifulSoup(resp.content, 'html.parser')
        links = soup.find_all('a', href=lambda h: h and '/remote-jobs/' in h and '/new' not in h)

        for link in links:
            try:
                href = link.get('href', '')
                if '/remote-jobs/' not in href or href.count('/') < 2:
                    continue

                title_parts = []
                for child in link.stripped_strings:
                    title_parts.append(child)

                title = ' '.join(title_parts).strip()
                if not title or len(title) < 5:
                    continue

                full_url = href if href.startswith('http') else WWR_BASE_URL + href

                job = {
                    'title': title,
                    'url': full_url,
                    'skills': [],
                    'source_category': f"wwr-{category}",
                    'source_site': 'WeWorkRemotely'
                }

                h = create_job_hash(job)
                if h not in seen:
                    seen.add(h)
                    jobs.append(job)
            except Exception:
                continue

        time.sleep(1)
    except Exception as e:
        print(f"  ❌ WWR error: {e}")

    jobs = jobs[:MAX_JOBS_PER_CATEGORY]
    print(f"  ✅ {len(jobs)} jobs from WWR/{category}")
    return jobs


# --- 3. Remote.co ---
def scrape_remoteco(category):
    print(f"🔍 [Remote.co] Scraping: {category}")
    jobs = []
    seen = set()

    for page in range(1, MAX_PAGES + 1):
        try:
            url = (f"{REMOTECO_BASE_URL}/remote-jobs/{category}?page={page}"
                   if page > 1 else f"{REMOTECO_BASE_URL}/remote-jobs/{category}/")
            resp = requests.get(url, headers=HEADERS, timeout=15)
            if resp.status_code != 200:
                continue

            soup = BeautifulSoup(resp.content, 'html.parser')
            job_links = soup.find_all('a', href=lambda h: h and '/job-details/' in h)

            for link in job_links:
                try:
                    href = link.get('href', '')
                    title = link.get_text(strip=True)
                    if not title or len(title) < 5 or title == 'Save Job':
                        continue

                    full_url = href if href.startswith('http') else REMOTECO_BASE_URL + href

                    job = {
                        'title': title,
                        'url': full_url,
                        'skills': [],
                        'source_category': f"remoteco-{category}",
                        'source_site': 'Remote.co'
                    }

                    h = create_job_hash(job)
                    if h not in seen:
                        seen.add(h)
                        jobs.append(job)
                except Exception:
                    continue

            time.sleep(1)
        except Exception as e:
            print(f"  ❌ Remote.co error page {page}: {e}")
            continue

    jobs = jobs[:MAX_JOBS_PER_CATEGORY]
    print(f"  ✅ {len(jobs)} jobs from Remote.co/{category}")
    return jobs


# --- RemoteOK (no Playwright: HTML AI page + public JSON API) ---
_REMOTEOK_API_AI = re.compile(
    r"machine learning|artificial intelligence|\bllm\b|openai|gpt-4|gpt-3|langchain|"
    r"tensorflow|pytorch|deep learning|generative ai|computer vision|\bnlp\b|data scientist|"
    r"neural net|chatbot|ai engineer|ai developer|\bml engineer\b|staff ai|applied ai|ai research",
    re.I,
)

_REMOTEOK_TAG_EXACT = frozenset(
    "ai ml nlp llm gpt tensorflow pytorch langchain analytics openai generative "
    "machine-learning deep-learning data-science computer-vision neural chatbot".split()
)


def _remoteok_row_matches_ai(row):
    """Match AI-ish jobs using title + tags only (avoid API legal/boilerplate in description)."""
    pos = (row.get("position") or "").lower()
    tags = [str(t).strip().lower().replace(" ", "-") for t in (row.get("tags") or [])]
    blob = pos + " " + " ".join(tags)
    if _REMOTEOK_API_AI.search(blob):
        return True
    return any(t in _REMOTEOK_TAG_EXACT for t in tags)


def scrape_remoteok_requests():
    # RemoteOK serves empty placeholder rows in static HTML; use the public JSON API only.
    print("🔍 [RemoteOK] Scraping (public API, no Playwright)")
    jobs = []
    seen = set()

    def _add(job):
        h = create_job_hash(job)
        if h not in seen:
            seen.add(h)
            jobs.append(job)

    try:
        r = requests.get(REMOTEOK_API_URL, headers=HEADERS, timeout=30, verify=False)
        if r.status_code != 200:
            print(f"  ⚠️  RemoteOK API returned {r.status_code}")
        else:
            data = r.json()
            for row in data:
                if not isinstance(row, dict) or not row.get("position"):
                    continue
                if len(jobs) >= MAX_JOBS_PER_CATEGORY:
                    break
                if not _remoteok_row_matches_ai(row):
                    continue
                href = row.get("url") or row.get("apply_url") or ""
                if href and not href.startswith("http"):
                    href = "https://remoteok.com" + href
                url = href or REMOTEOK_AI_JOBS_URL
                tags = [str(t).strip() for t in (row.get("tags") or [])[:5]]
                job = {
                    "title": row["position"].strip(),
                    "url": url,
                    "skills": tags,
                    "source_category": "remoteok-ai",
                    "source_site": "RemoteOK",
                }
                _add(job)
            # If the feed had almost no AI-tagged rows, take recent entries so the pipeline still sees listings.
            if len(jobs) < 5:
                for row in data:
                    if not isinstance(row, dict) or not row.get("position"):
                        continue
                    if len(jobs) >= MAX_JOBS_PER_CATEGORY:
                        break
                    href = row.get("url") or row.get("apply_url") or ""
                    if href and not href.startswith("http"):
                        href = "https://remoteok.com" + href
                    url = href or REMOTEOK_AI_JOBS_URL
                    tags = [str(t).strip() for t in (row.get("tags") or [])[:5]]
                    job = {
                        "title": row["position"].strip(),
                        "url": url,
                        "skills": tags,
                        "source_category": "remoteok-recent",
                        "source_site": "RemoteOK",
                    }
                    _add(job)
    except Exception as e:
        print(f"  ❌ RemoteOK API error: {e}")

    jobs = jobs[:MAX_JOBS_PER_CATEGORY]
    print(f"  ✅ {len(jobs)} jobs from RemoteOK")
    return jobs


_GURU_JOB_PATH = re.compile(r"^/jobs/[^/]+/\d+$")


def scrape_guru_requests():
    print("🔍 [Guru] Scraping (requests, no Playwright)")
    jobs = []
    seen = set()
    try:
        r = requests.get(GURU_AI_JOBS_URL, headers=HEADERS, timeout=25, verify=False)
        if r.status_code != 200:
            print(f"  ❌ Guru returned {r.status_code}")
            return jobs
        soup = BeautifulSoup(r.content, "html.parser")
        for a in soup.find_all("a", href=True):
            raw = a["href"].split("?", 1)[0].rstrip("/")
            if raw.startswith("https://www.guru.com"):
                path = raw[len("https://www.guru.com") :]
            elif raw.startswith("/"):
                path = raw
            else:
                continue
            if not _GURU_JOB_PATH.match(path):
                continue
            title = a.get_text(strip=True)
            if not title or len(title) < 5:
                continue
            url = "https://www.guru.com" + path
            job = {
                "title": title,
                "url": url,
                "skills": [],
                "source_category": "guru-ai",
                "source_site": "Guru",
            }
            h = create_job_hash(job)
            if h not in seen:
                seen.add(h)
                jobs.append(job)
            if len(jobs) >= MAX_JOBS_PER_CATEGORY:
                break
        time.sleep(0.5)
    except Exception as e:
        print(f"  ❌ Guru error: {e}")
    jobs = jobs[:MAX_JOBS_PER_CATEGORY]
    print(f"  ✅ {len(jobs)} jobs from Guru")
    return jobs


_PPH_JOB_HREF = re.compile(r"/freelance-jobs/artificial-intelligence/.+-\d+$")


def scrape_peopleperhour_requests():
    print("🔍 [PeoplePerHour] Scraping (requests, no Playwright)")
    jobs = []
    seen = set()
    try:
        r = requests.get(PEOPLEPERHOUR_AI_JOBS_URL, headers=HEADERS, timeout=25, verify=False)
        if r.status_code != 200:
            print(f"  ❌ PeoplePerHour returned {r.status_code}")
            return jobs
        soup = BeautifulSoup(r.content, "html.parser")
        for a in soup.select("a[href*='/freelance-jobs/artificial-intelligence/']"):
            raw = a.get("href", "")
            href = raw.split("?", 1)[0].rstrip("/")
            if not _PPH_JOB_HREF.search(href):
                continue
            title = a.get_text(strip=True)
            if not title or len(title) < 3:
                continue
            url = href if href.startswith("http") else "https://www.peopleperhour.com" + href
            job = {
                "title": title,
                "url": url,
                "skills": [],
                "source_category": "pph-ai",
                "source_site": "PeoplePerHour",
            }
            h = create_job_hash(job)
            if h not in seen:
                seen.add(h)
                jobs.append(job)
            if len(jobs) >= MAX_JOBS_PER_CATEGORY:
                break
        time.sleep(0.5)
    except Exception as e:
        print(f"  ❌ PeoplePerHour error: {e}")
    jobs = jobs[:MAX_JOBS_PER_CATEGORY]
    print(f"  ✅ {len(jobs)} jobs from PeoplePerHour")
    return jobs


def scrape_simplyhired_requests():
    print("🔍 [SimplyHired] Scraping (requests, no Playwright)")
    jobs = []
    seen = set()
    base = SIMPLYHIRED_AI_SEARCH_URL
    try:
        for page in range(1, min(MAX_PAGES, 3) + 1):
            if len(jobs) >= MAX_JOBS_PER_CATEGORY:
                break
            if page == 1:
                url = base
            else:
                start = (page - 1) * 10
                url = f"{base}&pn={page}&start={start}"
            r = requests.get(url, headers=HEADERS, timeout=25, verify=False)
            if r.status_code == 403:
                print("  ⚠️  SimplyHired returned 403 (Cloudflare) — try from another network or browser")
                break
            if r.status_code != 200:
                print(f"  ⚠️  SimplyHired page {page}: HTTP {r.status_code}")
                break
            soup = BeautifulSoup(r.content, "html.parser")
            for j in extract_simplyhired(soup, "SimplyHired"):
                h = create_job_hash(j)
                if h not in seen:
                    seen.add(h)
                    jobs.append(j)
                if len(jobs) >= MAX_JOBS_PER_CATEGORY:
                    break
            time.sleep(1.0)
    except Exception as e:
        print(f"  ❌ SimplyHired error: {e}")
    jobs = jobs[:MAX_JOBS_PER_CATEGORY]
    print(f"  ✅ {len(jobs)} jobs from SimplyHired")
    return jobs


# ============================================================
# PLAYWRIGHT SCRAPERS (for JS-rendered / anti-bot sites)
# ============================================================

def create_playwright_browser():
    pw = sync_playwright().start()
    browser = pw.chromium.launch(headless=True)
    context = browser.new_context(
        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
        viewport={"width": 1920, "height": 1080},
        locale="en-US",
    )
    return pw, browser, context


def _playwright_worker(site_name, url, wait_selector, extract_fn, max_pages, result_list, challenge_wait=0):
    """Run Playwright in a separate thread to avoid asyncio loop conflicts."""
    try:
        pw, browser, context = create_playwright_browser()
        page = context.new_page()

        for pg in range(1, max_pages + 1):
            try:
                page_url = url if pg == 1 else f"{url}&page={pg}"
                page.goto(page_url, timeout=60000, wait_until="domcontentloaded")

                # Wait for Cloudflare/bot challenge to resolve
                if challenge_wait > 0:
                    print(f"  ⏳ Waiting {challenge_wait}s for challenge page...")
                    time.sleep(challenge_wait)
                    # Check if still on challenge page
                    title = page.title().lower()
                    if 'moment' in title or 'human' in title or 'blocked' in title:
                        print(f"  ⚠️  Still on challenge page, waiting more...")
                        time.sleep(10)

                try:
                    page.wait_for_selector(wait_selector, timeout=20000)
                except Exception:
                    time.sleep(5)

                page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                time.sleep(2)

                html = page.content()
                # Check if blocked
                if 'blocked' in page.title().lower():
                    print(f"  ❌ {site_name} blocked by corporate proxy")
                    break

                soup = BeautifulSoup(html, 'html.parser')
                page_jobs = extract_fn(soup, site_name)
                result_list.extend(page_jobs)

                print(f"  📄 Page {pg}: found {len(page_jobs)} jobs")
                time.sleep(3)

            except Exception as e:
                print(f"  ❌ {site_name} page {pg} error: {str(e)[:100]}")
                continue

        browser.close()
        pw.stop()

    except Exception as e:
        print(f"  ❌ {site_name} browser error: {str(e)[:100]}")


def scrape_with_playwright(site_name, url, wait_selector, extract_fn, max_pages=2, challenge_wait=0):
    print(f"🌐 [Playwright] Scraping {site_name}...")
    jobs = []

    # Run in a separate thread to avoid asyncio event loop conflict
    t = threading.Thread(
        target=_playwright_worker,
        args=(site_name, url, wait_selector, extract_fn, max_pages, jobs, challenge_wait)
    )
    t.start()
    t.join(timeout=180)  # 3 min max per site

    jobs = jobs[:MAX_JOBS_PER_CATEGORY]
    print(f"  ✅ Total {len(jobs)} jobs from {site_name}")
    return jobs


# --- RemoteOK extractor ---
def extract_remoteok(soup, site_name):
    jobs = []
    for row in soup.select('tr.job'):
        try:
            title_el = row.select_one('h2[itemprop="title"], h2, td.company_and_position h2')
            link_el = row.select_one('a[itemprop="url"], a[href*="/remote-jobs/"]')
            if not title_el:
                continue
            title = title_el.get_text(strip=True)
            href = link_el.get('href', '') if link_el else ''
            tags = [t.get_text(strip=True) for t in row.select('.tag h3, .tag')[:5]]
            url = ('https://remoteok.com' + href) if href and not href.startswith('http') else href
            jobs.append({
                'title': title,
                'url': url or 'https://remoteok.com/remote-ai-jobs',
                'skills': tags,
                'source_category': 'remoteok-ai',
                'source_site': 'RemoteOK'
            })
        except Exception:
            continue
    return jobs


# --- Guru extractor ---
def extract_guru(soup, site_name):
    jobs = []
    cards = soup.select('.jobRecord, .serviceListing, article, .job-listing, [class*="job"]')
    for card in cards:
        try:
            title_el = card.select_one('a[href*="/jobs/"], h3 a, h2 a, .jobRecord__title a')
            if not title_el:
                continue
            title = title_el.get_text(strip=True)
            href = title_el.get('href', '')
            skills = [s.get_text(strip=True) for s in card.select('.skillsList__skill, .skill, [class*="skill"]')[:5]]
            url = ('https://www.guru.com' + href) if href and not href.startswith('http') else href
            jobs.append({
                'title': title,
                'url': url,
                'skills': skills,
                'source_category': 'guru-ai',
                'source_site': 'Guru'
            })
        except Exception:
            continue
    return jobs


# --- PeoplePerHour extractor ---
def extract_peopleperhour(soup, site_name):
    jobs = []
    cards = soup.select('.je--listing, .job-listing, article, [class*="listing"], [class*="job"]')
    for card in cards:
        try:
            title_el = card.select_one('a[href*="/freelance"], h3 a, h2 a, .je--listing__title a')
            if not title_el:
                continue
            title = title_el.get_text(strip=True)
            href = title_el.get('href', '')
            skills = [s.get_text(strip=True) for s in card.select('.skill, .tag, [class*="skill"]')[:5]]
            url = href if href.startswith('http') else 'https://www.peopleperhour.com' + href
            jobs.append({
                'title': title,
                'url': url,
                'skills': skills,
                'source_category': 'pph-ai',
                'source_site': 'PeoplePerHour'
            })
        except Exception:
            continue
    return jobs


# --- SimplyHired extractor ---
def extract_simplyhired(soup, site_name):
    jobs = []
    cards = soup.select('[data-testid="searchSerpJob"], .jobposting-subtitle, article, .SerpJob, [class*="job"]')
    for card in cards:
        try:
            title_el = card.select_one('a[data-testid="searchSerpJobTitle"], h2 a, h3 a, a[href*="/job/"]')
            if not title_el:
                continue
            title = title_el.get_text(strip=True)
            href = title_el.get('href', '')
            url = href if href.startswith('http') else 'https://www.simplyhired.com' + href
            jobs.append({
                'title': title,
                'url': url,
                'skills': [],
                'source_category': 'simplyhired-ai',
                'source_site': 'SimplyHired'
            })
        except Exception:
            continue
    return jobs


# --- Upwork extractor ---
def extract_upwork(soup, site_name):
    jobs = []
    cards = soup.select('[data-test="job-tile-list"] section, .job-tile, article, [class*="job-tile"]')
    for card in cards:
        try:
            title_el = card.select_one('a[data-test="job-tile-title-link"], h2 a, h3 a, a[href*="/jobs/"]')
            if not title_el:
                continue
            title = title_el.get_text(strip=True)
            href = title_el.get('href', '')
            skills = [s.get_text(strip=True) for s in card.select('[data-test="token"] span, .skill, [class*="skill"]')[:5]]
            url = href if href.startswith('http') else 'https://www.upwork.com' + href
            jobs.append({
                'title': title,
                'url': url,
                'skills': skills,
                'source_category': 'upwork-ai',
                'source_site': 'Upwork'
            })
        except Exception:
            continue
    return jobs


# --- Fiverr extractor ---
def extract_fiverr(soup, site_name):
    jobs = []
    cards = soup.select('.gig-card-layout, .gig-wrapper, [class*="gig-card"], .basic-gig-card')
    for card in cards:
        try:
            title_el = card.select_one('a[href*="/"] h3, a[href*="/"] p, h3, .text-display-7, [class*="title"]')
            link_el = card.select_one('a[href*="/"]')
            if not title_el:
                continue
            title = title_el.get_text(strip=True)
            if not title or len(title) < 5:
                continue
            href = link_el.get('href', '') if link_el else ''
            url = href if href.startswith('http') else 'https://www.fiverr.com' + href
            # Extract metadata tags if available
            tags = [t.get_text(strip=True) for t in card.select('[class*="tag"], [class*="meta"], .seller-info')[:5]]
            jobs.append({
                'title': title,
                'url': url,
                'skills': tags,
                'source_category': 'fiverr-ai',
                'source_site': 'Fiverr'
            })
        except Exception:
            continue
    return jobs


# Map site names to extractors (Playwright: Upwork/Fiverr only; other sites use requests in Phase A)
PLAYWRIGHT_EXTRACTORS = {
    "Upwork": extract_upwork,
    "Fiverr": extract_fiverr,
}


# ============================================================
# MASTER SCRAPE FUNCTION - ALL SITES
# ============================================================

def scrape_all_sites():
    all_jobs = []

    # ------ PHASE A: BeautifulSoup scrapers (parallel) ------
    print("\n" + "=" * 60)
    print("📊 PHASE A: BeautifulSoup scrapers (fast, parallel)")
    print("=" * 60)

    bs_tasks = []
    bs_tasks.extend([(scrape_freelancer_in, cat) for cat in FREELANCER_IN_CATEGORIES])
    bs_tasks.extend([(scrape_weworkremotely, cat) for cat in WWR_CATEGORIES])
    bs_tasks.extend([(scrape_remoteco, cat) for cat in REMOTECO_CATEGORIES])

    bs_no_arg = [
        scrape_remoteok_requests,
        scrape_guru_requests,
        scrape_peopleperhour_requests,
        scrape_simplyhired_requests,
    ]

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(fn, arg) for fn, arg in bs_tasks]
        futures.extend(executor.submit(fn) for fn in bs_no_arg)
        for future in futures:
            try:
                result = future.result(timeout=120)
                all_jobs.extend(result)
            except Exception as e:
                print(f"  ❌ Task failed: {e}")

    bs_count = len(all_jobs)
    print(f"\n📊 BeautifulSoup total: {bs_count} jobs")

    # ------ PHASE B: Playwright scrapers (sequential) ------
    if PLAYWRIGHT_AVAILABLE:
        print("\n" + "=" * 60)
        print("🌐 PHASE B: Playwright scrapers (JS-rendered sites)")
        print("=" * 60)

        for site_name, config in PLAYWRIGHT_SITES.items():
            try:
                extractor = PLAYWRIGHT_EXTRACTORS[site_name]
                site_jobs = scrape_with_playwright(
                    site_name=site_name,
                    url=config["url"],
                    wait_selector=config["wait"],
                    extract_fn=extractor,
                    max_pages=2,
                    challenge_wait=config.get("challenge_wait", 0)
                )
                all_jobs.extend(site_jobs)
            except Exception as e:
                print(f"  ❌ {site_name} failed entirely: {str(e)[:100]}")
                continue

        pw_count = len(all_jobs) - bs_count
        print(f"\n📊 Playwright total: {pw_count} jobs")
    else:
        print("\n⚠️  Skipping Playwright scrapers (not installed)")

    # ------ Deduplicate ------
    unique_jobs = deduplicate_jobs(all_jobs)
    print(f"\n🎯 Grand total: {len(unique_jobs)} unique jobs (from {len(all_jobs)} raw)")

    return unique_jobs


# ============================================================
# CLASSIFICATION
# ============================================================

def classify_job_with_api(job):
    prompt = f"""
You are an expert AI job analyst.

Classify the following freelancing job into ONE category only.

Allowed Categories:
1. Generative AI / LLM
2. AI Agent / Autonomous Systems
3. Chatbot Development
4. Machine Learning Model
5. Forecasting / Time Series
6. Computer Vision
7. NLP (Non-LLM)
8. Data Science / Analytics
9. AI Integration / API
10. Other

Job Title:
{job['title']}

Mentioned Skills / Tags:
{', '.join(job.get('skills', []))}

Source Category:
{job.get('source_category', 'Unknown')}

Source Site:
{job.get('source_site', 'Unknown')}

Return STRICT JSON:
{{
  "job_type": "<category>",
  "key_skills": ["skill1", "skill2"],
  "confidence": 0.0-1.0,
  "reason": "short justification"
}}
"""

    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are an AI job classification expert. Always respond with valid JSON only."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=300,
                temperature=0.3
            )

            result = response.choices[0].message.content.strip()

            try:
                return json.loads(result)
            except json.JSONDecodeError:
                if "```json" in result:
                    json_start = result.find("```json") + 7
                    json_end = result.find("```", json_start)
                    return json.loads(result[json_start:json_end].strip())
                else:
                    raise Exception("Invalid JSON response")

        except Exception as e:
            print(f"  ⚠️  API attempt {attempt + 1} failed: {str(e)[:100]}")
            if attempt == max_retries - 1:
                return classify_job_fallback(job)
            time.sleep(2 ** attempt)

    return classify_job_fallback(job)


def classify_job_fallback(job):
    title = job['title'].lower()
    skills = ' '.join(job.get('skills', [])).lower()
    combined = f"{title} {skills}"

    rules = [
        (['chatbot', 'chat bot', 'conversational'], 'Chatbot Development'),
        (['computer vision', 'object detection', 'image recognition', 'opencv'], 'Computer Vision'),
        (['llm', 'gpt', 'language model', 'openai', 'generative ai'], 'Generative AI / LLM'),
        (['machine learning', 'ml model', 'prediction', 'classification model'], 'Machine Learning Model'),
        (['forecast', 'time series', 'prophet', 'arima'], 'Forecasting / Time Series'),
        (['nlp', 'text mining', 'sentiment analysis', 'text classification'], 'NLP (Non-LLM)'),
        (['data analysis', 'analytics', 'visualization', 'dashboard', 'data science'], 'Data Science / Analytics'),
        (['ai agent', 'autonomous', 'automation', 'n8n', 'zapier'], 'AI Agent / Autonomous Systems'),
        (['api integration', 'ai api', 'ai integration'], 'AI Integration / API'),
    ]

    for keywords, category in rules:
        if any(kw in combined for kw in keywords):
            return {'job_type': category, 'key_skills': [], 'confidence': 0.7,
                    'reason': f'Fallback: matched keywords for {category}'}

    return {'job_type': 'Other', 'key_skills': [], 'confidence': 0.5,
            'reason': 'Fallback - no clear AI category match'}


def _classify_single_job(job):
    """Classify a single job - used by ThreadPoolExecutor"""
    try:
        classification = classify_job_with_api(job)
        job['classification'] = json.dumps(classification)
        return job
    except Exception as e:
        # Fallback on any error
        job['classification'] = json.dumps(classify_job_fallback(job))
        return job


def process_jobs_in_batches_with_api(jobs):
    """Process jobs with concurrent API calls (3 workers) + checkpointing"""
    classified_jobs = []
    API_WORKERS = 3  # Concurrent API calls (stay under rate limits)
    CHECKPOINT_EVERY = 50

    total = len(jobs)
    print(f"🧠 Classifying {total} jobs with {API_WORKERS} concurrent workers...")

    for i in range(0, total, BATCH_SIZE):
        batch = jobs[i:i + BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        total_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE

        print(f"  📦 Batch {batch_num}/{total_batches} ({len(batch)} jobs)")

        # Concurrent classification within each batch
        with ThreadPoolExecutor(max_workers=API_WORKERS) as executor:
            results = list(executor.map(_classify_single_job, batch))

        classified_jobs.extend([r for r in results if r is not None])

        # Checkpoint
        if len(classified_jobs) >= CHECKPOINT_EVERY and len(classified_jobs) % CHECKPOINT_EVERY < BATCH_SIZE:
            save_checkpoint(classified_jobs, 'checkpoint_api.pkl')
            print(f"  💾 Checkpoint: {len(classified_jobs)}/{total} jobs")

        print(f"  ✅ Batch {batch_num} done ({len(classified_jobs)}/{total} total)")
        time.sleep(1)  # Brief pause between batches

    # Final checkpoint
    save_checkpoint(classified_jobs, 'checkpoint_api.pkl')
    print(f"🎯 Classification complete: {len(classified_jobs)} jobs")
    return classified_jobs


# ============================================================
# HTML REPORT (updated with source_site)
# ============================================================

def create_fast_html_report(classified_jobs):
    categories = defaultdict(list)
    site_counts = defaultdict(int)

    for job in classified_jobs:
        try:
            classification = json.loads(job['classification'])
            job_type = classification.get('job_type', 'Other')
            source_site = job.get('source_site', 'Unknown')
            site_counts[source_site] += 1
            categories[job_type].append({
                'title': job['title'],
                'url': job['url'],
                'confidence': classification.get('confidence', 0),
                'reason': classification.get('reason', ''),
                'key_skills': classification.get('key_skills', []),
                'category': job.get('source_category', 'Unknown'),
                'source_site': source_site,
                'skills': job.get('skills', [])
            })
        except Exception:
            continue

    site_stats_html = ""
    for site, count in sorted(site_counts.items(), key=lambda x: x[1], reverse=True):
        pct = (count / len(classified_jobs)) * 100 if classified_jobs else 0
        site_stats_html += f"<div class='summary-card'><h3>{count}</h3><p>{site} ({pct:.0f}%)</p></div>"

    html = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>AI Jobs Analysis - Multi-Site Report</title>
    <style>
        body {{ font-family: Arial; margin: 20px; background: #f5f5f5; }}
        .header {{ background: linear-gradient(45deg, #667eea, #764ba2); color: white; padding: 20px; border-radius: 10px; text-align: center; }}
        .summary {{ display: flex; flex-wrap: wrap; justify-content: center; gap: 15px; margin: 20px 0; }}
        .summary-card {{ background: white; padding: 15px 25px; border-radius: 8px; text-align: center; box-shadow: 0 2px 5px rgba(0,0,0,0.1); min-width: 120px; }}
        .category {{ background: white; margin: 20px 0; border-radius: 10px; overflow: hidden; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
        .category-header {{ background: #4CAF50; color: white; padding: 15px; font-size: 1.2em; }}
        .job-item {{ padding: 15px; border-bottom: 1px solid #eee; }}
        .job-title {{ font-weight: bold; color: #2c3e50; margin-bottom: 8px; }}
        .job-meta {{ font-size: 0.9em; color: #666; margin: 5px 0; }}
        .confidence {{ background: #e3f2fd; color: #1976d2; padding: 2px 6px; border-radius: 3px; }}
        .source-badge {{ background: #fce4ec; color: #c62828; padding: 2px 8px; border-radius: 3px; font-size: 0.85em; font-weight: bold; }}
        .reason {{ background: #f0f0f0; padding: 8px; border-radius: 4px; font-style: italic; margin-top: 8px; }}
        .skills {{ margin: 8px 0; }}
        .skill-tag {{ background: #e8f5e8; color: #2e7d32; padding: 3px 8px; border-radius: 12px; font-size: 0.8em; margin-right: 5px; display: inline-block; margin-bottom: 3px; }}
        .stats {{ background: #fff; padding: 20px; border-radius: 10px; margin: 20px 0; }}
        .stat-item {{
            display: inline-block; margin: 10px 20px; padding: 15px 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white; border-radius: 12px;
            box-shadow: 0 3px 10px rgba(102, 126, 234, 0.3);
            transition: all 0.3s ease; cursor: pointer; border: none;
        }}
        .stat-item:hover {{ transform: translateY(-3px); box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4); }}
        .stat-item:nth-child(even) {{ background: linear-gradient(135deg, #4CAF50, #45a049); }}
        .stat-item:nth-child(3n) {{ background: linear-gradient(135deg, #FF6B6B, #ee5a24); }}
        .stat-item:nth-child(4n) {{ background: linear-gradient(135deg, #ffa726, #fb8c00); }}
        .stat-item:nth-child(5n) {{ background: linear-gradient(135deg, #ab47bc, #8e24aa); }}
        .stat-link {{ text-decoration: none; color: white; display: block; font-weight: 500; }}
        .navigation {{ background: #fff; padding: 15px; border-radius: 10px; margin: 20px 0; text-align: center; }}
        .nav-link {{
            display: inline-block; margin: 5px 10px; padding: 10px 18px;
            background: linear-gradient(135deg, #667eea, #764ba2);
            color: white; text-decoration: none; border-radius: 25px;
            font-size: 0.9em; font-weight: 500; transition: all 0.3s ease;
            box-shadow: 0 2px 8px rgba(102, 126, 234, 0.3);
        }}
        .nav-link:hover {{ transform: translateY(-2px); box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4); }}
        html {{ scroll-behavior: smooth; }}
    </style>
</head>
<body>
    <div class="header" id="top">
        <h1>🚀 AI Jobs Analysis - Multi-Site Report</h1>
        <p>Total Jobs: {len(classified_jobs)} | Categories: {len(categories)} | Sources: {len(site_counts)}</p>
    </div>

    <div class="summary">
        <div class="summary-card"><h3>{len(classified_jobs)}</h3><p>Total Jobs</p></div>
        <div class="summary-card"><h3>{len(categories)}</h3><p>Categories</p></div>
        <div class="summary-card"><h3>{len(site_counts)}</h3><p>Source Sites</p></div>
        <div class="summary-card"><h3>{sum(1 for c in categories if c != 'Other')}</h3><p>AI-Related</p></div>
    </div>

    <h2 style="text-align:center;">📡 Jobs Per Source Site</h2>
    <div class="summary">{site_stats_html}</div>

    <div class="stats">
        <h2>📊 Category Distribution (Click to Jump):</h2>
"""

    sorted_categories = sorted(categories.items(), key=lambda x: len(x[1]), reverse=True)
    for cat, cat_jobs in sorted_categories:
        pct = (len(cat_jobs) / len(classified_jobs)) * 100
        anchor = cat.lower().replace(' ', '-').replace('/', '-').replace('(', '').replace(')', '')
        html += f"""
        <div class="stat-item">
            <a href="#{anchor}" class="stat-link"><strong>{cat}</strong><br>{len(cat_jobs)} jobs ({pct:.1f}%)</a>
        </div>"""

    html += "</div><div class='navigation'><h3>Quick Navigation:</h3>"

    for cat, cat_jobs in sorted_categories[:10]:
        anchor = cat.lower().replace(' ', '-').replace('/', '-').replace('(', '').replace(')', '')
        html += f'<a href="#{anchor}" class="nav-link">{cat} ({len(cat_jobs)})</a>'

    html += "</div>"

    for cat, cat_jobs in sorted_categories:
        anchor = cat.lower().replace(' ', '-').replace('/', '-').replace('(', '').replace(')', '')
        html += f"""
    <div class="category" id="{anchor}">
        <div class="category-header">
            {cat} ({len(cat_jobs)} jobs)
            <span style="float:right;font-size:0.8em;">
                <a href="#top" style="color:white;text-decoration:none;">↑ Back to Top</a>
            </span>
        </div>
        <div class="job-list">"""

        for job in cat_jobs[:25]:
            skills_html = ''.join([f"<span class='skill-tag'>{s}</span>" for s in job['skills'][:5]])
            key_skills_html = ''.join([f"<span class='skill-tag' style='background:#fff3cd;color:#856404;'>{s}</span>" for s in job['key_skills'][:3]])

            html += f"""
            <div class="job-item">
                <div class="job-title"><a href="{job['url']}" target="_blank">{job['title']}</a></div>
                <div class="job-meta">
                    <span class="source-badge">{job['source_site']}</span> |
                    Confidence: <span class="confidence">{int(job['confidence'] * 100)}%</span> |
                    Category: {job['category']}
                </div>
                <div class="skills">
                    Skills: {skills_html}
                    {f'<br>AI-Identified: {key_skills_html}' if key_skills_html else ''}
                </div>
                <div class="reason">Reason: {job['reason']}</div>
            </div>"""

        if len(cat_jobs) > 25:
            html += f"<div class='job-item'><em>... and {len(cat_jobs) - 25} more jobs</em></div>"

        html += "</div></div>"

    html += f"""
    <div style="text-align:center;margin-top:30px;color:#666;">
        <p>Report generated with multi-site scraping + Azure OpenAI classification</p>
        <p>Sources: {', '.join(site_counts.keys())}</p>
        <a href="#top" style="color:#667eea;text-decoration:none;">↑ Back to Top</a>
    </div>
</body></html>"""

    return html


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("🚀 Starting MULTI-SITE AI Job Scraping with API Classification...")
    print(f"   Playwright available: {PLAYWRIGHT_AVAILABLE}")
    print()

    checkpoint = load_checkpoint('checkpoint_api.pkl')
    if checkpoint:
        print(f"📁 Found checkpoint with {len(checkpoint)} jobs")
        classified_jobs = checkpoint
    else:
        # Phase 1: Scrape ALL sites
        jobs = scrape_all_sites()
        print(f"\n✅ Scraped {len(jobs)} unique jobs across all sites")

        # Phase 2: Classify
        print("\n🧠 Phase 2: API classification...")
        classified_jobs = process_jobs_in_batches_with_api(jobs)

    # Phase 3: Save JSON
    with open('optimized_ai_jobs_api.json', 'w', encoding='utf-8') as f:
        json.dump(classified_jobs, f, indent=2, ensure_ascii=False)

    # Phase 4: HTML report
    html = create_fast_html_report(classified_jobs)
    with open('api_ai_jobs_report.html', 'w', encoding='utf-8') as f:
        f.write(html)

    print(f"\n✅ COMPLETED! {len(classified_jobs)} jobs classified")
    print("📁 Files:")
    print("  - optimized_ai_jobs_api.json")
    print("  - api_ai_jobs_report.html")