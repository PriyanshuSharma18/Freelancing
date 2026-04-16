print("DEBUG: ai_jobs_scraper.py start")

import csv
import json
import os
import pickle
import re
import time
import hashlib
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional

import requests
import httpx
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    from openai import AzureOpenAI
    AZURE_OPENAI_AVAILABLE = True
except ImportError:
    AZURE_OPENAI_AVAILABLE = False

try:
    from playwright.sync_api import sync_playwright
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False
    print("⚠️ Playwright not installed. Run:")
    print("   pip install playwright")
    print("   playwright install chromium")

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def _env_nonempty(key: str, default: str) -> str:
    """Treat missing or blank env values as unset so empty .env lines do not override code defaults."""
    v = os.environ.get(key)
    if v is None:
        return default
    v = str(v).strip()
    return v if v else default


# ============================================================
# CONFIG
# ============================================================

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/125.0.0.0 Safari/537.36"
)

HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Connection": "keep-alive",
}

MAX_PAGES = 5
MAX_WORKERS = 5
MAX_JOBS_PER_CATEGORY = 100
CLASSIFICATION_BATCH_SIZE = 50
API_WORKERS = 3
REQUEST_TIMEOUT = 30
PLAYWRIGHT_MAX_PAGES = 2
PLAYWRIGHT_THREAD_TIMEOUT = 180

CHECKPOINT_FILE = "checkpoint_api.pkl"
OUTPUT_JSON = "optimized_ai_jobs_api.json"
OUTPUT_CSV = "optimized_ai_jobs_api.csv"
OUTPUT_HTML = "api_ai_jobs_report.html"

# Azure deployment resource name (often NOT the same as the model id — set in Azure AI Foundry / portal)
AZURE_CHAT_DEPLOYMENT = _env_nonempty(
    "AZURE_OPENAI_DEPLOYMENT",
    _env_nonempty("AZURE_DEPLOYMENT_NAME", "gpt-4o-mini"),
)
AZURE_CHAT_LOCK = threading.Lock()

# ------------------------
# SITE CONFIGS
# ------------------------

FREELANCER_IN_URL = "https://www.freelancer.in"
FREELANCER_IN_CATEGORIES = [
    "ai-agents",
    "ai-chatbot-development",
    "ai-model-development",
    "large-language-models-llms",
]

WWR_BASE_URL = "https://weworkremotely.com"
WWR_CATEGORIES = [
    "remote-back-end-programming-jobs",
    "remote-full-stack-programming-jobs",
    "remote-devops-sysadmin-jobs",
    "all-other-remote-jobs",
]

REMOTECO_BASE_URL = "https://remote.co"
REMOTECO_CATEGORIES = [
    "developer",
    "it",
]

REMOTEOK_API_URL = "https://remoteok.com/api"
REMOTEOK_AI_JOBS_URL = "https://remoteok.com/remote-ai-jobs"
GURU_AI_JOBS_URL = "https://www.guru.com/m/find/freelance-jobs/artificial-intelligence-(ai)/"
PEOPLEPERHOUR_AI_JOBS_URL = "https://www.peopleperhour.com/freelance-jobs/artificial-intelligence"
SIMPLYHIRED_AI_SEARCH_URL = "https://www.simplyhired.com/search?q=artificial+intelligence"

PLAYWRIGHT_SITES = {
    "Upwork": {
        "url": "https://www.upwork.com/nx/search/jobs/?q=artificial%20intelligence&sort=recency",
        "wait": "[data-test='job-tile-list'], .job-tile, article, section",
        "challenge_wait": 15,
    },
    "Fiverr": {
        "url": "https://www.fiverr.com/search/gigs?query=artificial+intelligence&source=top-bar",
        "wait": ".gig-card-layout, .gig-wrapper, [class*='gig-card'], article",
        "challenge_wait": 15,
    },
}

# Dashboard: external links for "open job board" next to each source section
SOURCE_SITE_PORTAL_URL: Dict[str, str] = {
    "Freelancer.in": FREELANCER_IN_URL,
    "WeWorkRemotely": WWR_BASE_URL,
    "Remote.co": REMOTECO_BASE_URL,
    "RemoteOK": REMOTEOK_AI_JOBS_URL,
    "Guru": GURU_AI_JOBS_URL,
    "PeoplePerHour": PEOPLEPERHOUR_AI_JOBS_URL,
    "SimplyHired": SIMPLYHIRED_AI_SEARCH_URL,
    "Upwork": PLAYWRIGHT_SITES["Upwork"]["url"],
    "Fiverr": PLAYWRIGHT_SITES["Fiverr"]["url"],
}


# ============================================================
# DATA MODEL
# ============================================================

@dataclass
class Job:
    title: str
    url: str
    skills: List[str]
    source_category: str
    source_site: str
    classification: Optional[str] = None


# ============================================================
# REQUEST SESSION
# ============================================================


def create_requests_session() -> requests.Session:
    session = requests.Session()

    retry = Retry(
        total=3,
        connect=3,
        read=3,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False,
    )

    adapter = HTTPAdapter(max_retries=retry, pool_connections=20, pool_maxsize=20)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update(HEADERS)
    return session


SESSION = create_requests_session()


# ============================================================
# AZURE OPENAI CLIENT
# ============================================================


def create_azure_client():
    if not AZURE_OPENAI_AVAILABLE:
        print("⚠️ openai package not installed. Falling back to keyword classification.")
        return None

    # Read credentials from environment only. Do NOT include secrets in source.
    api_key = os.environ.get("AZURE_OPENAI_API_KEY")
    azure_endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
    api_version = "2024-05-01-preview"

    httpx_client = httpx.Client(timeout=30.0, verify=False)

    try:
        client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=azure_endpoint,
            api_version=api_version,
            http_client=httpx_client,
        )
        return client
    except Exception as e:
        print(f"⚠️ Failed to initialize Azure OpenAI client: {e}")
        return None


AZURE_CLIENT = create_azure_client()
if AZURE_CLIENT is None:
    print("⚠️ Azure OpenAI client not initialized — all jobs will use keyword fallback until this is fixed.")


# ============================================================
# UTILS
# ============================================================


def create_job_hash(job: Dict[str, Any]) -> str:
    job_string = f"{job.get('title', '')}|{job.get('url', '')}"
    return hashlib.md5(job_string.encode("utf-8")).hexdigest()


def deduplicate_jobs(jobs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    unique = []

    for job in jobs:
        h = create_job_hash(job)
        if h not in seen:
            seen.add(h)
            unique.append(job)

    return unique


def save_checkpoint(data: Any, filename: str = CHECKPOINT_FILE) -> None:
    with open(filename, "wb") as f:
        pickle.dump(data, f)


def load_checkpoint(filename: str = CHECKPOINT_FILE) -> Any:
    if not os.path.exists(filename):
        return None

    try:
        with open(filename, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def safe_text(el) -> str:
    return el.get_text(" ", strip=True) if el else ""


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def print_section(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def is_valid_title(title: str) -> bool:
    title = clean_text(title)
    if not title or len(title) < 5:
        return False
    if title.lower() in {"save job", "apply", "read more"}:
        return False
    return True


# ============================================================
# CHALLENGE PAGE DETECTION
# ============================================================


def is_challenge_html(html: str, title: str = "") -> bool:
    content = (title + "\n" + (html or "")).lower()

    bad_signs = [
        "verify you are human",
        "checking if the site connection is secure",
        "attention required",
        "captcha",
        "blocked",
        "cloudflare",
        "perimeterx",
        "access denied",
        "robot or human",
        "press and hold",
        "security review",
    ]
    return any(sign in content for sign in bad_signs)


# ============================================================
# BEAUTIFULSOUP SCRAPERS
# ============================================================


def scrape_freelancer_in(category: str) -> List[Dict[str, Any]]:
    print(f"🔍 [Freelancer.in] Scraping: {category}")
    jobs = []
    seen = set()

    for page in range(1, MAX_PAGES + 1):
        if len(jobs) >= MAX_JOBS_PER_CATEGORY:
            break

        try:
            url = (
                f"{FREELANCER_IN_URL}/jobs/{category}/{page}/"
                if page > 1
                else f"{FREELANCER_IN_URL}/jobs/{category}/"
            )

            resp = SESSION.get(url, timeout=REQUEST_TIMEOUT)
            if resp.status_code != 200:
                print(f"  ⚠️ Page {page} returned {resp.status_code}")
                continue

            soup = BeautifulSoup(resp.text, "html.parser")
            cards = soup.find_all("div", class_="JobSearchCard-item")
            if not cards:
                break

            for card in cards:
                if len(jobs) >= MAX_JOBS_PER_CATEGORY:
                    break

                try:
                    a = card.find("a", href=True)
                    if not a:
                        continue

                    title = clean_text(a.get_text())
                    if not is_valid_title(title):
                        continue

                    href = a.get("href", "")
                    full_url = href if href.startswith("http") else FREELANCER_IN_URL + href

                    skills = [
                        clean_text(span.get_text())
                        for span in card.find_all("span", class_="text")[:5]
                        if clean_text(span.get_text())
                    ]

                    job = {
                        "title": title,
                        "url": full_url,
                        "skills": skills,
                        "source_category": category,
                        "source_site": "Freelancer.in",
                    }

                    h = create_job_hash(job)
                    if h not in seen:
                        seen.add(h)
                        jobs.append(job)

                except Exception:
                    continue

            time.sleep(0.5)

        except Exception as e:
            print(f"  ❌ Error page {page}: {e}")

    print(f"  ✅ {len(jobs)} jobs from Freelancer.in/{category}")
    return jobs


def scrape_weworkremotely(category: str) -> List[Dict[str, Any]]:
    print(f"🔍 [WWR] Scraping: {category}")
    jobs = []
    seen = set()

    try:
        url = f"{WWR_BASE_URL}/categories/{category}"
        resp = SESSION.get(url, timeout=REQUEST_TIMEOUT)

        if resp.status_code != 200:
            print(f"  ❌ WWR returned {resp.status_code}")
            return jobs

        soup = BeautifulSoup(resp.text, "html.parser")
        links = soup.find_all(
            "a",
            href=lambda h: h and "/remote-jobs/" in h and "/new" not in h
        )

        for link in links:
            try:
                href = link.get("href", "")
                if "/remote-jobs/" not in href:
                    continue

                title = clean_text(" ".join(link.stripped_strings))
                if not is_valid_title(title):
                    continue

                full_url = href if href.startswith("http") else WWR_BASE_URL + href

                job = {
                    "title": title,
                    "url": full_url,
                    "skills": [],
                    "source_category": f"wwr-{category}",
                    "source_site": "WeWorkRemotely",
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


def scrape_remoteco(category: str) -> List[Dict[str, Any]]:
    print(f"🔍 [Remote.co] Scraping: {category}")
    jobs = []
    seen = set()

    for page in range(1, MAX_PAGES + 1):
        if len(jobs) >= MAX_JOBS_PER_CATEGORY:
            break

        try:
            url = (
                f"{REMOTECO_BASE_URL}/remote-jobs/{category}?page={page}"
                if page > 1
                else f"{REMOTECO_BASE_URL}/remote-jobs/{category}/"
            )

            resp = SESSION.get(url, timeout=REQUEST_TIMEOUT)
            if resp.status_code != 200:
                print(f"  ⚠️ Page {page} returned {resp.status_code}")
                continue

            soup = BeautifulSoup(resp.text, "html.parser")
            job_links = soup.find_all("a", href=lambda h: h and "/job-details/" in h)

            if not job_links and page == 1:
                print(f"  ⚠️ No job links found on page 1 for {category}")

            for link in job_links:
                try:
                    href = link.get("href", "")
                    title = clean_text(link.get_text())
                    if not is_valid_title(title):
                        continue

                    full_url = href if href.startswith("http") else REMOTECO_BASE_URL + href

                    job = {
                        "title": title,
                        "url": full_url,
                        "skills": [],
                        "source_category": f"remoteco-{category}",
                        "source_site": "Remote.co",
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

    jobs = jobs[:MAX_JOBS_PER_CATEGORY]
    print(f"  ✅ {len(jobs)} jobs from Remote.co/{category}")
    return jobs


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
_GURU_JOB_PATH = re.compile(r"^/jobs/[^/]+/\d+$")
_PPH_JOB_HREF = re.compile(r"/freelance-jobs/artificial-intelligence/.+-\d+$")


def _remoteok_row_matches_ai(row: Dict[str, Any]) -> bool:
    pos = (row.get("position") or "").lower()
    tags = [str(t).strip().lower().replace(" ", "-") for t in (row.get("tags") or [])]
    blob = pos + " " + " ".join(tags)
    if _REMOTEOK_API_AI.search(blob):
        return True
    return any(t in _REMOTEOK_TAG_EXACT for t in tags)


def scrape_remoteok_requests() -> List[Dict[str, Any]]:
    print("🔍 [RemoteOK] Scraping (public API, no Playwright)")
    jobs: List[Dict[str, Any]] = []
    seen: set = set()

    def _add(job: Dict[str, Any]) -> None:
        h = create_job_hash(job)
        if h not in seen:
            seen.add(h)
            jobs.append(job)

    try:
        r = SESSION.get(REMOTEOK_API_URL, timeout=REQUEST_TIMEOUT)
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
                _add(
                    {
                        "title": row["position"].strip(),
                        "url": url,
                        "skills": tags,
                        "source_category": "remoteok-ai",
                        "source_site": "RemoteOK",
                    }
                )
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
                    _add(
                        {
                            "title": row["position"].strip(),
                            "url": url,
                            "skills": tags,
                            "source_category": "remoteok-recent",
                            "source_site": "RemoteOK",
                        }
                    )
    except Exception as e:
        print(f"  ❌ RemoteOK API error: {e}")

    out = jobs[:MAX_JOBS_PER_CATEGORY]
    print(f"  ✅ {len(out)} jobs from RemoteOK")
    return out


def scrape_guru_requests() -> List[Dict[str, Any]]:
    print("🔍 [Guru] Scraping (requests, no Playwright)")
    jobs: List[Dict[str, Any]] = []
    seen: set = set()
    try:
        r = SESSION.get(GURU_AI_JOBS_URL, timeout=REQUEST_TIMEOUT)
        if r.status_code != 200:
            print(f"  ❌ Guru returned {r.status_code}")
            return jobs
        soup = BeautifulSoup(r.text, "html.parser")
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
            title = clean_text(a.get_text())
            if not is_valid_title(title):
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
    out = jobs[:MAX_JOBS_PER_CATEGORY]
    print(f"  ✅ {len(out)} jobs from Guru")
    return out


def scrape_peopleperhour_requests() -> List[Dict[str, Any]]:
    print("🔍 [PeoplePerHour] Scraping (requests, no Playwright)")
    jobs: List[Dict[str, Any]] = []
    seen: set = set()
    try:
        r = SESSION.get(PEOPLEPERHOUR_AI_JOBS_URL, timeout=REQUEST_TIMEOUT)
        if r.status_code != 200:
            print(f"  ❌ PeoplePerHour returned {r.status_code}")
            return jobs
        soup = BeautifulSoup(r.text, "html.parser")
        for a in soup.select("a[href*='/freelance-jobs/artificial-intelligence/']"):
            href = a.get("href", "").split("?", 1)[0].rstrip("/")
            if not _PPH_JOB_HREF.search(href):
                continue
            title = clean_text(a.get_text())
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
    out = jobs[:MAX_JOBS_PER_CATEGORY]
    print(f"  ✅ {len(out)} jobs from PeoplePerHour")
    return out


def scrape_simplyhired_requests() -> List[Dict[str, Any]]:
    print("🔍 [SimplyHired] Scraping (requests, no Playwright)")
    jobs: List[Dict[str, Any]] = []
    seen: set = set()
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
            r = SESSION.get(url, timeout=REQUEST_TIMEOUT)
            if r.status_code == 403:
                print("  ⚠️  SimplyHired returned 403 (Cloudflare) — try another network or browser")
                break
            if r.status_code != 200:
                print(f"  ⚠️  SimplyHired page {page}: HTTP {r.status_code}")
                break
            soup = BeautifulSoup(r.text, "html.parser")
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
    out = jobs[:MAX_JOBS_PER_CATEGORY]
    print(f"  ✅ {len(out)} jobs from SimplyHired")
    return out


# ============================================================
# PLAYWRIGHT HELPERS
# ============================================================


def create_playwright_browser():
    pw = sync_playwright().start()

    browser = pw.chromium.launch(
        headless=True,
        args=[
            "--disable-blink-features=AutomationControlled",
            "--disable-dev-shm-usage",
            "--no-sandbox",
        ],
    )

    context = browser.new_context(
        user_agent=USER_AGENT,
        viewport={"width": 1600, "height": 1200},
        locale="en-US",
        java_script_enabled=True,
    )

    return pw, browser, context


def build_paged_url(base_url: str, page_num: int, site_name: str) -> str:
    if page_num == 1:
        return base_url

    if site_name in {"Upwork"}:
        return f"{base_url}&page={page_num}"

    if site_name in {"SimplyHired"}:
        start = (page_num - 1) * 10
        return f"{base_url}&pn={page_num}&start={start}"

    if site_name in {"Fiverr"}:
        return base_url

    return base_url


def extract_remoteok(soup: BeautifulSoup, site_name: str) -> List[Dict[str, Any]]:
    jobs = []
    for row in soup.select("tr.job"):
        try:
            title_el = row.select_one("h2[itemprop='title'], h2, td.company_and_position h2")
            link_el = row.select_one("a[itemprop='url'], a[href*='/remote-jobs/']")
            title = clean_text(safe_text(title_el))
            if not is_valid_title(title):
                continue

            href = link_el.get("href", "") if link_el else ""
            tags = [clean_text(t.get_text()) for t in row.select(".tag h3, .tag")[:5] if clean_text(t.get_text())]
            url = ("https://remoteok.com" + href) if href and not href.startswith("http") else href

            jobs.append({
                "title": title,
                "url": url or "https://remoteok.com/remote-ai-jobs",
                "skills": tags,
                "source_category": "remoteok-ai",
                "source_site": "RemoteOK",
            })
        except Exception:
            continue
    return jobs


def extract_guru(soup: BeautifulSoup, site_name: str) -> List[Dict[str, Any]]:
    jobs = []
    cards = soup.select(".jobRecord, .serviceListing, article, .job-listing, [class*='job']")
    for card in cards:
        try:
            title_el = card.select_one("a[href*='/jobs/'], h3 a, h2 a, .jobRecord__title a")
            title = clean_text(safe_text(title_el))
            if not is_valid_title(title):
                continue

            href = title_el.get("href", "") if title_el else ""
            skills = [clean_text(s.get_text()) for s in card.select(".skillsList__skill, .skill, [class*='skill']")[:5] if clean_text(s.get_text())]
            url = ("https://www.guru.com" + href) if href and not href.startswith("http") else href

            jobs.append({
                "title": title,
                "url": url,
                "skills": skills,
                "source_category": "guru-ai",
                "source_site": "Guru",
            })
        except Exception:
            continue
    return jobs


def extract_peopleperhour(soup: BeautifulSoup, site_name: str) -> List[Dict[str, Any]]:
    jobs = []
    cards = soup.select(".je--listing, .job-listing, article, [class*='listing'], [class*='job']")
    for card in cards:
        try:
            title_el = card.select_one("a[href*='/freelance'], h3 a, h2 a, .je--listing__title a")
            title = clean_text(safe_text(title_el))
            if not is_valid_title(title):
                continue

                # noqa
            href = title_el.get("href", "") if title_el else ""
            skills = [clean_text(s.get_text()) for s in card.select(".skill, .tag, [class*='skill']")[:5] if clean_text(s.get_text())]
            url = href if href.startswith("http") else "https://www.peopleperhour.com" + href

            jobs.append({
                "title": title,
                "url": url,
                "skills": skills,
                "source_category": "pph-ai",
                "source_site": "PeoplePerHour",
            })
        except Exception:
            continue
    return jobs


def extract_simplyhired(soup: BeautifulSoup, site_name: str) -> List[Dict[str, Any]]:
    jobs = []
    cards = soup.select("[data-testid='searchSerpJob'], .SerpJob, article, [class*='job']")
    for card in cards:
        try:
            title_el = card.select_one("a[data-testid='searchSerpJobTitle'], h2 a, h3 a, a[href*='/job/']")
            title = clean_text(safe_text(title_el))
            if not is_valid_title(title):
                continue

            href = title_el.get("href", "") if title_el else ""
            url = href if href.startswith("http") else "https://www.simplyhired.com" + href

            jobs.append({
                "title": title,
                "url": url,
                "skills": [],
                "source_category": "simplyhired-ai",
                "source_site": "SimplyHired",
            })
        except Exception:
            continue
    return jobs


def extract_upwork(soup: BeautifulSoup, site_name: str) -> List[Dict[str, Any]]:
    jobs = []
    cards = soup.select("[data-test='job-tile-list'] section, .job-tile, article, [class*='job-tile']")
    for card in cards:
        try:
            title_el = card.select_one("a[data-test='job-tile-title-link'], h2 a, h3 a, a[href*='/jobs/']")
            title = clean_text(safe_text(title_el))
            if not is_valid_title(title):
                continue

            href = title_el.get("href", "") if title_el else ""
            skills = [clean_text(s.get_text()) for s in card.select("[data-test='token'] span, .skill, [class*='skill']")[:5] if clean_text(s.get_text())]
            url = href if href.startswith("http") else "https://www.upwork.com" + href

            jobs.append({
                "title": title,
                "url": url,
                "skills": skills,
                "source_category": "upwork-ai",
                "source_site": "Upwork",
            })
        except Exception:
            continue
    return jobs


def extract_fiverr(soup: BeautifulSoup, site_name: str) -> List[Dict[str, Any]]:
    jobs = []
    cards = soup.select(".gig-card-layout, .gig-wrapper, [class*='gig-card'], .basic-gig-card")
    for card in cards:
        try:
            title_el = card.select_one("a[href*='/'] h3, a[href*='/'] p, h3, .text-display-7, [class*='title']")
            link_el = card.select_one("a[href*='/']")
            title = clean_text(safe_text(title_el))
            if not is_valid_title(title):
                continue

            href = link_el.get("href", "") if link_el else ""
            url = href if href.startswith("http") else "https://www.fiverr.com" + href
            tags = [clean_text(t.get_text()) for t in card.select("[class*='tag'], [class*='meta'], .seller-info")[:5] if clean_text(t.get_text())]

            jobs.append({
                "title": title,
                "url": url,
                "skills": tags,
                "source_category": "fiverr-ai",
                "source_site": "Fiverr",
            })
        except Exception:
            continue
    return jobs


PLAYWRIGHT_EXTRACTORS = {
    "Upwork": extract_upwork,
    "Fiverr": extract_fiverr,
}


def _playwright_worker(
    site_name: str,
    url: str,
    wait_selector: str,
    extract_fn,
    max_pages: int,
    result_list: List[Dict[str, Any]],
    challenge_wait: int = 0,
):
    try:
        pw, browser, context = create_playwright_browser()
        page = context.new_page()
        page.set_default_timeout(30000)

        seen = set()

        for pg in range(1, max_pages + 1):
            try:
                page_url = build_paged_url(url, pg, site_name)
                page.goto(page_url, wait_until="domcontentloaded", timeout=60000)

                if challenge_wait > 0:
                    time.sleep(challenge_wait)

                try:
                    page.wait_for_load_state("networkidle", timeout=15000)
                except Exception:
                    pass

                try:
                    page.wait_for_selector(wait_selector, timeout=15000)
                except Exception:
                    pass

                page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                time.sleep(2)

                html = page.content()
                title = page.title()

                if is_challenge_html(html, title):
                    print(f"  ⚠️ {site_name}: challenge/blocked page detected on page {pg}")
                    break

                soup = BeautifulSoup(html, "html.parser")
                page_jobs = extract_fn(soup, site_name)

                fresh_jobs = 0
                for job in page_jobs:
                    h = create_job_hash(job)
                    if h not in seen:
                        seen.add(h)
                        result_list.append(job)
                        fresh_jobs += 1

                print(f"  📄 {site_name} page {pg}: found {fresh_jobs} new jobs")

                if site_name in {"Fiverr"}:
                    break

                time.sleep(2)

            except Exception as e:
                print(f"  ❌ {site_name} page {pg} error: {str(e)[:120]}")

        browser.close()
        pw.stop()

    except Exception as e:
        print(f"  ❌ {site_name} browser error: {str(e)[:120]}")


def scrape_with_playwright(site_name: str, config: Dict[str, Any]) -> List[Dict[str, Any]]:
    print(f"🌐 [Playwright] Scraping {site_name}...")
    jobs: List[Dict[str, Any]] = []

    extractor = PLAYWRIGHT_EXTRACTORS[site_name]
    thread = threading.Thread(
        target=_playwright_worker,
        args=(
            site_name,
            config["url"],
            config["wait"],
            extractor,
            PLAYWRIGHT_MAX_PAGES,
            jobs,
            config.get("challenge_wait", 0),
        ),
    )

    thread.start()
    thread.join(timeout=PLAYWRIGHT_THREAD_TIMEOUT)

    if thread.is_alive():
        print(f"  ⚠️ {site_name} timed out at thread level")

    jobs = jobs[:MAX_JOBS_PER_CATEGORY]
    print(f"  ✅ Total {len(jobs)} jobs from {site_name}")
    return jobs


# ============================================================
# MASTER SCRAPE
# ============================================================


def scrape_all_sites() -> List[Dict[str, Any]]:
    all_jobs: List[Dict[str, Any]] = []

    print_section("📊 PHASE A: BeautifulSoup scrapers")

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
        future_map = {executor.submit(fn, arg): (fn.__name__, arg) for fn, arg in bs_tasks}
        for fn in bs_no_arg:
            future_map[executor.submit(fn)] = (fn.__name__, None)

        for future in as_completed(future_map):
            fn_name, arg = future_map[future]
            try:
                result = future.result(timeout=120)
                all_jobs.extend(result)
            except Exception as e:
                print(f"  ❌ Task failed: {fn_name}({arg}) -> {e}")

    bs_count = len(all_jobs)
    print(f"\n📊 BeautifulSoup total: {bs_count} jobs")

    if PLAYWRIGHT_AVAILABLE:
        print_section("🌐 PHASE B: Playwright scrapers")

        for site_name, config in PLAYWRIGHT_SITES.items():
            try:
                site_jobs = scrape_with_playwright(site_name, config)
                all_jobs.extend(site_jobs)
            except Exception as e:
                print(f"  ❌ {site_name} failed entirely: {str(e)[:120]}")

        pw_count = len(all_jobs) - bs_count
        print(f"\n📊 Playwright total: {pw_count} jobs")
    else:
        print("\n⚠️ Skipping Playwright scrapers because Playwright is unavailable")

    unique_jobs = deduplicate_jobs(all_jobs)
    print(f"\n🎯 Grand total: {len(unique_jobs)} unique jobs (from {len(all_jobs)} raw)")
    return unique_jobs


# ============================================================
# CLASSIFICATION
# ============================================================


def classify_job_with_api(job: Dict[str, Any]) -> Dict[str, Any]:
    if AZURE_CLIENT is None:
        return classify_job_fallback(job)

    prompt = f"""
You are an expert AI job analyst.

Classify the following freelancing / remote job into ONE category only.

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
{job.get('title', '')}

Mentioned Skills / Tags:
{", ".join(job.get("skills", []))}

Source Category:
{job.get("source_category", "Unknown")}

Source Site:
{job.get("source_site", "Unknown")}

Return STRICT JSON only:
{
  "job_type": "<category>",
  "key_skills": ["skill1", "skill2"],
  "confidence": 0.0,
  "reason": "short justification"
}
""".strip()

    max_retries = 3

    for attempt in range(max_retries):
        try:
            with AZURE_CHAT_LOCK:
                response = AZURE_CLIENT.chat.completions.create(
                    model=AZURE_CHAT_DEPLOYMENT,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are an AI job classification expert. Return valid JSON only.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=250,
                    temperature=0.2,
                )

            result = (response.choices[0].message.content or "").strip()

            try:
                return json.loads(result)
            except json.JSONDecodeError:
                if "```json" in result:
                    json_start = result.find("```json") + 7
                    json_end = result.find("```", json_start)
                    return json.loads(result[json_start:json_end].strip())

                match = re.search(r"\{.*\}", result, re.DOTALL)
                if match:
                    return json.loads(match.group(0))

                raise ValueError("Invalid JSON response")

        except Exception as e:
            err = str(e)
            print(
                f"  ⚠️ API attempt {attempt + 1}/{max_retries} failed "
                f"(deployment={AZURE_CHAT_DEPLOYMENT!r}) for "
                f"'{(job.get('title') or '')[:50]}': {err[:400]}"
            )
            if attempt == max_retries - 1:
                return classify_job_fallback(job)
            time.sleep(2 ** attempt)

    return classify_job_fallback(job)


def _fallback_keyword_match(text: str, keyword: str) -> bool:
    """
    Match keyword in job title/skills blob only.
    Short tokens use word boundaries so Freelancer URL slugs like 'large-language-models-llms'
    do not falsely match 'llm', and 'capital' does not match 'api'.
    """
    if not keyword:
        return False
    if " " in keyword:
        return keyword in text
    if len(keyword) <= 4:
        return re.search(rf"(?<![a-z0-9]){re.escape(keyword)}(?![a-z0-9])", text) is not None
    return keyword in text


def classify_job_fallback(job: Dict[str, Any]) -> Dict[str, Any]:
    # Do NOT use source_category here — it is the scraper's listing slug (e.g. large-language-models-llms),
    # not a description of the job. Using it caused unrelated gigs to be labeled Generative AI / LLM.
    title = (job.get("title") or "").lower()
    skills = " ".join(job.get("skills", []) or []).lower()
    combined = f"{title} {skills}".strip()

    rules = [
        (["chatbot", "chat bot", "conversational", "assistant bot", "virtual assistant"], "Chatbot Development"),
        (["computer vision", "opencv", "object detection", "image recognition", "ocr", "segmentation"], "Computer Vision"),
        (
            ["language model", "generative ai", "prompt engineering", "openai", "claude", "gemini", "chatgpt"],
            "Generative AI / LLM",
        ),
        (["llm", "gpt", "rag", "llama", "mistral"], "Generative AI / LLM"),
        (["ai agent", "autonomous", "automation", "n8n", "zapier", "workflow agent", "crewai", "langgraph"], "AI Agent / Autonomous Systems"),
        (["machine learning", "ml model", "xgboost", "random forest"], "Machine Learning Model"),
        (["forecast", "forecasting", "time series", "prophet", "arima", "lstm forecasting"], "Forecasting / Time Series"),
        (["text mining", "sentiment analysis", "text classification", "named entity"], "NLP (Non-LLM)"),
        (["nlp"], "NLP (Non-LLM)"),
        (["dashboard", "analytics", "analysis", "visualization", "power bi", "data science"], "Data Science / Analytics"),
        (["sql"], "Data Science / Analytics"),
        (["api integration", "rest api", "webhook", "sdk"], "AI Integration / API"),
        (["api"], "AI Integration / API"),
    ]

    for keywords, category in rules:
        matched: List[str] = []
        for kw in keywords:
            if _fallback_keyword_match(combined, kw):
                matched.append(kw)
        if matched:
            return {
                "job_type": category,
                "key_skills": matched[:3],
                "confidence": 0.72,
                "reason": f"Fallback keyword match for {category}",
            }

    return {
        "job_type": "Other",
        "key_skills": [],
        "confidence": 0.45,
        "reason": "Fallback: no strong AI-specific keyword match found",
    }


def _classify_single_job(job: Dict[str, Any]) -> Dict[str, Any]:
    try:
        classification = classify_job_with_api(job)
        job["classification"] = json.dumps(classification, ensure_ascii=False)
        return job
    except Exception:
        job["classification"] = json.dumps(classify_job_fallback(job), ensure_ascii=False)
        return job


def process_jobs_in_batches_with_api(jobs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    classified_jobs: List[Dict[str, Any]] = []
    total = len(jobs)

    print(f"🧠 Classifying {total} jobs with {API_WORKERS} concurrent workers...")

    for i in range(0, total, CLASSIFICATION_BATCH_SIZE):
        batch = jobs[i:i + CLASSIFICATION_BATCH_SIZE]
        batch_num = i // CLASSIFICATION_BATCH_SIZE + 1
        total_batches = (total + CLASSIFICATION_BATCH_SIZE - 1) // CLASSIFICATION_BATCH_SIZE

        print(f"  📦 Batch {batch_num}/{total_batches} ({len(batch)} jobs)")

        with ThreadPoolExecutor(max_workers=API_WORKERS) as executor:
            results = list(executor.map(_classify_single_job, batch))

        classified_jobs.extend(results)

        save_checkpoint(classified_jobs, CHECKPOINT_FILE)
        print(f"  💾 Checkpoint saved: {len(classified_jobs)}/{total}")
        print(f"  ✅ Batch {batch_num} done ({len(classified_jobs)}/{total} total)")

        time.sleep(1)

    print(f"🎯 Classification complete: {len(classified_jobs)} jobs")
    return classified_jobs


# ============================================================
# EXPORTS
# ============================================================


def export_to_json(classified_jobs: List[Dict[str, Any]], filepath: str = OUTPUT_JSON) -> None:
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(classified_jobs, f, indent=2, ensure_ascii=False)


def export_to_csv(classified_jobs: List[Dict[str, Any]], filepath: str = OUTPUT_CSV) -> None:
    rows = []

    for job in classified_jobs:
        classification = {}
        try:
            classification = json.loads(job.get("classification", "{}"))
        except Exception:
            classification = {}

        rows.append({
            "title": job.get("title", ""),
            "url": job.get("url", ""),
            "source_site": job.get("source_site", ""),
            "source_category": job.get("source_category", ""),
            "skills": ", ".join(job.get("skills", [])),
            "job_type": classification.get("job_type", ""),
            "confidence": classification.get("confidence", ""),
            "key_skills": ", ".join(classification.get("key_skills", [])),
            "reason": classification.get("reason", ""),
        })

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "title",
                "url",
                "source_site",
                "source_category",
                "skills",
                "job_type",
                "confidence",
                "key_skills",
                "reason",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# HTML REPORT
# ============================================================


def create_fast_html_report(classified_jobs: List[Dict[str, Any]]) -> str:
    categories: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    site_counts: Dict[str, int] = defaultdict(int)
    jobs_by_site: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for job in classified_jobs:
        try:
            classification = json.loads(job.get("classification", "{}"))
        except Exception:
            classification = {"job_type": "Other", "confidence": 0, "reason": "Invalid classification JSON", "key_skills": []}

        job_type = classification.get("job_type", "Other")
        source_site = job.get("source_site", "Unknown")

        site_counts[source_site] += 1
        row = {
            "title": job.get("title", ""),
            "url": job.get("url", ""),
            "confidence": classification.get("confidence", 0),
            "reason": classification.get("reason", ""),
            "key_skills": classification.get("key_skills", []),
            "category": job.get("source_category", "Unknown"),
            "source_site": source_site,
            "skills": job.get("skills", []),
        }
        categories[job_type].append(row)
        jobs_by_site[source_site].append(row)

    def slug_anchor(label: str) -> str:
        s = re.sub(r"[^a-zA-Z0-9]+", "-", (label or "unknown").lower()).strip("-")
        return s or "unknown"

    def job_card_html(job: Dict[str, Any]) -> str:
        skills_html = "".join(
            [f"<span class='skill-tag'>{s}</span>" for s in job.get("skills", [])[:5]]
        )
        key_skills_html = "".join(
            [
                f"<span class='skill-tag' style='background:#fff3cd;color:#856404;'>{s}</span>"
                for s in job.get("key_skills", [])[:3]
            ]
        )
        return f"""
            <div class="job-item">
                <div class="job-title">
                    <a href="{job.get('url', '#')}" target="_blank">{job.get('title', '')}</a>
                </div>
                <div class="job-meta">
                    <span class="source-badge">{job.get('source_site', 'Unknown')}</span> |
                    Confidence: <span class="confidence">{int(float(job.get('confidence', 0)) * 100)}%</span> |
                    Category: {job.get('category', 'Unknown')}
                </div>
                <div class="skills">
                    Skills: {skills_html if skills_html else '<span class="skill-tag">N/A</span>'}
                    {f'<br>AI-Identified: {key_skills_html}' if key_skills_html else ''}
                </div>
                <div class="reason">Reason: {job.get('reason', '')}</div>
            </div>
            """

    site_stats_html = ""
    total_jobs = len(classified_jobs) or 1

    for site, count in sorted(site_counts.items(), key=lambda x: x[1], reverse=True):
        pct = (count / total_jobs) * 100
        site_stats_html += f"""
        <div class='summary-card'>
            <h3>{count}</h3>
            <p>{site} ({pct:.0f}%)</p>
        </div>
        """

    site_jump_html = ""
    for site, count in sorted(site_counts.items(), key=lambda x: x[1], reverse=True):
        sid = slug_anchor(site)
        portal = SOURCE_SITE_PORTAL_URL.get(site)
        ext = (
            f'<a class="nav-link nav-link-external" href="{portal}" target="_blank" rel="noopener">↗ Board</a>'
            if portal
            else ""
        )
        site_jump_html += f'<a href="#site-{sid}" class="nav-link">{site} ({count})</a>{ext}'

    html = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>AI Jobs Analysis - Multi-Site Report</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 20px;
            background: #f5f5f5;
            color: #222;
        }}
        .header {{
            background: linear-gradient(45deg, #667eea, #764ba2);
            color: white;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
        }}
        .summary {{
            display: flex;
            flex-wrap: wrap;
            justify-content: center;
            gap: 15px;
            margin: 20px 0;
        }}
        .summary-card {{
            background: white;
            padding: 15px 25px;
            border-radius: 8px;
            text-align: center;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
            min-width: 120px;
        }}
        .category {{
            background: white;
            margin: 20px 0;
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 2px 10px rgba(0,0,0,0.08);
        }}
        .category-header {{
            background: #4CAF50;
            color: white;
            padding: 15px;
            font-size: 1.1em;
            font-weight: bold;
        }}
        .job-item {{
            padding: 15px;
            border-bottom: 1px solid #eee;
        }}
        .job-title {{
            font-weight: bold;
            color: #2c3e50;
            margin-bottom: 8px;
        }}
        .job-title a {{
            color: #2c3e50;
            text-decoration: none;
        }}
        .job-title a:hover {{
            text-decoration: underline;
        }}
        .job-meta {{
            font-size: 0.92em;
            color: #666;
            margin: 6px 0;
        }}
        .confidence {{
            background: #e3f2fd;
            color: #1976d2;
            padding: 2px 6px;
            border-radius: 3px;
        }}
        .source-badge {{
            background: #fce4ec;
            color: #c62828;
            padding: 2px 8px;
            border-radius: 3px;
            font-size: 0.85em;
            font-weight: bold;
        }}
        .reason {{
            background: #f0f0f0;
            padding: 8px;
            border-radius: 4px;
            font-style: italic;
            margin-top: 8px;
        }}
        .skills {{
            margin: 8px 0;
        }}
        .skill-tag {{
            background: #e8f5e8;
            color: #2e7d32;
            padding: 3px 8px;
            border-radius: 12px;
            font-size: 0.8em;
            margin-right: 5px;
            display: inline-block;
            margin-bottom: 3px;
        }}
        .stats {{
            background: #fff;
            padding: 20px;
            border-radius: 10px;
            margin: 20px 0;
        }}
        .stat-item {{
            display: inline-block;
            margin: 10px 20px 10px 0;
            padding: 15px 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border-radius: 12px;
            box-shadow: 0 3px 10px rgba(102, 126, 234, 0.3);
        }}
        .stat-link {{
            text-decoration: none;
            color: white;
            display: block;
            font-weight: 500;
        }}
        .navigation {{
            background: #fff;
            padding: 15px;
            border-radius: 10px;
            margin: 20px 0;
            text-align: center;
        }}
        .nav-link {{
            display: inline-block;
            margin: 5px 10px;
            padding: 10px 18px;
            background: linear-gradient(135deg, #667eea, #764ba2);
            color: white;
            text-decoration: none;
            border-radius: 25px;
            font-size: 0.9em;
            font-weight: 500;
        }}
        .nav-link-external {{
            background: linear-gradient(135deg, #2e7d32, #1b5e20);
            font-size: 0.82em;
            padding: 8px 14px;
        }}
        .site-jump-nav {{
            line-height: 2.2;
        }}
        html {{
            scroll-behavior: smooth;
        }}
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

    <h2 style="text-align:center;">🔎 Jump to jobs by source site</h2>
    <p style="text-align:center;color:#666;font-size:0.95em;max-width:720px;margin:0 auto 10px;">
        Purple buttons scroll to that source in this report. Green &quot;↗ Board&quot; opens the job listing page in a new tab.
    </p>
    <div class="navigation site-jump-nav">{site_jump_html}</div>

    <div class="stats">
        <h2>📊 Category Distribution (Click to Jump):</h2>
    """

    sorted_categories = sorted(categories.items(), key=lambda x: len(x[1]), reverse=True)

    for cat, cat_jobs in sorted_categories:
        pct = (len(cat_jobs) / total_jobs) * 100
        anchor = cat.lower().replace(" ", "-").replace("/", "-").replace("(", "").replace(")", "")
        html += f"""
        <div class="stat-item">
            <a href="#{anchor}" class="stat-link">
                <strong>{cat}</strong><br>{len(cat_jobs)} jobs ({pct:.1f}%)
            </a>
        </div>
        """

    html += "</div>"

    html += '<h2 style="text-align:center;margin-top:28px;">📋 Jobs grouped by source site</h2>'
    for site_name in sorted(jobs_by_site.keys(), key=lambda s: len(jobs_by_site[s]), reverse=True):
        sid = slug_anchor(site_name)
        portal = SOURCE_SITE_PORTAL_URL.get(site_name, "")
        portal_a = (
            f'<a href="{portal}" target="_blank" rel="noopener" '
            f'style="color:#fff;margin-left:14px;font-size:0.88em;font-weight:500;">↗ Open board</a>'
            if portal
            else ""
        )
        site_job_list = jobs_by_site[site_name]
        html += f"""
        <div class="category" id="site-{sid}">
            <div class="category-header" style="background:#3949ab;">
                {site_name} ({len(site_job_list)} jobs){portal_a}
                <span style="float:right;font-size:0.8em;">
                    <a href="#top" style="color:white;text-decoration:none;">↑ Top</a>
                </span>
            </div>
            <div class="job-list">
        """
        for job in site_job_list[:100]:
            html += job_card_html(job)
        if len(site_job_list) > 100:
            html += f"<div class='job-item'><em>... and {len(site_job_list) - 100} more (see category sections below)</em></div>"
        html += "</div></div>"

    for cat, cat_jobs in sorted_categories:
        anchor = cat.lower().replace(" ", "-").replace("/", "-").replace("(", "").replace(")", "")
        html += f"""
        <div class="category" id="{anchor}">
            <div class="category-header">
                {cat} ({len(cat_jobs)} jobs)
                <span style="float:right;font-size:0.8em;">
                    <a href="#top" style="color:white;text-decoration:none;">↑ Back to Top</a>
                </span>
            </div>
            <div class="job-list">
        """

        for job in cat_jobs[:25]:
            html += job_card_html(job)

        if len(cat_jobs) > 25:
            html += f"<div class='job-item'><em>... and {len(cat_jobs) - 25} more jobs</em></div>"

        html += "</div></div>"

    html += f"""
    <div style="text-align:center;margin-top:30px;color:#666;">
        <p>Report generated with multi-site scraping + classification pipeline</p>
        <p>Sources: {", ".join(site_counts.keys())}</p>
        <a href="#top" style="color:#667eea;text-decoration:none;">↑ Back to Top</a>
    </div>
</body>
</html>
"""
    return html


def export_html_report(classified_jobs: List[Dict[str, Any]], filepath: str = OUTPUT_HTML) -> None:
    html = create_fast_html_report(classified_jobs)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(html)


# ============================================================
# MAIN
# ============================================================


def main():
    print("🚀 Starting MULTI-SITE AI Job Scraping with API Classification...")
    print(f"   Playwright available: {PLAYWRIGHT_AVAILABLE}")
    print(f"   Azure classification enabled: {AZURE_CLIENT is not None}")
    if AZURE_CLIENT is not None:
        print(f"   Azure chat deployment: {AZURE_CHAT_DEPLOYMENT!r}")
    print()

    checkpoint = load_checkpoint(CHECKPOINT_FILE)

    if checkpoint:
        print(f"📁 Found checkpoint with {len(checkpoint)} jobs")
        classified_jobs = checkpoint
    else:
        jobs = scrape_all_sites()
        print(f"\n✅ Scraped {len(jobs)} unique jobs across all sites")

        print_section("🧠 PHASE C: Classification")
        classified_jobs = process_jobs_in_batches_with_api(jobs)

    export_to_json(classified_jobs, OUTPUT_JSON)
    export_to_csv(classified_jobs, OUTPUT_CSV)
    export_html_report(classified_jobs, OUTPUT_HTML)

    print(f"\n✅ COMPLETED! {len(classified_jobs)} jobs classified")
    print("📁 Files:")
    print(f"  - {OUTPUT_JSON}")
    print(f"  - {OUTPUT_CSV}")
    print(f"  - {OUTPUT_HTML}")


if __name__ == "__main__":
    main()
