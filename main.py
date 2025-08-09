"""
Autonomous Rent Scout (FastAPI, Replit-ready)
- GET  /            : HTML form
- POST /discover-ui : calls OpenAI Responses API with Web Search, stores to SQLite, rerenders table

Design notes (mentor mode):
- Correctness: strict JSON request to OpenAI; safe DB upserts; graceful fallbacks.
- Readability: single file for hackathon speed; sections grouped logically.
- Robustness: timeouts; clamps; handles missing fields.
- Documentation: inline comments; clear function names.
"""

from __future__ import annotations
import os, json, hashlib, sqlite3, requests
from datetime import datetime
from typing import Dict, Any, List, Optional

from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

# -----------------------------
# Config
# -----------------------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
MODEL = os.getenv("DISCOVER_MODEL", "gpt-5o-reasoning")  # browsing-capable model
HTTP_TIMEOUT = float(os.getenv("HTTP_TIMEOUT_SEC", "45"))
DB_PATH = os.getenv("DB_PATH", "rent.db")
MAX_RESULTS = int(os.getenv("MAX_LISTINGS_PER_DISCOVER", "12"))

app = FastAPI(title="Autonomous Rent Scout")
templates = Jinja2Templates(directory="templates")

# -----------------------------
# Database (SQLite)
# -----------------------------
def db_conn():
    cx = sqlite3.connect(DB_PATH)
    cx.execute("PRAGMA journal_mode=WAL;")  # more resilient writes
    return cx

def migrate():
    cx = db_conn()
    cx.executescript("""
    CREATE TABLE IF NOT EXISTS listings (
      id TEXT PRIMARY KEY,
      url TEXT UNIQUE,
      source TEXT,
      address TEXT, city TEXT, state TEXT, zip TEXT,
      price INTEGER, beds REAL, baths REAL, sqft INTEGER,
      unit_type TEXT, pets TEXT, amenities_json TEXT, available_date TEXT,
      contact_email TEXT, contact_phone TEXT,
      posted_date TEXT, days_on_market INTEGER,
      fetched_at TEXT, citations_json TEXT
    );
    CREATE TABLE IF NOT EXISTS negotiation_factors (
      listing_id TEXT PRIMARY KEY REFERENCES listings(id) ON DELETE CASCADE,
      market_avg_rent INTEGER,
      ask_vs_market_pct REAL,
      price_drop_14d INTEGER,
      vacancy_proxy REAL,
      seasonality_idx REAL,
      month_end INTEGER,
      commute_time_min INTEGER,
      leverage_score REAL,
      anchor_price INTEGER,
      reservation_price INTEGER,
      concession_curve TEXT,
      tone TEXT
    );
    """)
    cx.commit()
    cx.close()

# -----------------------------
# Utility: OpenAI Web Search call
# -----------------------------
SYSTEM_PROMPT = """You are a rentals scout.
Use web search to find CURRENT apartment listings matching the user constraints.
Return ONLY strict JSON:
{"listings":[
  {"url":"...", "source":"zumper|apartments|...","address":"...","city":"...","state":"...","zip":"...",
   "price": 2000, "beds": 2, "baths": 1, "sqft": 850, "unit_type":"apartment",
   "pets":"cats ok; dogs ok", "amenities":["parking","laundry"], "available_date":"YYYY-MM-DD",
   "contact_email": null, "contact_phone": null, "posted_date":"YYYY-MM-DD",
   "days_on_market": 12, "citations":["https://...","https://..."]}
]}
Rules:
- Prefer official listing pages; avoid stale aggregator content.
- All results must be inside the user's budget.
- If a field is unknown, set it null.
- Return 5–15 results max.
"""

def sha16(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]

def openai_headers() -> Dict[str,str]:
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not set in Replit Secrets")
    return {"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"}

def extract_output_text(payload: Dict[str, Any]) -> str:
    """
    The Responses API commonly returns a convenience 'output_text' field.
    If not present, we attempt to read from the lower-level objects.
    """
    if "output_text" in payload:
        return payload["output_text"]
    # Fallbacks: try to traverse common shapes (kept minimal for demo)
    try:
        out = payload.get("output", [])
        if out and "content" in out[0] and out[0]["content"]:
            # content may be a list with {"type":"output_text","text":"..."}
            first = out[0]["content"][0]
            if isinstance(first, dict) and first.get("type") in ("output_text", "text"):
                return first.get("text", "")
    except Exception:
        pass
    return "{}"  # safe default

def discover_with_web_search(prefs: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Calls OpenAI Responses API with the Web Search tool enabled and
    asks for strict JSON. Returns a normalized list of listings.
    """
    user_prompt = (
        f"Find listings in {prefs['location']} priced ≤ {prefs['max_price']}, "
        f"beds ≥ {prefs.get('min_beds',1)}, baths ≥ {prefs.get('min_baths',1)}, "
        f"move-in around {prefs.get('move_in','n/a')}. Must-haves: {prefs.get('must_haves',[])}."
    )
    body = {
        "model": MODEL,
        "input": [
            {"role":"system","content": SYSTEM_PROMPT},
            {"role":"user","content": user_prompt}
        ],
        "tools": [ { "type": "web_search" } ],          # <-- enables the “browser” search
        "response_format": { "type": "json_object" },   # <-- ask for strict JSON
        "max_output_tokens": 4000
    }
    r = requests.post(OPENAI_RESPONSES_URL, headers=openai_headers(), json=body, timeout=HTTP_TIMEOUT)
    r.raise_for_status()
    payload = r.json()

    # Parse strict-JSON response
    try:
        text = extract_output_text(payload)
        parsed = json.loads(text)
        items = list(parsed.get("listings", []))
    except Exception:
        items = []

    # Sanitize & cap results for demo reliability
    cleaned: List[Dict[str, Any]] = []
    seen = set()
    for it in items:
        url = (it.get("url") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        cleaned.append({
            "id": sha16(url),
            "url": url,
            "source": (it.get("source") or "")[:32],
            "address": it.get("address"),
            "city": it.get("city"),
            "state": it.get("state"),
            "zip": it.get("zip"),
            "price": it.get("price"),
            "beds": it.get("beds"),
            "baths": it.get("baths"),
            "sqft": it.get("sqft"),
            "unit_type": it.get("unit_type"),
            "pets": it.get("pets"),
            "amenities": it.get("amenities") or [],
            "available_date": it.get("available_date"),
            "contact_email": it.get("contact_email"),
            "contact_phone": it.get("contact_phone"),
            "posted_date": it.get("posted_date"),
            "days_on_market": it.get("days_on_market"),
            "citations": it.get("citations") or [],
        })
        if len(cleaned) >= MAX_RESULTS:
            break
    return cleaned

# -----------------------------
# Negotiation factors (pure-ish helpers)
# -----------------------------
def seasonality_index(now: Optional[datetime] = None) -> float:
    m = (now or datetime.utcnow()).month
    return {1:0.95,2:0.96,3:0.98,4:1.00,5:1.02,6:1.04,7:1.05,8:1.05,9:1.02,10:1.00,11:0.98,12:0.96}.get(m,1.0)

def month_end_flag(now: Optional[datetime] = None) -> int:
    return 1 if (now or datetime.utcnow()).day >= 27 else 0

def pct_over_market(ask: Optional[int], market: Optional[int]) -> Optional[float]:
    if not ask or not market or market <= 0: return None
    return round(100.0*(ask - market)/market, 2)

def leverage_score(dom: int, vacancy: float, month_end: int, ask_delta_pct: Optional[float]) -> float:
    dom = max(0, int(dom))
    vacancy = max(0.0, min(1.0, float(vacancy)))
    dom_term = min(40.0, dom * 1.2)
    vac_term = vacancy * 30.0
    me_term  = 8.0 if month_end else 0.0
    over_term = max(0.0, (ask_delta_pct or 0.0) * 1.5)
    return max(0.0, min(100.0, dom_term + vac_term + me_term + over_term))

def derive_policy_defaults(market_avg: Optional[int], ask_price: Optional[int], vacancy: float, month_end: int):
    if market_avg:
        anchor = max(int(market_avg * 0.98), int((ask_price or market_avg) * 0.95))
    else:
        anchor = int((ask_price or 0) * 0.97)
    anchor = max(anchor, 0)
    reservation = int(anchor * 0.90)
    curve = "geo-slow" if vacancy >= 0.10 else "linear"
    tone = "firm" if (vacancy >= 0.10 or month_end) else "warm"
    return anchor, reservation, curve, tone

# Simple heuristics (swap with real APIs later)
def estimate_market_avg(row: Dict[str, Any]) -> Optional[int]:
    p = row.get("price")
    return int(p * 0.97) if isinstance(p, (int, float)) and p else None

def estimate_vacancy_proxy(row: Dict[str, Any]) -> float:
    return 0.12 if (row.get("zip") or "").endswith(("01","02","03")) else 0.08

def detect_price_drop_from_cites(row: Dict[str, Any]) -> int:
    cites = " ".join(row.get("citations") or [])
    return 1 if "drop" in cites.lower() else 0

# -----------------------------
# UI Routes
# -----------------------------
@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    migrate()
    rows = query_rows()
    return templates.TemplateResponse("index.html", {"request": request, "rows": rows})

@app.post("/discover-ui", response_class=HTMLResponse)
def discover_ui(request: Request,
                location: str = Form(...),
                max_price: int = Form(...),
                min_beds: int = Form(1),
                min_baths: int = Form(1),
                move_in: str = Form(""),
                must_haves: str = Form("")):
    """
    Handles the form submit:
    - calls OpenAI (Responses + Web Search) to find listings,
    - stores rows + computed negotiation factors,
    - rerenders the table section.
    """
    prefs = {
        "location": location.strip(),
        "max_price": int(max_price),
        "min_beds": int(min_beds),
        "min_baths": int(min_baths),
        "move_in": move_in.strip() or None,
        "must_haves": [s.strip() for s in must_haves.split(",") if s.strip()]
    }
    migrate()
    listings = discover_with_web_search(prefs)
    now = datetime.utcnow().isoformat()

    cx = db_conn()
    for L in listings:
        cx.execute("""INSERT OR IGNORE INTO listings
          (id,url,source,address,city,state,zip,price,beds,baths,sqft,unit_type,pets,amenities_json,
           available_date,contact_email,contact_phone,posted_date,days_on_market,fetched_at,citations_json)
          VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
          (L["id"], L["url"], L["source"], L["address"], L["city"], L["state"], L["zip"],
           L["price"], L["beds"], L["baths"], L["sqft"], L["unit_type"], L["pets"],
           json.dumps(L["amenities"]), L["available_date"], L["contact_email"], L["contact_phone"],
           L["posted_date"], L["days_on_market"], now, json.dumps(L["citations"])))

        market = estimate_market_avg(L)
        delta  = pct_over_market(L.get("price"), market)
        vacancy = estimate_vacancy_proxy(L)
        season  = seasonality_index()
        me      = month_end_flag()
        price_drop = detect_price_drop_from_cites(L)
        dom = int(L.get("days_on_market") or 0)
        lev = leverage_score(dom, vacancy, me, delta)
        anchor, reservation, curve, tone = derive_policy_defaults(market, L.get("price"), vacancy, me)

        cx.execute("""INSERT OR REPLACE INTO negotiation_factors
          (listing_id, market_avg_rent, ask_vs_market_pct, price_drop_14d, vacancy_proxy, seasonality_idx,
           month_end, commute_time_min, leverage_score, anchor_price, reservation_price, concession_curve, tone)
          VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
          (L["id"], market, delta, price_drop, vacancy, season, me, None, lev, anchor, reservation, curve, tone))

    cx.commit(); cx.close()

    rows = query_rows()
    # Render just the table section so HTMX swaps it in place
    html = render_table(rows)
    return HTMLResponse(html)

def query_rows() -> List[Dict[str, Any]]:
    rows = []
    cx = db_conn()
    for r in cx.execute("""
      SELECT l.id, l.url, l.source, COALESCE(l.address,''), COALESCE(l.city,''), COALESCE(l.state,''), COALESCE(l.zip,''),
             COALESCE(l.price,0), COALESCE(l.beds,0), COALESCE(l.baths,0),
             COALESCE(nf.leverage_score,0), COALESCE(nf.tone,''), COALESCE(nf.concession_curve,''), 
             COALESCE(nf.anchor_price,0), COALESCE(nf.reservation_price,0)
      FROM listings l
      LEFT JOIN negotiation_factors nf ON nf.listing_id = l.id
      ORDER BY nf.leverage_score DESC
    """):
        rows.append({
            "id": r[0], "url": r[1], "source": r[2], "address": r[3], "city": r[4], "state": r[5], "zip": r[6],
            "price": r[7], "beds": r[8], "baths": r[9], "leverage": r[10], "tone": r[11], "curve": r[12],
            "anchor": r[13], "floor": r[14]
        })
    cx.close()
    return rows

def render_table(rows: List[Dict[str, Any]]) -> str:
    # Simple server-rendered table (kept inline for one-file simplicity)
    if not rows:
        return """<div class="card" id="table-wrap"><div class="muted">No results yet. Use “Search & Save”.</div></div>"""
    # Build HTML rows
    tr_html = []
    for r in rows:
        tr_html.append(f"""
        <tr>
          <td><a href="{r['url']}" target="_blank">{r['address'] or '—'}<br><span class="muted">{r['city']} {r['state']} {r['zip']}</span></a></td>
          <td>${r['price']:,}</td>
          <td>{r['beds'] or '-'}</td>
          <td>{r['baths'] or '-'}</td>
          <td>{r['leverage']:.1f}</td>
          <td>{r['tone']}</td>
          <td>{r['curve']}</td>
          <td>${r['anchor']:,}</td>
          <td>${r['floor']:,}</td>
          <td class="muted">{r['source']}</td>
        </tr>""")
    return f"""
    <div class="card" id="table-wrap">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <h2 style="font-size:18px;">Discovered Listings (sorted by leverage)</h2>
        <form hx-get="/" hx-target="body" hx-swap="innerHTML"><button class="btn" type="submit">Refresh</button></form>
      </div>
      <table>
        <thead>
          <tr>
            <th>Address</th><th>Price</th><th>Beds</th><th>Baths</th><th>Leverage</th>
            <th>Tone</th><th>Curve</th><th>Anchor</th><th>Floor</th><th>Source</th>
          </tr>
        </thead>
        <tbody>
          {''.join(tr_html)}
        </tbody>
      </table>
    </div>"""

# -----------------------------
# Run tip (Replit uses "Run" button)
# -----------------------------
# In Replit, set Run command to:
# uvicorn main:app --host 0.0.0.0 --port 8000
