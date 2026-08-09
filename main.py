import os
import re
import time
import asyncio
import logging
import httpx
from contextlib import asynccontextmanager
from datetime import datetime, timezone, timedelta
from urllib.parse import urljoin
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from supabase import create_client, Client
from pydantic import BaseModel
from typing import Optional, List
from bs4 import BeautifulSoup

# ============================================================
# タイムゾーン（RenderサーバーはUTCのためJST固定で扱う）
# ============================================================
JST = timezone(timedelta(hours=9))


def today_jst() -> str:
    return datetime.now(JST).strftime("%Y-%m-%d")


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================
# HTTPクライアント設定
#   - http_client   : 企業サイトへのアクセス用（KeepAlive共有）
#   - google_client : Google Places API用（KeepAlive共有）
#   どちらもlifespanで1回だけ生成し、アプリ全体で使い回す。
# ============================================================
SCRAPE_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SalesBot/1.0)"}
SCRAPE_TIMEOUT = httpx.Timeout(connect=5.0, read=8.0, write=5.0, pool=5.0)
SCRAPE_CONCURRENCY = 25

GOOGLE_TIMEOUT = httpx.Timeout(connect=5.0, read=10.0, write=5.0, pool=5.0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http_client = httpx.AsyncClient(
        timeout=SCRAPE_TIMEOUT,
        follow_redirects=True,
        headers=SCRAPE_HEADERS,
        limits=httpx.Limits(max_connections=100, max_keepalive_connections=SCRAPE_CONCURRENCY * 2),
    )
    app.state.google_client = httpx.AsyncClient(
        timeout=GOOGLE_TIMEOUT,
        limits=httpx.Limits(max_connections=50, max_keepalive_connections=20),
    )
    logger.info("共有HTTPクライアントを初期化しました")
    yield
    await app.state.http_client.aclose()
    await app.state.google_client.aclose()
    logger.info("共有HTTPクライアントをクローズしました")


app = FastAPI(title="営業リスト管理API", version="3.4.1", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://frontier0531.jp",
        "http://localhost:3000",
        "http://localhost:8080",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
GOOGLE_PLACES_API_KEY = os.getenv("GOOGLE_PLACES_API_KEY")
DEBUG_TIMING = os.getenv("DEBUG_TIMING", "true").lower() in ("1", "true", "yes")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise RuntimeError("SUPABASE_URL または SUPABASE_KEY が設定されていません")

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
logger.info(f"Supabase接続完了: {SUPABASE_URL}")

STATUS_FLOW = ["未送信", "送信済み", "商談中"]
DAILY_LIMIT = 30
KANTO_PREFECTURES = ["東京都", "神奈川県", "埼玉県", "千葉県", "茨城県", "栃木県", "群馬県"]

PLACES_SEARCH_URL = "https://places.googleapis.com/v1/places:searchText"

# 一覧表示（画面のテーブル）に実際に使う列だけを取得する。
# "*" で全列取得すると使わない列（作成日時の内部管理カラム等）まで
# ネットワークとJSONシリアライズのコストがかかるため、明示的に絞る。
COMPANY_LIST_COLUMNS = "id,name,area,email,url,status,place_id"


# ============================================================
# Pydanticモデル（電話番号関連フィールドは全廃止）
# ============================================================
class CompanyCreate(BaseModel):
    name: str
    area: Optional[str] = ""
    email: Optional[str] = ""
    url: Optional[str] = ""


class CompanyUpdate(BaseModel):
    name: Optional[str] = None
    area: Optional[str] = None
    email: Optional[str] = None
    url: Optional[str] = None
    status: Optional[str] = None


class PlacesSearchResult(BaseModel):
    place_id: str
    name: str
    area: str
    url: str
    already_saved: bool


class PlacesSearchResponse(BaseModel):
    places: List[PlacesSearchResult]
    next_page_token: Optional[str] = None
    # Google Places APIから本日「実際に取得した」件数（DB保存件数ではない）
    today_total: int = 0
    today_remaining: int = DAILY_LIMIT
    daily_limit: int = DAILY_LIMIT
    debug: Optional[dict] = None


class SavePlacesRequest(BaseModel):
    places: List[dict]


# ============================================================
# 本日件数管理
#
#   重要：「本日取得」はGoogle Places APIから実際に取得した件数であり、
#   DBへの新規保存件数ではない。したがって加算は /places/search 側でのみ
#   行い、/places/save 側では一切加算しない。
#
#   increment_today_count は Supabase の Postgres 関数
#   increment_daily_search_count(p_date, p_amount, p_limit) を呼び出す。
#   この関数は INSERT ... ON CONFLICT ... DO UPDATE を1文で実行するため、
#   複数リクエストが同時に来ても「読み取り→加算→書き込み」の間に
#   別リクエストの更新が割り込んで加算が消える、というレースコンディション
#   が発生しない（PostgreSQL側で行ロックされた状態で計算されるため）。
#   事前にSupabase側で本回答末尾のSQLを実行しておくこと。
# ============================================================
def get_today_count() -> int:
    today = today_jst()
    try:
        res = supabase.table("daily_search_log").select("count").eq("search_date", today).execute()
        return res.data[0]["count"] if res.data else 0
    except Exception as e:
        logger.error(f"daily_search_log 取得エラー: {e}")
        return 0


def _increment_today_count_fallback(amount: int) -> int:
    """
    Postgres関数(increment_daily_search_count)がまだ用意されていない場合の
    フォールバック処理。read→writeのため理論上は同時実行での競合の余地が
    残るが、関数を導入するまでの間もカウント自体は機能させるために用意する。
    """
    today = today_jst()
    try:
        existing = supabase.table("daily_search_log").select("count").eq("search_date", today).execute()
        if existing.data:
            current = int(existing.data[0].get("count", 0))
            new_count = min(current + amount, DAILY_LIMIT)
            supabase.table("daily_search_log").update({"count": new_count}).eq("search_date", today).execute()
        else:
            new_count = min(amount, DAILY_LIMIT)
            supabase.table("daily_search_log").insert({"search_date": today, "count": new_count}).execute()
        return new_count
    except Exception as e:
        logger.error(f"daily_search_log フォールバック更新エラー: {e}")
        return get_today_count()


def increment_today_count(amount: int) -> int:
    """Google Places APIから実際に取得した件数だけを、本日分に原子的に加算する。"""
    if amount <= 0:
        return get_today_count()

    today = today_jst()
    try:
        res = supabase.rpc(
            "increment_daily_search_count",
            {"p_date": today, "p_amount": amount, "p_limit": DAILY_LIMIT},
        ).execute()

        data = res.data
        if isinstance(data, list) and data:
            return int(data[0])
        if isinstance(data, (int, float)):
            return int(data)

        logger.warning(f"increment_daily_search_count の戻り値が想定外です: {data!r}")
        return get_today_count()
    except Exception as e:
        logger.error(f"increment_daily_search_count RPC呼び出し失敗、フォールバックします: {e}")
        return _increment_today_count_fallback(amount)


# ============================================================
# place_id重複チェック（バッチ化・別スレッド実行）
# ============================================================
async def get_existing_place_ids(place_ids: List[str]) -> set:
    place_ids = [pid for pid in place_ids if pid]
    if not place_ids:
        return set()
    try:
        res = await asyncio.to_thread(
            lambda: supabase.table("companies").select("place_id").in_("place_id", place_ids).execute()
        )
        return {row["place_id"] for row in res.data if row.get("place_id")}
    except Exception as e:
        logger.error(f"place_id バッチチェックエラー: {e}")
        return set()


# ============================================================
# メール／フォームURL スクレイピング（高速版）
#
#   トップページのみ取得 → mailto/regexをHTML文字列に直接検索
#   → 見つかればBeautifulSoupを生成せず即return
#   → 見つからない場合のみBeautifulSoupで「お問い合わせ」リンクを探し、
#     そのページだけ追加で1回取得して同じ手順を繰り返す
#   存在するかどうか不明な /contact 等への当てずっぽうアクセスは行わない。
# ============================================================
CONTACT_KEYWORDS = ["お問い合わせ", "問合せ", "問い合わせ", "contact", "Contact", "CONTACT", "inquiry", "Inquiry"]
MAILTO_REGEX = re.compile(r'mailto:([a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z]{2,})', re.IGNORECASE)
EMAIL_REGEX = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z]{2,}")
INVALID_EMAIL_EXTS = (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp")


def _extract_email_from_html(html_text: str) -> str:
    mailto_match = MAILTO_REGEX.search(html_text)
    if mailto_match:
        email = mailto_match.group(1)
        if not email.lower().endswith(INVALID_EMAIL_EXTS):
            return email
    for email in EMAIL_REGEX.findall(html_text):
        if not email.lower().endswith(INVALID_EMAIL_EXTS):
            return email
    return ""


def _find_contact_link(soup: BeautifulSoup, base_url: str) -> str:
    for a in soup.find_all("a", href=True):
        link_text = a.get_text(strip=True)
        if any(kw in link_text for kw in CONTACT_KEYWORDS):
            href = a["href"].strip()
            if href and not href.startswith(("javascript:", "#", "mailto:", "tel:")):
                return urljoin(base_url, href)
    return ""


async def scrape_contact_from_url(url: str, client: httpx.AsyncClient) -> str:
    """メールアドレス優先、無ければお問い合わせフォームURLを1件だけ返す。"""
    if not url:
        return ""

    try:
        resp = await client.get(url)
        if resp.status_code != 200:
            return ""
    except Exception as e:
        logger.debug(f"トップページ取得失敗 ({url}): {e}")
        return ""

    email = _extract_email_from_html(resp.text)
    if email:
        return email

    soup = BeautifulSoup(resp.text, "html.parser")
    base = str(resp.url)
    contact_url = _find_contact_link(soup, base)
    form_url = base if soup.find("form") else ""

    if contact_url and contact_url != base:
        try:
            resp2 = await client.get(contact_url)
            if resp2.status_code == 200:
                email2 = _extract_email_from_html(resp2.text)
                if email2:
                    return email2
                soup2 = BeautifulSoup(resp2.text, "html.parser")
                if soup2.find("form"):
                    form_url = contact_url
                elif not form_url:
                    form_url = contact_url
        except Exception as e:
            logger.debug(f"お問い合わせページ取得失敗 ({contact_url}): {e}")

    return form_url


async def scrape_one_with_limit(item: dict, client: httpx.AsyncClient, semaphore: asyncio.Semaphore) -> tuple[dict, str]:
    url = item.get("url", "").strip()
    if not url:
        return item, ""
    async with semaphore:
        try:
            email = await scrape_contact_from_url(url, client)
        except Exception as e:
            logger.warning(f"スクレイピング失敗 ({url}): {e}")
            email = ""
    return item, email


# ============================================================
# エリア抽出
# ============================================================
def _extract_area(address: str, fallback: str) -> str:
    pref_pattern = r'(北海道|(?:東京|大阪|京都)府|.{2,3}県)'
    city_pattern = r'(?:札幌市|(?:.+?)[市区町村])'
    pref_match = re.search(pref_pattern, address)
    if not pref_match:
        return fallback
    pref = pref_match.group(1)
    rest = address[pref_match.end():]
    city_match = re.match(city_pattern, rest)
    return pref + city_match.group(0) if city_match else pref


# ============================================================
# PostgREST の or_() フィルタ構文に使われる特殊文字
# (, ) カンマ をユーザー入力からエスケープし、意図しないフィルタ破壊/
# 注入を防ぐ。
# ============================================================
def _escape_postgrest_ilike_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace(",", "\\,").replace("(", "\\(").replace(")", "\\)")


# ============================================================
# ヘルスチェック
# ============================================================
@app.get("/")
def health_check():
    return {"status": "ok", "message": "営業リスト管理API 稼働中"}


@app.get("/health")
def health():
    try:
        res = supabase.table("companies").select("id").limit(1).execute()
        return {"status": "ok", "db": "connected", "sample_count": len(res.data)}
    except Exception as e:
        logger.error(f"DB接続エラー: {e}")
        raise HTTPException(status_code=503, detail=f"DB接続失敗: {str(e)}")


@app.get("/places/daily-status")
def daily_status():
    count = get_today_count()
    return {
        "date": today_jst(),
        "used": count,
        "remaining": max(0, DAILY_LIMIT - count),
        "limit": DAILY_LIMIT,
    }


# ============================================================
# Places API 検索
#   ・電話番号は取得しない（fieldMaskから除外）
#   ・websiteUriが無い会社も「Googleから取得した件数」としてはカウントする
#     （表示・保存対象から除外されるだけで、本日取得数には影響しない）
#   ・本日取得数はここ（Google APIから結果が返ってきた時点）でのみ加算する。
#     /places/save では絶対に加算しない。
# ============================================================
@app.get("/places/search", response_model=PlacesSearchResponse)
async def search_places(
    area: str = Query(...),
    keyword: str = Query(...),
    max_results: int = Query(default=10, ge=1, le=20),
    page_token: Optional[str] = Query(default=None),
):
    t_total_start = time.perf_counter()

    if not GOOGLE_PLACES_API_KEY:
        raise HTTPException(status_code=500, detail="GOOGLE_PLACES_API_KEY が設定されていません")

    if not any(area.startswith(pref) for pref in KANTO_PREFECTURES):
        raise HTTPException(status_code=400, detail="対応エリアは関東地方のみです")

    today_count = get_today_count()
    if today_count >= DAILY_LIMIT:
        raise HTTPException(status_code=429, detail=f"本日の取得上限（{DAILY_LIMIT}件）に達しました。")

    # ここでの remaining はGoogleへ問い合わせる件数(pageSize)を抑えるための
    # 事前見積もりに過ぎない。実際に上限を超えないことの保証は、
    # 後段の increment_today_count（Postgres側の原子的なUPDATE）が担う。
    remaining = DAILY_LIMIT - today_count
    actual_max = min(max_results, 10, remaining)
    query_text = f"{area} {keyword}"
    logger.info(f"Places検索: '{query_text}' (最大{actual_max}件, 今日{today_count}/{DAILY_LIMIT}件済み)")

    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": GOOGLE_PLACES_API_KEY,
        "X-Goog-FieldMask": "places.id,places.displayName,places.formattedAddress,places.websiteUri,nextPageToken",
    }
    body = {"textQuery": query_text, "languageCode": "ja", "pageSize": actual_max}
    if page_token:
        body["pageToken"] = page_token

    t_api_start = time.perf_counter()
    try:
        google_client: httpx.AsyncClient = app.state.google_client
        resp = await google_client.post(PLACES_SEARCH_URL, json=body, headers=headers)
        resp.raise_for_status()
        data = resp.json()
    except httpx.HTTPStatusError as e:
        logger.error(f"Places API HTTPエラー: {e.response.status_code} {e.response.text}")
        raise HTTPException(status_code=502, detail=f"Places API エラー: {e.response.status_code}")
    except Exception as e:
        logger.error(f"Places API 通信エラー: {e}")
        raise HTTPException(status_code=502, detail=f"Places API 通信失敗: {str(e)}")
    places_api_sec = time.perf_counter() - t_api_start

    t_parse_start = time.perf_counter()

    raw_places = data.get("places", [])
    next_token = data.get("nextPageToken")

    # ========================================================
    # Googleから実際に返ってきた件数
    #
    # websiteUriの有無は関係ない。
    # DBに保存するかどうかも関係ない。
    # Googleが10件返したなら「10件取得」としてカウントする。
    # ========================================================

    google_fetched_count = len(raw_places)

    # 本日取得数に「Googleから返ってきた生件数」を加算
    today_total = (
        increment_today_count(google_fetched_count)
        if google_fetched_count
        else today_count
    )

    today_remaining = max(0, DAILY_LIMIT - today_total)

    # ========================================================
    # 画面に返すデータを作る
    #
    # websiteUriがない会社は画面に返さない。
    # ただし、本日取得数にはすでに上でカウント済み。
    # ========================================================

    parsed_places = []

    for p in raw_places:
        website = p.get("websiteUri", "").strip()

        # URLがない会社は画面・保存対象から除外
        if not website:
            continue

        parsed_places.append({
            "place_id": p.get("id", ""),
            "name": p.get("displayName", {}).get("text", ""),
            "area": _extract_area(
                p.get("formattedAddress", ""),
                area
            ),
            "url": website,
        })

    returned_count = len(parsed_places)

    logger.info(
        f"Google取得={google_fetched_count}件 / "
        f"URLあり返却={returned_count}件 / "
        f"本日={today_total}/{DAILY_LIMIT}件 / "
        f"残り={today_remaining}件"
    )

    json_parse_sec = time.perf_counter() - t_parse_start

    t_supabase_start = time.perf_counter()
    existing_ids = await get_existing_place_ids([pp["place_id"] for pp in parsed_places])
    supabase_sec = time.perf_counter() - t_supabase_start

    t_response_start = time.perf_counter()
    results = [
        PlacesSearchResult(
            place_id=pp["place_id"],
            name=pp["name"],
            area=pp["area"],
            url=pp["url"],
            already_saved=pp["place_id"] in existing_ids,
        )
        for pp in parsed_places
    ]
    response_obj = PlacesSearchResponse(
        places=results,
        next_page_token=next_token,
        today_total=today_total,
        today_remaining=today_remaining,
        daily_limit=DAILY_LIMIT,
        debug=None,
    )
    response_sec = time.perf_counter() - t_response_start
    total_sec = time.perf_counter() - t_total_start

    if DEBUG_TIMING:
        response_obj.debug = {
            "places_api": round(places_api_sec, 2),
            "json_parse": round(json_parse_sec, 2),
            "supabase": round(supabase_sec, 2),
            "response": round(response_sec, 2),
            "total": round(total_sec, 2),
            "google_fetched_count": google_fetched_count,
            "today_total": today_total,
            "today_remaining": today_remaining,
        }
        logger.info(
            f"Places検索タイミング: api={places_api_sec:.2f}s parse={json_parse_sec:.2f}s "
            f"supabase={supabase_sec:.2f}s response={response_sec:.2f}s total={total_sec:.2f}s"
        )

    logger.info(
        f"Places検索結果: Google={google_fetched_count}件 / "
        f"表示={len(results)}件 / 本日={today_total}/{DAILY_LIMIT}件"
    )
    return response_obj


# ============================================================
# Places 検索結果をDBに保存（スクレイピング付き）
#   URLが無い会社は保存しない
#   ※本日取得数（daily_search_log）は一切変更しない。
#     加算は /places/search 側でGoogle取得時点に完了済み。
# ============================================================
@app.post("/places/save", status_code=201)
async def save_places(req: SavePlacesRequest):
    skipped_dup: List[str] = []

    places_with_url = [item for item in req.places if item.get("url", "").strip()]

    place_ids = [item.get("place_id", "") for item in places_with_url]
    existing_ids = await get_existing_place_ids(place_ids)

    to_process: List[dict] = []
    seen_in_batch: set = set()
    for item in places_with_url:
        place_id = item.get("place_id", "")
        if place_id and (place_id in existing_ids or place_id in seen_in_batch):
            skipped_dup.append(item.get("name", ""))
            continue
        if place_id:
            seen_in_batch.add(place_id)
        to_process.append(item)

    http_client: httpx.AsyncClient = app.state.http_client
    semaphore = asyncio.Semaphore(SCRAPE_CONCURRENCY)
    scrape_results = await asyncio.gather(
        *(scrape_one_with_limit(item, http_client, semaphore) for item in to_process)
    )

    payloads = []
    for item, email in scrape_results:
        name = item.get("name", "").strip()
        if not name:
            continue
        payloads.append({
            "name": name,
            "area": item.get("area", "").strip(),
            "email": email,
            "url": item.get("url", "").strip(),
            "status": "未送信",
            "place_id": item.get("place_id", ""),
        })

    saved: List[dict] = []
    if payloads:
        try:
            res = await asyncio.to_thread(lambda: supabase.table("companies").insert(payloads).execute())
            saved = res.data or []
        except Exception as e:
            logger.error(f"バッチINSERT失敗、1件ずつ保存にフォールバックします: {e}")
            for p in payloads:
                try:
                    r = await asyncio.to_thread(lambda p=p: supabase.table("companies").insert(p).execute())
                    if r.data:
                        saved.append(r.data[0])
                except Exception as e2:
                    logger.error(f"個別INSERT失敗 ({p['name']}): {e2}")
                    skipped_dup.append(p["name"])

    # 本日取得数は /places/search で既に確定しているので、ここでは
    # 現在値を読み取って返すだけ。加算は絶対に行わない。
    today_total = get_today_count()
    today_remaining = max(0, DAILY_LIMIT - today_total)

    logger.info(
        f"保存完了: {len(saved)}件 / 重複: {len(skipped_dup)}件 / "
        f"本日Google取得合計(参考表示): {today_total}/{DAILY_LIMIT}件"
    )

    return {
        "ok": True,
        "saved_count": len(saved),
        "skipped_duplicate": skipped_dup,
        "today_total": today_total,
        "today_remaining": today_remaining,
        "data": saved,
    }


# ============================================================
# 会社一覧・単体操作
# ============================================================
def _apply_company_filters(query, area: str, keyword: str, status: str):
    """
    /companies と /companies/count の両方で使う絞り込み条件を1箇所に集約。
    （以前は同じ条件分岐が2箇所にコピペされる想定だったため、重複を排除）
    keyword はカンマ・括弧・バックスラッシュをエスケープしてから
    or_() に渡す。エスケープしないと、keyword に "," や ")" が
    含まれた場合に PostgREST のフィルタ構文が壊れたり、意図しない
    条件として解釈される恐れがあるため。
    """
    if area:
        query = query.eq("area", area)
    if keyword:
        safe_keyword = _escape_postgrest_ilike_value(keyword)
        query = query.or_(f"name.ilike.%{safe_keyword}%,email.ilike.%{safe_keyword}%")
    if status:
        query = query.eq("status", status)
    return query


@app.get("/companies")
def get_companies(
    area: str = Query(default=""),
    keyword: str = Query(default=""),
    status: str = Query(default=""),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    """
    会社一覧の取得のみを行う軽量API。

    - count="exact" を外した。付けたままだとPostgRESTが毎回 COUNT(*) を
      実行してから実データを返すため、一覧を開くだけで余計なフルテーブル
      スキャン相当のコストがかかっていた。
    - 表示に使う列だけを取得する（COMPANY_LIST_COLUMNS）。
    - 総件数が欲しい場合は GET /companies/count を別途呼び出すこと。
      一覧描画と件数取得を分離することで、画面を開いた瞬間に
      一覧だけを先に返せるようになる。
    - 並び順は id 降順（新しく追加された会社ほど先に来る）。1ページ目
      （offset=0）を開けば、直近で取得・保存した会社が一番上に来る。
    - display_no: 画面表示用の連番。DBのid(PRIMARY KEY)は一切更新せず、
      offset+1 から始まる連番をこのエンドポイントのレスポンス生成時に
      Python側で付与するだけ。ページをまたいでも
      offset=0  → 1,2,3,...（最新のものから）
      offset=20 → 21,22,23,...
      のように連続した番号になる。
    """
    try:
        query = supabase.table("companies").select(COMPANY_LIST_COLUMNS)
        query = _apply_company_filters(query, area, keyword, status)
        query = query.order("id", desc=True)
        res = query.range(offset, offset + limit - 1).execute()

        rows = []
        for i, row in enumerate(res.data, start=offset + 1):
            item = dict(row)
            item["display_no"] = i
            rows.append(item)

        return {"data": rows, "limit": limit, "offset": offset}
    except Exception as e:
        logger.error(f"companies SELECT エラー: {e}")
        raise HTTPException(status_code=500, detail=f"データ取得失敗: {str(e)}")


@app.get("/companies/count")
def get_companies_count(
    area: str = Query(default=""),
    keyword: str = Query(default=""),
    status: str = Query(default=""),
):
    """
    総件数のみを返す専用API。
    /companies から count="exact" を分離した結果、ページネーション表示など
    「件数がどうしても必要な場面」でだけ呼び出す形にしている。
    select("id") とすることで、COUNT自体は正確に行いつつ本文データの
    転送量は最小限に抑える。
    """
    try:
        query = supabase.table("companies").select("id", count="exact")
        query = _apply_company_filters(query, area, keyword, status)
        res = query.limit(1).execute()
        return {"total": res.count or 0}
    except Exception as e:
        logger.error(f"companies COUNT エラー: {e}")
        raise HTTPException(status_code=500, detail=f"件数取得失敗: {str(e)}")


@app.get("/company/{id}")
def get_company(id: int):
    try:
        res = supabase.table("companies").select(COMPANY_LIST_COLUMNS).eq("id", id).maybe_single().execute()
        if not res or not res.data:
            raise HTTPException(status_code=404, detail="会社が見つかりません")
        return res.data
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"データ取得失敗: {str(e)}")


@app.post("/company", status_code=201)
def add_company(data: CompanyCreate):
    try:
        name = data.name.strip()
        if not name:
            raise HTTPException(status_code=422, detail="会社名は必須です")
        payload = {
            "name": name,
            "area": (data.area or "").strip(),
            "email": (data.email or "").strip(),
            "url": (data.url or "").strip(),
            "status": "未送信",
            "place_id": "",
        }
        res = supabase.table("companies").insert(payload).execute()
        return {"ok": True, "data": res.data[0] if res.data else None}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"追加失敗: {str(e)}")


@app.put("/company/{id}")
def update_company(id: int, data: CompanyUpdate):
    try:
        payload = {k: v for k, v in data.model_dump().items() if v is not None}
        if not payload:
            raise HTTPException(status_code=422, detail="更新するフィールドがありません")
        res = supabase.table("companies").update(payload).eq("id", id).execute()
        if not res.data:
            raise HTTPException(status_code=404, detail="会社が見つかりません")
        return {"ok": True, "data": res.data[0]}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"更新失敗: {str(e)}")


@app.delete("/company/{id}")
def delete_company(id: int):
    """
    会社を削除する。

    idの振り直し（resequence）は一切行わない。DBのid列はSupabase
    (PostgreSQL)の内部主キーとしてのみ使用し、削除後に欠番が発生しても
    そのままにする。画面上の連番表示は GET /companies の display_no
    （offset+index+1で都度計算される表示専用の値）を使う。
    """
    try:
        check = supabase.table("companies").select("id").eq("id", id).execute()
        if not check.data:
            raise HTTPException(status_code=404, detail="会社が見つかりません")
        supabase.table("companies").delete().eq("id", id).execute()
        return {"ok": True, "deleted_id": id}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"company DELETE エラー (id={id}): {e}")
        raise HTTPException(status_code=500, detail=f"削除失敗: {str(e)}")


@app.post("/status/{id}")
def change_status(id: int):
    try:
        res = supabase.table("companies").select("status").eq("id", id).maybe_single().execute()
        if not res or not res.data:
            raise HTTPException(status_code=404, detail="会社が見つかりません")
        current = res.data.get("status", "未送信")
        next_status = STATUS_FLOW[(STATUS_FLOW.index(current) + 1) % len(STATUS_FLOW)] if current in STATUS_FLOW else "未送信"
        supabase.table("companies").update({"status": next_status}).eq("id", id).execute()
        return {"ok": True, "id": id, "before": current, "after": next_status}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ステータス更新失敗: {str(e)}")


@app.post("/status/{id}/set")
def set_status(id: int, status: str = Query(...)):
    try:
        if status not in STATUS_FLOW:
            raise HTTPException(status_code=422, detail=f"無効なステータス。有効値: {STATUS_FLOW}")
        check = supabase.table("companies").select("id").eq("id", id).execute()
        if not check.data:
            raise HTTPException(status_code=404, detail="会社が見つかりません")
        supabase.table("companies").update({"status": status}).eq("id", id).execute()
        return {"ok": True, "id": id, "status": status}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ステータス設定失敗: {str(e)}")