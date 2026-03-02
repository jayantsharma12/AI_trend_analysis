import argparse
import asyncio
import json
import logging
import os
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

from playwright.async_api import Browser, BrowserContext, Page, async_playwright

try:
    from openai import AsyncOpenAI
except Exception:  # pragma: no cover
    AsyncOpenAI = None  # type: ignore


ALLOWED_CATEGORIES: Dict[str, List[str]] = {
    "Bedroom": [
        "Beds",
        "Headboards",
        "Cupboards",
        "Chest of Drawer",
        "Ottomans",
        "Love Seats",
        "Side Tables",
    ],
    "Living": [
        "Sofas",
        "TV Console",
        "Accent Tables",
        "Coffee Tables",
        "Statement Chairs",
        "Chairs",
        "Book Rack",
        "Knock down cases",
    ],
    "Dining Room": [
        "Dining Sets",
        "Dining Tables",
        "Dining Chairs",
        "Cupboards",
    ],
}

TREND_LABEL_PATTERNS = [
    re.compile(r"best\s*seller", re.I),
    re.compile(r"trending", re.I),
    re.compile(r"most\s*popular", re.I),
    re.compile(r"top\s*rated", re.I),
]


@dataclass
class Product:
    name: str = ""
    price: str = ""
    currency: str = ""
    rating: str = ""
    review_count: str = ""
    trend_indicator: str = "Estimated Trending"
    product_url: str = ""


@dataclass
class SiteResult:
    website: str
    category: str
    subcategory: str
    products: List[Product] = field(default_factory=list)


class FurnitureTrendAgent:
    def __init__(
        self,
        allowed_categories: Dict[str, List[str]],
        *,
        openai_model: str = "gpt-4o-mini",
        max_products_per_site: int = 30,
        timeout_ms: int = 30000,
        max_retries: int = 3,
        min_delay_s: float = 0.7,
        max_delay_s: float = 1.8,
        headless: bool = True,
    ) -> None:
        self.allowed_categories = allowed_categories
        self.openai_model = openai_model
        self.max_products_per_site = max_products_per_site
        self.timeout_ms = timeout_ms
        self.max_retries = max_retries
        self.min_delay_s = min_delay_s
        self.max_delay_s = max_delay_s
        self.headless = headless

        self.logger = logging.getLogger(self.__class__.__name__)
        self._classify_cache: Dict[str, Optional[Tuple[str, str]]] = {}
        self._trend_cache: Dict[str, str] = {}

        self.client = AsyncOpenAI() if (AsyncOpenAI and os.getenv("OPENAI_API_KEY")) else None
        if self.client is None:
            self.logger.warning(
                "OPENAI_API_KEY not set or openai package unavailable. Falling back to heuristic-only mode."
            )

    async def _random_delay(self) -> None:
        await asyncio.sleep(random.uniform(self.min_delay_s, self.max_delay_s))

    async def _with_retries(self, coro_factory, operation: str):
        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return await coro_factory()
            except Exception as exc:  # pragma: no cover
                last_error = exc
                self.logger.warning("%s failed (%s/%s): %s", operation, attempt, self.max_retries, exc)
                await asyncio.sleep(min(2 ** attempt, 6) + random.random())
        raise RuntimeError(f"{operation} failed after {self.max_retries} retries") from last_error

    def _flatten_allowed_subcategories(self) -> List[str]:
        out: List[str] = []
        for _, subs in self.allowed_categories.items():
            out.extend(subs)
        return out

    async def classify_category(self, breadcrumb_or_title: str) -> Optional[Tuple[str, str]]:
        key = breadcrumb_or_title.strip().lower()
        if not key:
            return None
        if key in self._classify_cache:
            return self._classify_cache[key]

        allowed_flat = self._flatten_allowed_subcategories()

        if self.client:
            prompt = (
                "You map furniture category text to one allowed pair.\n"
                f"Allowed categories JSON: {json.dumps(self.allowed_categories)}\n"
                f"Input text: {breadcrumb_or_title}\n"
                "Return JSON only with keys: category, subcategory, matched (true/false)."
            )
            try:
                response = await self.client.responses.create(
                    model=self.openai_model,
                    input=prompt,
                    temperature=0,
                )
                text = response.output_text.strip()
                data = json.loads(text)
                if data.get("matched"):
                    result = (data["category"], data["subcategory"])
                    self._classify_cache[key] = result
                    return result
            except Exception as exc:  # pragma: no cover
                self.logger.debug("LLM classification failed; using heuristic: %s", exc)

        low = breadcrumb_or_title.lower()
        for top, subs in self.allowed_categories.items():
            for sub in subs:
                if sub.lower() in low:
                    result = (top, sub)
                    self._classify_cache[key] = result
                    return result

        alias_map = {
            "bed": ("Bedroom", "Beds"),
            "headboard": ("Bedroom", "Headboards"),
            "wardrobe": ("Bedroom", "Cupboards"),
            "chest": ("Bedroom", "Chest of Drawer"),
            "ottoman": ("Bedroom", "Ottomans"),
            "loveseat": ("Bedroom", "Love Seats"),
            "side table": ("Bedroom", "Side Tables"),
            "sofa": ("Living", "Sofas"),
            "tv": ("Living", "TV Console"),
            "console": ("Living", "TV Console"),
            "accent table": ("Living", "Accent Tables"),
            "coffee table": ("Living", "Coffee Tables"),
            "chair": ("Living", "Chairs"),
            "book": ("Living", "Book Rack"),
            "dining set": ("Dining Room", "Dining Sets"),
            "dining table": ("Dining Room", "Dining Tables"),
            "dining chair": ("Dining Room", "Dining Chairs"),
        }
        for token, pair in alias_map.items():
            if token in low:
                self._classify_cache[key] = pair
                return pair

        self._classify_cache[key] = None
        return None

    async def detect_trending(self, card_text: str, rating: Optional[float], review_count: Optional[int], index: int) -> str:
        text_key = card_text.strip().lower()
        if text_key in self._trend_cache:
            return self._trend_cache[text_key]

        for pattern in TREND_LABEL_PATTERNS:
            if pattern.search(card_text):
                self._trend_cache[text_key] = pattern.pattern.replace("\\s*", " ").replace("(?i)", "")
                return "Best Seller"

        if self.client:
            prompt = (
                "Given the text extracted from a furniture product card, decide if it includes a trend indicator "
                "like Best Seller, Trending, Most Popular, Top Rated.\n"
                f"Text: {card_text}\n"
                "Return one token exactly: LABEL_FOUND or NO_LABEL."
            )
            try:
                response = await self.client.responses.create(
                    model=self.openai_model,
                    input=prompt,
                    temperature=0,
                )
                decision = response.output_text.strip().upper()
                if "LABEL_FOUND" in decision:
                    self._trend_cache[text_key] = "Best Seller"
                    return "Best Seller"
            except Exception as exc:  # pragma: no cover
                self.logger.debug("LLM trend detection failed; using heuristic: %s", exc)

        score = 0.0
        if rating is not None:
            score += (rating / 5.0) * 0.45
        if review_count is not None:
            score += min(review_count / 200.0, 1.0) * 0.4
        score += max(0.0, (12 - index) / 12.0) * 0.15

        indicator = "Estimated Trending" if score >= 0.55 else "Potentially Popular"
        self._trend_cache[text_key] = indicator
        return indicator

    async def _extract_product_cards(self, page: Page, site_url: str) -> List[Dict[str, Any]]:
        script = """
        () => {
          const candidates = Array.from(document.querySelectorAll('a, article, li, div'));
          const out = [];
          const seen = new Set();

          for (const el of candidates) {
            const text = (el.innerText || '').trim();
            if (!text || text.length < 10) continue;
            const hrefNode = el.closest('a') || el.querySelector('a');
            const href = hrefNode ? hrefNode.getAttribute('href') : '';

            const priceMatch = text.match(/([$£€])\s?([\d,.]+)/);
            if (!priceMatch) continue;

            const nameNode = el.querySelector('h1,h2,h3,h4,.product-title,.title,[data-product-title]');
            const name = (nameNode?.textContent || text.split('\n')[0] || '').trim();
            if (!name) continue;

            const ratingMatch = text.match(/([0-5](?:\.\d)?)\s*(?:\/\s*5|stars?)/i);
            const reviewMatch = text.match(/\(?([\d,]{1,6})\)?\s*(?:reviews?|ratings?)/i);

            const id = `${name}|${href}|${priceMatch[0]}`;
            if (seen.has(id)) continue;
            seen.add(id);

            out.push({
              name,
              href,
              price_raw: priceMatch[2] || '',
              currency: priceMatch[1] || '',
              rating_raw: ratingMatch ? ratingMatch[1] : '',
              review_count_raw: reviewMatch ? reviewMatch[1] : '',
              card_text: text.slice(0, 1200),
            });
          }
          return out.slice(0, 80);
        }
        """
        cards = await page.evaluate(script)
        for c in cards:
            c["href"] = urljoin(site_url, c.get("href") or "")
        return cards

    async def extract_products(self, page: Page, site_url: str) -> List[SiteResult]:
        cards = await self._extract_product_cards(page, site_url)
        grouped: Dict[Tuple[str, str], List[Product]] = {}

        for idx, card in enumerate(cards):
            text_for_classification = f"{card.get('name', '')}\n{card.get('card_text', '')}"
            classified = await self.classify_category(text_for_classification)
            if not classified:
                continue

            category, subcategory = classified
            rating = None
            reviews = None
            try:
                if card.get("rating_raw"):
                    rating = float(str(card["rating_raw"]).replace(",", ""))
            except ValueError:
                rating = None
            try:
                if card.get("review_count_raw"):
                    reviews = int(str(card["review_count_raw"]).replace(",", ""))
            except ValueError:
                reviews = None

            trend_indicator = await detect_with_retry(
                self,
                card.get("card_text", ""),
                rating,
                reviews,
                idx,
            )

            product = Product(
                name=card.get("name", ""),
                price=card.get("price_raw", ""),
                currency=card.get("currency", ""),
                rating=str(rating) if rating is not None else "",
                review_count=str(reviews) if reviews is not None else "",
                trend_indicator=trend_indicator,
                product_url=card.get("href", ""),
            )
            grouped.setdefault((category, subcategory), []).append(product)

        results: List[SiteResult] = []
        domain = urlparse(site_url).netloc
        for (category, subcategory), products in grouped.items():
            results.append(
                SiteResult(
                    website=domain,
                    category=category,
                    subcategory=subcategory,
                    products=products[: self.max_products_per_site],
                )
            )
        return results

    async def _discover_candidate_paths(self, page: Page, base_url: str) -> List[str]:
        await page.goto(base_url, wait_until="domcontentloaded", timeout=self.timeout_ms)
        await self._random_delay()
        hrefs = await page.eval_on_selector_all(
            "a[href]",
            "els => els.map(e => e.getAttribute('href')).filter(Boolean)",
        )

        keywords = {
            "bed",
            "headboard",
            "cupboard",
            "drawer",
            "ottoman",
            "loveseat",
            "side-table",
            "sofa",
            "console",
            "accent",
            "coffee-table",
            "chair",
            "book",
            "dining",
            "table",
        }

        candidates: List[str] = []
        for href in hrefs:
            abs_url = urljoin(base_url, href)
            p = urlparse(abs_url)
            if p.netloc and p.netloc not in urlparse(base_url).netloc:
                continue
            low = abs_url.lower()
            if any(k in low for k in keywords):
                candidates.append(abs_url)

        deduped = []
        seen = set()
        for url in candidates:
            if url in seen:
                continue
            seen.add(url)
            deduped.append(url)
        return deduped[:15]

    async def crawl_site(self, browser: Browser, site_url: str) -> List[Dict[str, Any]]:
        self.logger.info("Crawling %s", site_url)
        context: BrowserContext = await browser.new_context()
        page: Page = await context.new_page()
        page.set_default_timeout(self.timeout_ms)

        async def run() -> List[SiteResult]:
            paths = await self._discover_candidate_paths(page, site_url)
            all_results: List[SiteResult] = []

            for p in paths:
                try:
                    await page.goto(p, wait_until="domcontentloaded", timeout=self.timeout_ms)
                    await self._random_delay()
                    extracted = await self.extract_products(page, site_url)
                    all_results.extend(extracted)
                except Exception as exc:  # pragma: no cover
                    self.logger.debug("Skipping path %s due to: %s", p, exc)

            merged: Dict[Tuple[str, str, str], SiteResult] = {}
            for res in all_results:
                key = (res.website, res.category, res.subcategory)
                if key not in merged:
                    merged[key] = SiteResult(
                        website=res.website,
                        category=res.category,
                        subcategory=res.subcategory,
                        products=[],
                    )
                merged[key].products.extend(res.products)

            for key, data in merged.items():
                dedupe_map: Dict[str, Product] = {}
                for prod in data.products:
                    k = (prod.name + "|" + prod.product_url).strip().lower()
                    if k and k not in dedupe_map:
                        dedupe_map[k] = prod
                data.products = list(dedupe_map.values())[: self.max_products_per_site]

            return list(merged.values())

        try:
            results = await self._with_retries(run, f"crawl_site({site_url})")
            return [self.normalize_output(r) for r in results if r.products]
        finally:
            await context.close()

    def normalize_output(self, result: SiteResult) -> Dict[str, Any]:
        return {
            "website": result.website,
            "category": result.category,
            "subcategory": result.subcategory,
            "products": [
                {
                    "name": p.name,
                    "price": p.price,
                    "currency": p.currency,
                    "rating": p.rating,
                    "review_count": p.review_count,
                    "trend_indicator": p.trend_indicator,
                    "product_url": p.product_url,
                }
                for p in result.products
            ],
        }

    async def run(self, sites: List[str]) -> List[Dict[str, Any]]:
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=self.headless)
            try:
                tasks = [self.crawl_site(browser, site) for site in sites]
                nested_results = await asyncio.gather(*tasks, return_exceptions=True)
            finally:
                await browser.close()

        final: List[Dict[str, Any]] = []
        for site, res in zip(sites, nested_results):
            if isinstance(res, Exception):  # pragma: no cover
                self.logger.error("Site failed %s: %s", site, res)
                continue
            final.extend(res)
        return final


async def detect_with_retry(
    agent: FurnitureTrendAgent,
    card_text: str,
    rating: Optional[float],
    review_count: Optional[int],
    index: int,
) -> str:
    return await agent._with_retries(
        lambda: agent.detect_trending(card_text, rating, review_count, index),
        "detect_trending",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Furniture trending-product extraction agent")
    parser.add_argument(
        "--sites",
        nargs="+",
        required=True,
        help="List of furniture website URLs",
    )
    parser.add_argument("--timeout-ms", type=int, default=30000)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--max-products", type=int, default=30)
    parser.add_argument("--headful", action="store_true", help="Run browser in headful mode")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON")
    return parser.parse_args()


async def _main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    agent = FurnitureTrendAgent(
        ALLOWED_CATEGORIES,
        timeout_ms=args.timeout_ms,
        max_retries=args.max_retries,
        max_products_per_site=args.max_products,
        headless=not args.headful,
    )

    start = time.time()
    results = await agent.run(args.sites)
    elapsed = time.time() - start
    logging.getLogger("FurnitureTrendAgent").info("Completed in %.2fs", elapsed)

    if args.pretty:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(_main())
