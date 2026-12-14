"""Configuration and Polite Allowlisted Esplora HTTP Client for `bitcoin_data`.

Reuses validation & exception hierarchy from Phase 1 (`bitcoin_api_client.py`)
while adding block pagination, mempool polling, Retry-After handling, request budgets,
and strict anti-evasion rate limiting (never rotates providers to bypass HTTP 429).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests

from bitcoin_api_client import (
    ALLOWED_API_PROVIDERS,
    BitcoinAPIError,
    COINBASE_ZERO_TXID,
    DEFAULT_PROVIDER_ORDER,
    InvalidTxidError,
    RateLimitExceededError,
    TXID_HEX_PATTERN,
    TransactionNotFoundError,
    UpstreamAPIError,
    _validate_allowlisted_providers,
    validate_txid,
)

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR: Path = PROJECT_ROOT / "data" / "bitcoin_live"
DEFAULT_DB_PATH: Path = DEFAULT_DATA_DIR / "bitcoin_transactions.sqlite3"
DEFAULT_PROCESSED_DIR: Path = DEFAULT_DATA_DIR / "processed"
DEFAULT_MVP_RESULTS_DIR: Path = PROJECT_ROOT / "results" / "real_bitcoin_mvp"

ESPLORA_BLOCK_PAGE_SIZE: int = 25
DEFAULT_MIN_CONFIRMATIONS: int = 6
DEFAULT_RATE_INTERVAL_SECONDS: float = 0.25
DEFAULT_TIMEOUT_SECONDS: float = 12.0
DEFAULT_MAX_RETRIES: int = 3
DEFAULT_BACKOFF_BASE_SECONDS: float = 1.0
DEFAULT_POLL_INTERVAL_SECONDS: float = 5.0
DEFAULT_MAX_CONTEXT_NODES: int = 50_000


def validate_block_hash(block_hash: Any) -> str:
    """Validate a 64-character hex Bitcoin block hash."""
    if not isinstance(block_hash, str):
        raise ValueError("Block hash phải là chuỗi 64 ký tự hex.")
    cleaned = block_hash.strip().lower()
    if not TXID_HEX_PATTERN.fullmatch(cleaned):
        raise ValueError(f"Block hash không hợp lệ: '{cleaned[:24]}'")
    return cleaned


@dataclass
class CollectorLimits:
    """Runtime, request, and graph context bounds for safe public API usage."""

    max_requests: Optional[int] = 2500
    max_runtime_seconds: Optional[float] = 900.0
    max_context_nodes: int = DEFAULT_MAX_CONTEXT_NODES
    min_request_interval_seconds: float = DEFAULT_RATE_INTERVAL_SECONDS
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES
    backoff_base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS
    poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS
    min_confirmations: int = DEFAULT_MIN_CONFIRMATIONS


class CollectorHTTPClient:
    """Polite Esplora REST client for historical block pagination and mempool polling.

    API Safety Guarantees (Section B10):
    - Enforces `min_request_interval_seconds` between all HTTP calls.
    - Tracks `requests_made` against `max_requests` budget.
    - Respects `Retry-After` headers and exponential backoff on HTTP 429.
    - NEVER switches to a fallback provider on HTTP 429 (no multi-provider rate-limit evasion).
      Fallback `blockstream.info` is used strictly when primary `mempool.space` has a
      network error or HTTP 5xx server outage.
    """

    def __init__(
        self,
        providers: Tuple[str, ...] = DEFAULT_PROVIDER_ORDER,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS,
        min_request_interval_seconds: float = DEFAULT_RATE_INTERVAL_SECONDS,
        max_requests: Optional[int] = None,
        session: Optional[requests.Session] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        error_logger: Optional[Callable[[str, str, Optional[int], str], None]] = None,
    ) -> None:
        self.providers = _validate_allowlisted_providers(tuple(providers))
        self.timeout_seconds = max(1.0, min(float(timeout_seconds), 30.0))
        self.max_retries = max(0, min(int(max_retries), 5))
        self.backoff_base_seconds = max(0.0, min(float(backoff_base_seconds), 10.0))
        self.min_request_interval_seconds = max(0.0, min(float(min_request_interval_seconds), 10.0))
        self.max_requests = int(max_requests) if max_requests is not None else None

        self._session = session if session is not None else requests.Session()
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._error_logger = error_logger
        self._last_request_ts: Optional[float] = None
        self._cache: Dict[str, Any] = {}
        self.requests_made: int = 0
        self.last_provider_used: Optional[str] = None

    def close(self) -> None:
        try:
            self._session.close()
        except Exception:
            pass

    def remaining_budget(self) -> Optional[int]:
        if self.max_requests is None:
            return None
        return max(0, self.max_requests - self.requests_made)

    def _log_error(self, endpoint: str, err_type: str, status: Optional[int], message: str) -> None:
        if self._error_logger is not None:
            try:
                self._error_logger(endpoint, err_type, status, message)
            except Exception:
                pass

    def _throttle(self) -> None:
        if self._last_request_ts is not None and self.min_request_interval_seconds > 0:
            elapsed = self._clock() - self._last_request_ts
            wait_s = self.min_request_interval_seconds - elapsed
            if wait_s > 0:
                self._sleep(wait_s)
        self._last_request_ts = self._clock()

    @staticmethod
    def _parse_retry_after(headers: Any, default_wait: float) -> float:
        if not headers:
            return default_wait
        raw = headers.get("Retry-After") or headers.get("retry-after")
        if raw is None:
            return default_wait
        try:
            parsed = float(raw)
            return max(default_wait, min(parsed, 60.0))
        except (TypeError, ValueError):
            return default_wait

    def _get(
        self,
        path_suffix: str,
        expect_json: bool = True,
        cache_immutable: bool = False,
    ) -> Tuple[Any, str]:
        if cache_immutable and path_suffix in self._cache:
            cached_val, cached_prov = self._cache[path_suffix]
            self.last_provider_used = cached_prov
            return cached_val, cached_prov

        provider_errors: List[str] = []

        for provider_base in self.providers:
            url = f"{provider_base}{path_suffix}"
            provider_name = urlparse(provider_base).netloc

            for attempt in range(self.max_retries + 1):
                if self.max_requests is not None and self.requests_made >= self.max_requests:
                    raise RateLimitExceededError(
                        f"Đã đạt giới hạn ngân sách truy vấn API tối đa ({self.max_requests} requests)."
                    )

                self._throttle()
                self.requests_made += 1

                try:
                    resp = self._session.get(
                        url,
                        timeout=self.timeout_seconds,
                        headers={
                            "Accept": "application/json" if expect_json else "text/plain",
                            "User-Agent": "EllipticGNN-BitcoinDataCollector/2.0",
                        },
                    )
                except requests.Timeout:
                    msg = f"{provider_name}: Request timeout ({self.timeout_seconds}s) trên {path_suffix}"
                    self._log_error(path_suffix, "TIMEOUT", None, msg)
                    if attempt < self.max_retries:
                        self._sleep(self.backoff_base_seconds * (2 ** attempt))
                        continue
                    provider_errors.append(msg)
                    break
                except requests.RequestException as exc:
                    msg = f"{provider_name}: Lỗi kết nối mạng ({exc.__class__.__name__}) trên {path_suffix}"
                    self._log_error(path_suffix, "CONNECTION_ERROR", None, msg)
                    if attempt < self.max_retries:
                        self._sleep(self.backoff_base_seconds * (2 ** attempt))
                        continue
                    provider_errors.append(msg)
                    break

                code = int(resp.status_code)
                if code == 404:
                    raise TransactionNotFoundError(f"HTTP 404 không tìm thấy tài nguyên: {path_suffix} ({provider_name})")

                if code == 429:
                    # STRICT POLICY: Never switch providers to evade HTTP 429!
                    default_backoff = max(1.0, self.backoff_base_seconds * (2 ** (attempt + 1)))
                    wait_s = self._parse_retry_after(getattr(resp, "headers", None), default_backoff)
                    msg = f"{provider_name}: HTTP 429 Too Many Requests tại {path_suffix} (chờ {wait_s:.2f}s)"
                    self._log_error(path_suffix, "HTTP_429_RATE_LIMIT", 429, msg)
                    if attempt < self.max_retries:
                        self._sleep(wait_s)
                        continue
                    raise RateLimitExceededError(
                        f"Nhà cung cấp {provider_name} trả về HTTP 429 sau {self.max_retries + 1} lần thử. "
                        "Dừng thu thập an toàn để tôn trọng giới hạn API công cộng."
                    )

                if 500 <= code < 600:
                    msg = f"{provider_name}: Lỗi máy chủ HTTP {code} tại {path_suffix}"
                    self._log_error(path_suffix, "HTTP_5XX", code, msg)
                    if attempt < self.max_retries:
                        self._sleep(self.backoff_base_seconds * (2 ** attempt))
                        continue
                    provider_errors.append(msg)
                    break

                if code != 200:
                    msg = f"{provider_name}: Phản hồi HTTP {code} không hợp lệ tại {path_suffix}"
                    self._log_error(path_suffix, "HTTP_UNEXPECTED", code, msg)
                    provider_errors.append(msg)
                    break

                if expect_json:
                    try:
                        data = resp.json()
                    except ValueError as exc:
                        msg = f"{provider_name}: JSON không hợp lệ tại {path_suffix}"
                        self._log_error(path_suffix, "INVALID_JSON", code, msg)
                        provider_errors.append(msg)
                        break
                else:
                    data = resp.text.strip()

                self.last_provider_used = provider_name
                if cache_immutable:
                    if len(self._cache) >= 1024:
                        self._cache.pop(next(iter(self._cache)))
                    self._cache[path_suffix] = (data, provider_name)
                return data, provider_name

        raise UpstreamAPIError("; ".join(provider_errors) if provider_errors else f"Không thể gọi {path_suffix}")

    def get_tip_height(self) -> int:
        data, _ = self._get("/blocks/tip/height", expect_json=True, cache_immutable=False)
        if not isinstance(data, int) or isinstance(data, bool) or data < 0:
            raise UpstreamAPIError(f"Tip height không hợp lệ: {data!r}")
        return int(data)

    def get_block_hash(self, height: int) -> str:
        if not isinstance(height, int) or isinstance(height, bool) or height < 0:
            raise ValueError("Block height phải là số nguyên không âm.")
        text, _ = self._get(f"/block-height/{height}", expect_json=False, cache_immutable=False)
        try:
            return validate_block_hash(text)
        except ValueError as exc:
            raise UpstreamAPIError(str(exc)) from exc

    def get_block_metadata(self, block_hash: str) -> Dict[str, Any]:
        clean_hash = validate_block_hash(block_hash)
        data, _ = self._get(f"/block/{clean_hash}", expect_json=True, cache_immutable=True)
        if not isinstance(data, dict):
            raise UpstreamAPIError("Block metadata phải là JSON object.")
        if str(data.get("id", "")).lower() != clean_hash:
            raise UpstreamAPIError("Block id trả về không khớp với block_hash yêu cầu.")
        if not isinstance(data.get("height"), int) or not isinstance(data.get("tx_count"), int):
            raise UpstreamAPIError("Block metadata thiếu height hoặc tx_count hợp lệ.")
        if not isinstance(data.get("timestamp"), int):
            raise UpstreamAPIError("Block metadata thiếu timestamp hợp lệ.")
        return data

    def get_block_status(self, block_hash: str) -> Dict[str, Any]:
        clean_hash = validate_block_hash(block_hash)
        data, _ = self._get(f"/block/{clean_hash}/status", expect_json=True, cache_immutable=False)
        if not isinstance(data, dict) or not isinstance(data.get("in_best_chain"), bool):
            raise UpstreamAPIError("Block status thiếu trường boolean in_best_chain.")
        return data

    def get_block_txs_page(self, block_hash: str, start_index: int) -> List[Dict[str, Any]]:
        clean_hash = validate_block_hash(block_hash)
        if not isinstance(start_index, int) or start_index < 0 or (start_index % ESPLORA_BLOCK_PAGE_SIZE != 0):
            raise ValueError(
                f"start_index ({start_index}) phải là bội số không âm của {ESPLORA_BLOCK_PAGE_SIZE}."
            )
        data, _ = self._get(f"/block/{clean_hash}/txs/{start_index}", expect_json=True, cache_immutable=False)
        if not isinstance(data, list):
            raise UpstreamAPIError("Block transactions page phải là JSON array.")
        for item in data:
            if not isinstance(item, dict) or "txid" not in item or not isinstance(item.get("vin"), list) or not isinstance(item.get("vout"), list):
                raise UpstreamAPIError("Phần tử giao dịch trong trang block thiếu txid/vin/vout hợp lệ.")
        return data

    def get_mempool_recent(self) -> List[Dict[str, Any]]:
        data, _ = self._get("/mempool/recent", expect_json=True, cache_immutable=False)
        if not isinstance(data, list):
            raise UpstreamAPIError("/mempool/recent phải trả về JSON array.")
        valid_items: List[Dict[str, Any]] = []
        for item in data:
            if isinstance(item, dict) and isinstance(item.get("txid"), str) and TXID_HEX_PATTERN.fullmatch(item["txid"]):
                valid_items.append(item)
        return valid_items

    def get_transaction(self, txid: str) -> Dict[str, Any]:
        clean_txid = validate_txid(txid)
        data, _ = self._get(f"/tx/{clean_txid}", expect_json=True, cache_immutable=False)
        if not isinstance(data, dict) or str(data.get("txid", "")).lower() != clean_txid:
            raise UpstreamAPIError("Payload /tx/{txid} không hợp lệ hoặc sai txid.")
        if not isinstance(data.get("vin"), list) or not isinstance(data.get("vout"), list):
            raise UpstreamAPIError("Payload /tx/{txid} thiếu vin/vout.")
        return data

    def get_transaction_status(self, txid: str) -> Dict[str, Any]:
        clean_txid = validate_txid(txid)
        data, _ = self._get(f"/tx/{clean_txid}/status", expect_json=True, cache_immutable=False)
        if not isinstance(data, dict) or not isinstance(data.get("confirmed"), bool):
            raise UpstreamAPIError("Payload /tx/{txid}/status thiếu trường confirmed.")
        return data
