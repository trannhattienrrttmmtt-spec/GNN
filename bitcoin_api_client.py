from __future__ import annotations

import re
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

import requests


ALLOWED_API_PROVIDERS: Dict[str, str] = {
    "mempool.space": "https://mempool.space/api",
    "blockstream.info": "https://blockstream.info/api",
}

DEFAULT_PROVIDER_ORDER: Tuple[str, ...] = (
    "https://mempool.space/api",
    "https://blockstream.info/api",
)

TXID_HEX_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")
COINBASE_ZERO_TXID = "0" * 64

MAX_ALLOWED_DEPTH = 2
MAX_ALLOWED_NODES = 30
MAX_ALLOWED_API_REQUESTS = 60


class BitcoinAPIError(Exception):
    """Base exception for Bitcoin Mainnet API errors."""


class InvalidTxidError(BitcoinAPIError, ValueError):
    """Raised when a TXID is not a valid 64-character hexadecimal Bitcoin hash."""


class TransactionNotFoundError(BitcoinAPIError):
    """Raised when the Bitcoin transaction hash is not found on Mainnet (HTTP 404)."""


class RateLimitExceededError(BitcoinAPIError):
    """Raised when API rate limits (HTTP 429 or local budget) prevent completion."""


class UpstreamAPIError(BitcoinAPIError):
    """Raised on upstream HTTP 5xx, network timeout, connection error, or malformed payload."""


def validate_txid(txid: Any) -> str:
    """Validate that txid is strictly a 64-character hexadecimal string.

    Rejects integers (such as Elliptic dataset internal IDs), URLs, paths,
    and any string that is not 64 hex characters. Returns lowercase hex.
    """
    if isinstance(txid, bool) or isinstance(txid, int):
        raise InvalidTxidError(
            "TXID không hợp lệ: Không chấp nhận số nguyên nội bộ (ví dụ ID của bộ dữ liệu Elliptic). "
            "Vui lòng nhập chuỗi Bitcoin TXID gồm đúng 64 ký tự thập lục phân (0-9, a-f)."
        )
    if not isinstance(txid, str):
        raise InvalidTxidError("TXID phải là chuỗi ký tự gồm đúng 64 ký tự hex.")

    cleaned = txid.strip()
    if not cleaned:
        raise InvalidTxidError("Vui lòng nhập Bitcoin Transaction Hash (TXID).")

    if "://" in cleaned or "/" in cleaned or "?" in cleaned or "#" in cleaned:
        raise InvalidTxidError(
            "Không cho phép nhập URL hoặc đường dẫn. Chỉ chấp nhận mã băm TXID 64 ký tự hex."
        )

    if cleaned.isdigit() and len(cleaned) != 64:
        raise InvalidTxidError(
            "Giá trị '{}' trông giống mã số nội bộ của Elliptic Dataset, không phải Bitcoin Mainnet TXID "
            "(cần đúng 64 ký tự hex).".format(cleaned[:24])
        )

    if not TXID_HEX_PATTERN.fullmatch(cleaned):
        raise InvalidTxidError(
            "Bitcoin TXID không hợp lệ (độ dài hiện tại: {} ký tự). "
            "TXID chuẩn trên Bitcoin Mainnet phải gồm chính xác 64 ký tự thập lục phân (0-9, a-f).".format(
                len(cleaned)
            )
        )

    normalized = cleaned.lower()
    if normalized == COINBASE_ZERO_TXID:
        raise InvalidTxidError("TXID toàn số 0 là giá trị tham chiếu rỗng của coinbase, không phải giao dịch thực.")
    return normalized


def _validate_allowlisted_providers(providers: Tuple[str, ...]) -> Tuple[str, ...]:
    if not providers:
        raise ValueError("Phải cấu hình ít nhất một API provider trong allowlist.")
    allowed_urls = set(ALLOWED_API_PROVIDERS.values())
    validated: List[str] = []
    for base_url in providers:
        if not isinstance(base_url, str):
            raise ValueError("API base URL phải là chuỗi hợp lệ.")
        normalized = base_url.rstrip("/")
        parsed = urlparse(normalized)
        if parsed.scheme != "https":
            raise ValueError("Chỉ cho phép kết nối qua giao thức HTTPS.")
        if normalized not in allowed_urls:
            raise ValueError(
                "API base URL '{}' không nằm trong danh sách cho phép cố định (allowlist).".format(normalized)
            )
        validated.append(normalized)
    return tuple(validated)


class BitcoinAPIClient:
    """Secure, bounded HTTP client for Bitcoin Mainnet transaction data via Esplora APIs.

    Primary provider: https://mempool.space/api
    Optional fallback: https://blockstream.info/api
    """

    def __init__(
        self,
        providers: Tuple[str, ...] = DEFAULT_PROVIDER_ORDER,
        timeout_seconds: float = 8.0,
        max_retries: int = 2,
        backoff_base_seconds: float = 0.35,
        min_request_interval_seconds: float = 0.12,
        confirmed_cache_ttl_seconds: float = 3600.0,
        unconfirmed_cache_ttl_seconds: float = 45.0,
        max_cache_entries: int = 512,
        session: Optional[requests.Session] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.providers = _validate_allowlisted_providers(tuple(providers))
        self.timeout_seconds = max(1.0, min(float(timeout_seconds), 30.0))
        self.max_retries = max(0, min(int(max_retries), 4))
        self.backoff_base_seconds = max(0.0, min(float(backoff_base_seconds), 5.0))
        self.min_request_interval_seconds = max(0.0, min(float(min_request_interval_seconds), 5.0))
        self.confirmed_cache_ttl_seconds = max(0.0, float(confirmed_cache_ttl_seconds))
        self.unconfirmed_cache_ttl_seconds = max(0.0, float(unconfirmed_cache_ttl_seconds))
        self.max_cache_entries = max(16, int(max_cache_entries))

        self._session = session if session is not None else requests.Session()
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._last_request_ts: Optional[float] = None
        self._cache: Dict[Tuple[str, str], Tuple[float, Any, str]] = {}
        self.last_provider_used: Optional[str] = None
        self.total_http_requests: int = 0

    def clear_cache(self) -> None:
        self._cache.clear()

    def _get_cached(self, endpoint_kind: str, txid: str) -> Optional[Tuple[Any, str]]:
        key = (endpoint_kind, txid)
        entry = self._cache.get(key)
        if entry is None:
            return None
        expires_at, payload, provider = entry
        if self._clock() >= expires_at:
            self._cache.pop(key, None)
            return None
        return payload, provider

    def _set_cached(self, endpoint_kind: str, txid: str, payload: Any, confirmed: bool, provider: str) -> None:
        ttl = self.confirmed_cache_ttl_seconds if confirmed else self.unconfirmed_cache_ttl_seconds
        if ttl <= 0:
            return
        if len(self._cache) >= self.max_cache_entries:
            oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k][0])
            self._cache.pop(oldest_key, None)
        self._cache[(endpoint_kind, txid)] = (self._clock() + ttl, payload, provider)

    def _apply_rate_limit(self) -> None:
        if self._last_request_ts is not None and self.min_request_interval_seconds > 0:
            elapsed = self._clock() - self._last_request_ts
            remaining = self.min_request_interval_seconds - elapsed
            if remaining > 0:
                self._sleep(remaining)
        self._last_request_ts = self._clock()

    def _request_json(
        self,
        path_suffix: str,
        validator: Callable[[Any], None],
        request_budget: Optional[List[int]] = None,
    ) -> Tuple[Any, str]:
        """Perform bounded GET request across allowlisted providers with retry & fallback."""
        provider_errors: List[str] = []
        saw_rate_limit = False

        for provider_base in self.providers:
            url = "{}{}".format(provider_base, path_suffix)
            provider_name = urlparse(provider_base).netloc

            for attempt in range(self.max_retries + 1):
                if request_budget is not None:
                    if request_budget[0] <= 0:
                        raise RateLimitExceededError(
                            "Đã chạm giới hạn số lượng truy vấn API tối đa cho một lần tra cứu."
                        )
                    request_budget[0] -= 1

                self._apply_rate_limit()
                self.total_http_requests += 1

                try:
                    response = self._session.get(
                        url,
                        timeout=self.timeout_seconds,
                        headers={"Accept": "application/json", "User-Agent": "EllipticGNN-BitcoinExplorer/1.0"},
                    )
                except requests.Timeout:
                    err_msg = "{}: Quá thời gian chờ phản hồi (Timeout)".format(provider_name)
                    if attempt < self.max_retries:
                        self._sleep(self.backoff_base_seconds * (2 ** attempt))
                        continue
                    provider_errors.append(err_msg)
                    break
                except requests.RequestException:
                    err_msg = "{}: Lỗi kết nối mạng tới máy chủ API".format(provider_name)
                    if attempt < self.max_retries:
                        self._sleep(self.backoff_base_seconds * (2 ** attempt))
                        continue
                    provider_errors.append(err_msg)
                    break

                status_code = int(response.status_code)

                if status_code == 404:
                    raise TransactionNotFoundError(
                        "Không tìm thấy giao dịch trên mạng Bitcoin Mainnet (HTTP 404 từ {}).".format(provider_name)
                    )

                if status_code == 429:
                    saw_rate_limit = True
                    err_msg = "{}: Vượt giới hạn tần suất gọi API (HTTP 429)".format(provider_name)
                    if attempt < self.max_retries:
                        self._sleep(self.backoff_base_seconds * (2 ** (attempt + 1)))
                        continue
                    provider_errors.append(err_msg)
                    break

                if 500 <= status_code < 600:
                    err_msg = "{}: Máy chủ API gặp sự cố tạm thời (HTTP {})".format(provider_name, status_code)
                    if attempt < self.max_retries:
                        self._sleep(self.backoff_base_seconds * (2 ** attempt))
                        continue
                    provider_errors.append(err_msg)
                    break

                if status_code != 200:
                    provider_errors.append("{}: Phản hồi HTTP không mong đợi ({})".format(provider_name, status_code))
                    break

                try:
                    payload = response.json()
                except ValueError:
                    provider_errors.append("{}: Dữ liệu trả về không phải JSON hợp lệ".format(provider_name))
                    break

                try:
                    validator(payload)
                except ValueError as exc:
                    provider_errors.append("{}: Cấu trúc dữ liệu API không hợp lệ ({})".format(provider_name, exc))
                    break

                self.last_provider_used = provider_name
                return payload, provider_name

        joined = "; ".join(provider_errors) if provider_errors else "Không có phản hồi hợp lệ từ API."
        if saw_rate_limit and len(provider_errors) == len(self.providers):
            raise RateLimitExceededError(
                "Tất cả nhà cung cấp API đều từ chối do giới hạn tốc độ (HTTP 429) hoặc không khả dụng: {}".format(joined)
            )
        raise UpstreamAPIError(
            "Không thể tải dữ liệu từ các nhà cung cấp Bitcoin API ({}).".format(joined)
        )

    @staticmethod
    def _validate_tx_payload(expected_txid: str, payload: Any) -> None:
        if not isinstance(payload, dict):
            raise ValueError("Transaction payload phải là JSON object.")
        returned_txid = payload.get("txid")
        if not isinstance(returned_txid, str) or returned_txid.lower() != expected_txid:
            raise ValueError("Trường txid trong phản hồi không khớp với TXID yêu cầu.")
        if not isinstance(payload.get("vin"), list) or not isinstance(payload.get("vout"), list):
            raise ValueError("Thiếu danh sách vin hoặc vout hợp lệ.")
        status = payload.get("status")
        if status is not None and not isinstance(status, dict):
            raise ValueError("Trường status không hợp lệ.")

    @staticmethod
    def _validate_status_payload(payload: Any) -> None:
        if not isinstance(payload, dict) or not isinstance(payload.get("confirmed"), bool):
            raise ValueError("Status payload phải chứa trường boolean 'confirmed'.")

    @staticmethod
    def _validate_outspends_payload(payload: Any) -> None:
        if not isinstance(payload, list):
            raise ValueError("Outspends payload phải là JSON array.")
        for item in payload:
            if not isinstance(item, dict) or not isinstance(item.get("spent"), bool):
                raise ValueError("Mỗi phần tử outspend phải chứa trường boolean 'spent'.")

    def get_transaction(self, txid: str, _budget: Optional[List[int]] = None) -> Dict[str, Any]:
        """Fetch raw transaction JSON from GET /tx/{txid}."""
        clean_txid = validate_txid(txid)
        cached = self._get_cached("tx", clean_txid)
        if cached is not None:
            self.last_provider_used = cached[1]
            return cached[0]

        payload, provider = self._request_json(
            "/tx/{}".format(clean_txid),
            lambda data: self._validate_tx_payload(clean_txid, data),
            request_budget=_budget,
        )
        confirmed = bool((payload.get("status") or {}).get("confirmed", False))
        self._set_cached("tx", clean_txid, payload, confirmed=confirmed, provider=provider)
        return payload

    def get_transaction_status(self, txid: str, _budget: Optional[List[int]] = None) -> Dict[str, Any]:
        """Fetch confirmation status JSON from GET /tx/{txid}/status."""
        clean_txid = validate_txid(txid)
        cached = self._get_cached("status", clean_txid)
        if cached is not None:
            self.last_provider_used = cached[1]
            return cached[0]

        payload, provider = self._request_json(
            "/tx/{}/status".format(clean_txid),
            self._validate_status_payload,
            request_budget=_budget,
        )
        confirmed = bool(payload.get("confirmed", False))
        self._set_cached("status", clean_txid, payload, confirmed=confirmed, provider=provider)
        return payload

    def get_transaction_outspends(self, txid: str, _budget: Optional[List[int]] = None) -> List[Dict[str, Any]]:
        """Fetch output spend statuses from GET /tx/{txid}/outspends."""
        clean_txid = validate_txid(txid)
        cached = self._get_cached("outspends", clean_txid)
        if cached is not None:
            self.last_provider_used = cached[1]
            return cached[0]

        payload, provider = self._request_json(
            "/tx/{}/outspends".format(clean_txid),
            self._validate_outspends_payload,
            request_budget=_budget,
        )
        all_spent = len(payload) > 0 and all(bool(item.get("spent")) for item in payload)
        self._set_cached("outspends", clean_txid, payload, confirmed=all_spent, provider=provider)
        return payload

    def get_related_transactions(
        self,
        txid: str,
        max_depth: int = 1,
        max_nodes: int = 20,
        max_api_requests: int = 40,
    ) -> Dict[str, Any]:
        """Fetch bounded UTXO-linked neighborhood around txid without address clustering.

        Only follows direct UTXO evidence:
        - Upstream: vin[].txid (excluding coinbase inputs)
        - Downstream: outspends[].txid where spent == True
        """
        center_txid = validate_txid(txid)
        bounded_depth = max(1, min(int(max_depth), MAX_ALLOWED_DEPTH))
        bounded_nodes = max(1, min(int(max_nodes), MAX_ALLOWED_NODES))
        bounded_requests = max(2, min(int(max_api_requests), MAX_ALLOWED_API_REQUESTS))

        budget = [bounded_requests]
        requests_before = self.total_http_requests

        transactions: Dict[str, Dict[str, Any]] = {}
        outspends_by_txid: Dict[str, List[Dict[str, Any]]] = {}
        hop_distances: Dict[str, int] = {center_txid: 0}
        discovered_nodes: Set[str] = {center_txid}
        truncation_reasons: Set[str] = set()
        providers_seen: List[str] = []

        # Always fetch the center transaction and its status + outspends first
        center_tx = self.get_transaction(center_txid, _budget=budget)
        transactions[center_txid] = center_tx
        if self.last_provider_used and self.last_provider_used not in providers_seen:
            providers_seen.append(self.last_provider_used)

        try:
            center_status = self.get_transaction_status(center_txid, _budget=budget)
            center_tx["status"] = center_status
        except BitcoinAPIError:
            truncation_reasons.add("status_endpoint_partial")

        try:
            center_outspends = self.get_transaction_outspends(center_txid, _budget=budget)
            outspends_by_txid[center_txid] = center_outspends
        except BitcoinAPIError:
            truncation_reasons.add("outspends_unavailable")

        current_frontier: List[str] = [center_txid]

        for depth in range(1, bounded_depth + 1):
            next_candidates: List[str] = []

            for parent_txid in current_frontier:
                parent_tx = transactions.get(parent_txid)
                if parent_tx is None:
                    continue

                # 1. Upstream UTXO parents from vin references
                for vin_item in parent_tx.get("vin", []):
                    if not isinstance(vin_item, dict) or bool(vin_item.get("is_coinbase")):
                        continue
                    prev_id = vin_item.get("txid")
                    if isinstance(prev_id, str) and TXID_HEX_PATTERN.fullmatch(prev_id):
                        prev_norm = prev_id.lower()
                        if prev_norm != COINBASE_ZERO_TXID and prev_norm not in discovered_nodes:
                            if len(discovered_nodes) < bounded_nodes:
                                discovered_nodes.add(prev_norm)
                                hop_distances[prev_norm] = depth
                                next_candidates.append(prev_norm)
                            else:
                                truncation_reasons.add("max_nodes_reached")

                # 2. Downstream UTXO spenders from outspends
                parent_outspends = outspends_by_txid.get(parent_txid)
                if parent_outspends is None and depth <= bounded_depth and parent_txid != center_txid:
                    if budget[0] > 0:
                        try:
                            parent_outspends = self.get_transaction_outspends(parent_txid, _budget=budget)
                            outspends_by_txid[parent_txid] = parent_outspends
                            if self.last_provider_used and self.last_provider_used not in providers_seen:
                                providers_seen.append(self.last_provider_used)
                        except BitcoinAPIError:
                            truncation_reasons.add("neighbor_outspends_partial")
                    else:
                        truncation_reasons.add("max_api_requests_reached")

                if parent_outspends:
                    for spend_item in parent_outspends:
                        if not isinstance(spend_item, dict) or not bool(spend_item.get("spent")):
                            continue
                        spend_id = spend_item.get("txid")
                        if isinstance(spend_id, str) and TXID_HEX_PATTERN.fullmatch(spend_id):
                            spend_norm = spend_id.lower()
                            if spend_norm not in discovered_nodes:
                                if len(discovered_nodes) < bounded_nodes:
                                    discovered_nodes.add(spend_norm)
                                    hop_distances[spend_norm] = depth
                                    next_candidates.append(spend_norm)
                                else:
                                    truncation_reasons.add("max_nodes_reached")

            # Fetch transaction details for newly discovered neighbors within request budget
            fetched_frontier: List[str] = []
            for candidate_txid in next_candidates:
                if candidate_txid in transactions:
                    fetched_frontier.append(candidate_txid)
                    continue
                if budget[0] <= 0:
                    truncation_reasons.add("max_api_requests_reached")
                    continue
                try:
                    neighbor_tx = self.get_transaction(candidate_txid, _budget=budget)
                    transactions[candidate_txid] = neighbor_tx
                    if self.last_provider_used and self.last_provider_used not in providers_seen:
                        providers_seen.append(self.last_provider_used)
                    fetched_frontier.append(candidate_txid)

                    # Only fetch neighbor outspends if we will expand further in the next depth
                    if depth < bounded_depth:
                        if budget[0] > 0:
                            try:
                                n_out = self.get_transaction_outspends(candidate_txid, _budget=budget)
                                outspends_by_txid[candidate_txid] = n_out
                            except BitcoinAPIError:
                                truncation_reasons.add("neighbor_outspends_partial")
                        else:
                            truncation_reasons.add("max_api_requests_reached")
                except BitcoinAPIError:
                    truncation_reasons.add("neighbor_fetch_partial")

            # Check if frontier nodes at the final allowed depth have further unexpanded UTXO links
            if depth == bounded_depth and fetched_frontier:
                for leaf_txid in fetched_frontier:
                    leaf_tx = transactions.get(leaf_txid, {})
                    for vin_item in leaf_tx.get("vin", []):
                        if isinstance(vin_item, dict) and not bool(vin_item.get("is_coinbase")):
                            p_id = str(vin_item.get("txid", "")).lower()
                            if TXID_HEX_PATTERN.fullmatch(p_id) and p_id != COINBASE_ZERO_TXID and p_id not in discovered_nodes:
                                truncation_reasons.add("max_depth_reached")
                                break

            current_frontier = fetched_frontier
            if not current_frontier:
                break

        api_requests_made = self.total_http_requests - requests_before
        return {
            "center_txid": center_txid,
            "transactions": transactions,
            "outspends": outspends_by_txid,
            "discovered_txids": sorted(discovered_nodes, key=lambda t: (hop_distances.get(t, 99), t)),
            "hop_distances": hop_distances,
            "max_depth": bounded_depth,
            "max_nodes": bounded_nodes,
            "max_api_requests": bounded_requests,
            "api_requests_made": api_requests_made,
            "provider_used": providers_seen[0] if providers_seen else (self.last_provider_used or "mempool.space"),
            "providers_used": providers_seen,
            "is_incomplete": len(truncation_reasons) > 0,
            "truncation_reasons": sorted(truncation_reasons),
        }


_DEFAULT_CLIENT: Optional[BitcoinAPIClient] = None


def get_default_client() -> BitcoinAPIClient:
    global _DEFAULT_CLIENT
    if _DEFAULT_CLIENT is None:
        _DEFAULT_CLIENT = BitcoinAPIClient()
    return _DEFAULT_CLIENT


def get_transaction(txid: str) -> Dict[str, Any]:
    return get_default_client().get_transaction(txid)


def get_transaction_status(txid: str) -> Dict[str, Any]:
    return get_default_client().get_transaction_status(txid)


def get_transaction_outspends(txid: str) -> List[Dict[str, Any]]:
    return get_default_client().get_transaction_outspends(txid)


def get_related_transactions(
    txid: str,
    max_depth: int = 1,
    max_nodes: int = 20,
    max_api_requests: int = 40,
) -> Dict[str, Any]:
    return get_default_client().get_related_transactions(
        txid,
        max_depth=max_depth,
        max_nodes=max_nodes,
        max_api_requests=max_api_requests,
    )
