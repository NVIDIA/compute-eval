import contextlib
import json
import random
import re
import time
from abc import ABC, abstractmethod
from types import SimpleNamespace

import httpx
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError, OpenAI

RETRIABLE_STATUS_CODES = {429, 500, 502, 503, 504}

# Request settings a run can change (see CompletionConfig). These defaults are what every run used before they could be
# set.
DEFAULT_REQUEST_TIMEOUT = 900.0
DEFAULT_MAX_RETRIES = 10

# Provider wording for "the prompt does not fit this model's context window", compared case-insensitively against the
# error text. OpenAI: code context_length_exceeded, "maximum context length is N tokens". Anthropic: "prompt is too
# long: N tokens > M maximum", type request_too_large. Gateways and vLLM: "input is too long", "maximum input length".
_CONTEXT_LENGTH_SIGNATURES = (
    "context_length_exceeded",
    "maximum context length",
    "exceeds the context window",
    "exceeds the model's context",
    "context window of this model",
    "prompt is too long",
    "input is too long",
    "input too long",
    "reduce the length of the messages",
    "maximum input length",
    "request_too_large",
)
# Wording that names the requested output, as in a too-large max_tokens.
_OUTPUT_BUDGET_MARKERS = ("in the completion", "max_tokens", "max_completion_tokens", "max_new_tokens")
# Wording that says the input itself is too long, whatever else the error body echoes (such as the request's
# max_tokens).
_INPUT_TOO_LONG_SIGNATURES = ("prompt is too long", "input is too long", "input too long", "maximum input length")


class ContextLengthExceeded(Exception):
    """The provider says the prompt alone is longer than the model's context window: a failed sample, not a run error."""

    def __init__(self, detail: str, status_code: int | None = None):
        super().__init__(f"Prompt exceeds the model's context length: {detail}")
        self.detail = detail
        self.status_code = status_code


class ProviderRequestError(Exception):
    """A request to the model provider failed for good: timeout, connection error, retries used up, an HTTP error other
    than a context-window error, or a response that cannot be read.

    A failure that stopped the run before keeps its message. ``error_type`` is a short label: "timeout",
    "connection_error", "request_error", "retries_exhausted", "http_<status>", "bad_response", and with streaming
    "stream_error" or "incomplete_stream". ``status_code`` is the last HTTP status, when there was one, and ``detail`` what
    the provider said about it, with credentials removed.
    """

    def __init__(self, message: str, error_type: str, status_code: int | None = None, detail: str | None = None):
        super().__init__(message)
        self.error_type = error_type
        self.status_code = status_code
        self.detail = detail


_SECRET_PATTERNS = (
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]+"),
    re.compile(r"\b(?:sk|nvapi|key)-[A-Za-z0-9_-]{6,}"),
)


def redact_secrets(text: str, key: str | None = None) -> str:
    """Replace the run's API key ``key`` (when given) and anything in ``text`` that looks like a credential (a bearer
    token, an sk-, nvapi- or key- style key). Call it before any cut, so that no part of a key is left."""
    if key and len(key) >= 6:
        text = text.replace(key, "[redacted]")
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("[redacted]", text)
    return text


def _clean(text: str, limit: int, key: str | None) -> str:
    """``text`` on one line, with the run's key and other credentials removed first, then cut to ``limit``."""
    return redact_secrets(" ".join(text.split()), key)[:limit]


def provider_error_text(error: Exception, key: str | None = None) -> str:
    """What a provider said about an error, on one line, credentials (and the run's key ``key``) removed, at most 500
    characters: the response text as sent, else the parsed body, else the client's message."""
    text = ""
    with contextlib.suppress(Exception):
        text = str(error.response.text)  # type: ignore[attr-defined]
    if not text.strip():
        body = getattr(error, "body", None)
        text = json.dumps(body, default=str) if isinstance(body, dict | list) else str(body or "")
    if not text.strip():
        text = str(getattr(error, "message", "") or "")
    return _clean(text, 500, key)


def _prompt_and_window(lowered: str) -> tuple[int, int] | None:
    """The prompt's token count and the context window, when the provider's message gives both."""
    # OpenAI and vLLM: "maximum context length is W tokens" with "P in the messages", "your messages resulted in P
    # tokens" or "your request has P input tokens".
    window = re.search(r"maximum context length is (\d+)", lowered)
    prompt = (
        re.search(r"(\d+) in the messages", lowered)
        or re.search(r"your messages resulted in (\d+) tokens", lowered)
        or re.search(r"request has (\d+) input tokens", lowered)
    )
    if window and prompt:
        return int(prompt.group(1)), int(window.group(1))
    # Anthropic: "input length and `max_tokens` exceed context limit: P + O > W".
    anthropic = re.search(r"input length and \W?max_tokens\W? exceed context limit: (\d+) \+ \d+ > (\d+)", lowered)
    if anthropic:
        return int(anthropic.group(1)), int(anthropic.group(2))
    return None


def raise_for_context_length(error: Exception, status_code: int | None = None, key: str | None = None) -> None:
    """Raise ContextLengthExceeded when a provider error says the prompt is longer than the model's context window.

    HTTP 413 always counts. For a 400 or 422, the evidence is weighed in this order: a message that gives both the
    prompt's tokens and the window decides by the numbers (a prompt that fits means a too-large max_tokens, a run
    setting: the run stops and says to lower --max_tokens); then wording that says the input itself is too long; then
    other context-length wording. A message that mentions the requested output but does not say which part is too long
    stops the run with the provider's own text, rather than a guess. Any other error returns, keeping its usual
    handling. ``status_code``, when given, is used instead of the error's own status: an error event inside a stream
    comes after HTTP 200 and is judged as a 400. The provider's text in the error has credentials and the run's key
    ``key`` removed before it is cut to 500 characters.
    """
    status = getattr(error, "status_code", None) if status_code is None else status_code
    if status not in (400, 413, 422):
        return
    parts = [str(getattr(error, "message", "") or "")]
    body = getattr(error, "body", None)
    if body:
        parts.append(json.dumps(body, default=str) if isinstance(body, dict | list) else str(body))
    with contextlib.suppress(Exception):
        parts.append(str(error.response.text))  # type: ignore[attr-defined]
    text = " ".join(part for part in parts if part)
    lowered = text.lower()
    detail = _clean(text, 500, key) or f"HTTP {status}"
    if status == 413:
        raise ContextLengthExceeded(detail, status) from None
    counts = _prompt_and_window(lowered)
    if counts:
        prompt, window = counts
        if prompt >= window:
            raise ContextLengthExceeded(detail, status) from None
        raise Exception(
            "The prompt fits the model's context, but prompt plus the requested output does not. "
            f"Lower --max_tokens. Provider said: {detail}"
        ) from None
    if any(signature in lowered for signature in _INPUT_TOO_LONG_SIGNATURES):
        raise ContextLengthExceeded(detail, status) from None
    if any(signature in lowered for signature in _CONTEXT_LENGTH_SIGNATURES):
        if any(marker in lowered for marker in _OUTPUT_BUDGET_MARKERS):
            raise Exception(
                "The provider says the request does not fit the model's context, without saying whether the prompt "
                f"or the requested output is too long. Provider said: {detail}"
            ) from None
        raise ContextLengthExceeded(detail, status) from None


# What the client library raises as is when it cannot decode the provider's response: a body that is not JSON (empty,
# cut off, or an error page sent as JSON), a stream line that is not JSON, or bytes that are not UTF-8.
_UNREADABLE_RESPONSE_ERRORS = (json.JSONDecodeError, UnicodeDecodeError)


def _is_provider_failure(error: Exception) -> bool:
    """An error of the client library about the request, of the network (httpx request errors, also a body that cannot
    be decompressed), or of decoding the provider's response. Anything else, such as a TypeError from a bad argument, is
    a local problem: it is raised unchanged and never recorded as a provider error."""
    return isinstance(error, (APIError, httpx.RequestError, *_UNREADABLE_RESPONSE_ERRORS))


def _transport_error_type(error: Exception) -> str:
    if isinstance(error, APITimeoutError | httpx.TimeoutException):
        return "timeout"
    if isinstance(error, APIConnectionError | httpx.TransportError):
        return "connection_error"
    if isinstance(error, _UNREADABLE_RESPONSE_ERRORS):
        return "bad_response"
    return "request_error"


def retry_with_exponential_backoff(
    function,
    initial_delay: float = 1,
    exponential_base: float = 2,
    jitter: bool = True,
    max_retries: int = DEFAULT_MAX_RETRIES,
):
    """Retry retriable API failures with exponential backoff.

    The wrapped function also takes three keyword arguments that are not passed on: ``max_retries`` (this call's retry
    limit; None keeps the one above), ``call_stats`` (a dict whose ``retries`` entry counts the retries made) and
    ``api_key`` (the run's key, removed from the provider's text before it is cut). A request that fails for good
    raises ProviderRequestError, with the same message as before it had a label, except that credentials in the
    provider's text are replaced by "[redacted]". An error that is not a provider or network failure is raised unchanged.
    """

    def wrapper(*args, **kwargs):
        limit = kwargs.pop("max_retries", None)
        limit = max_retries if limit is None else limit
        call_stats = kwargs.pop("call_stats", None)
        key = kwargs.pop("api_key", None)
        num_retries = 0
        delay = initial_delay
        while True:
            try:
                return function(*args, **kwargs)
            except (ProviderRequestError, ContextLengthExceeded):
                raise  # from the stream reader: already labelled, or a too-long prompt
            except Exception as error:
                if not _is_provider_failure(error):
                    raise
                if not isinstance(error, APIStatusError):
                    raise ProviderRequestError(
                        "An error occurred when accessing the model API. Check your endpoint and payload: "
                        + redact_secrets(str(error), key),
                        _transport_error_type(error),
                    ) from None

                status_code = error.status_code
                raise_for_context_length(error, key=key)
                if status_code in RETRIABLE_STATUS_CODES:
                    num_retries += 1
                    if num_retries > limit:
                        raise ProviderRequestError(
                            f"Maximum number of retries ({limit}) exceeded",
                            "retries_exhausted",
                            status_code,
                            provider_error_text(error, key),
                        ) from None
                    if call_stats is not None:
                        call_stats["retries"] = num_retries
                    delay *= exponential_base * (1 + jitter * random.random())
                    print(f"Model API returned {status_code}; retrying after {delay:.2f} seconds")
                    time.sleep(delay)
                    continue
                label, detail = f"http_{status_code}", provider_error_text(error, key)
                if status_code == 400:
                    raise ProviderRequestError(
                        "Invalid request was made. Check the headers and payload", label, status_code, detail
                    ) from None
                if status_code == 401:
                    raise ProviderRequestError(
                        "Unauthorized HTTP request. Check your headers and API key", label, status_code, detail
                    ) from None
                if status_code == 403:
                    raise ProviderRequestError(
                        "You are forbidden from accessing this resource", label, status_code, detail
                    ) from None
                raise ProviderRequestError(
                    f"Model API returned status {status_code}: {redact_secrets(str(error), key)}",
                    label,
                    status_code,
                    detail,
                ) from None

    return wrapper


def normalize_finish_reason(reason: object) -> str | None:
    """Map a provider stop reason to OpenAI wording: Anthropic's "max_tokens" is "length"."""
    if reason is None:
        return None
    text = str(getattr(reason, "value", reason))
    return "length" if text == "max_tokens" else text


def usage_dict(usage: object) -> dict | None:
    """Token usage exactly as the provider returned it (only the fields it sent), or None."""
    if usage is None:
        return None
    if isinstance(usage, dict):
        return usage
    dump = getattr(usage, "model_dump", None)
    dumped = dump(mode="json", exclude_unset=True) if callable(dump) else None
    return dumped if isinstance(dumped, dict) else None


def _read_stream(stream, key: str | None = None):
    """Yield the chunks of a stream. A failure while reading is labelled: a read timeout "timeout", a dropped connection
    "connection_error", an error event from the provider or a chunk the client cannot decode "stream_error". An error
    event that says the prompt is longer than the context window is a too-long prompt, as without stream. Any other
    error is raised unchanged. The run's key ``key`` is removed from the provider's text before it is cut."""
    try:
        yield from stream
    except (APITimeoutError, APIConnectionError, ProviderRequestError):
        raise  # the retry layer labels these
    except (APIError, httpx.RequestError, *_UNREADABLE_RESPONSE_ERRORS) as error:
        if isinstance(error, httpx.TimeoutException):
            error_type = "timeout"
        elif isinstance(error, httpx.TransportError):
            error_type = "connection_error"
        else:
            if isinstance(error, APIError):
                raise_for_context_length(error, status_code=400, key=key)
            error_type = "stream_error"
        text = _clean(str(error), 300, key)
        raise ProviderRequestError(
            f"The response stream failed part way ({type(error).__name__}): {text}", error_type
        ) from None


# Finish reasons that say the provider stopped the answer because of a failure on its side.
_FAILED_FINISH_REASONS = frozenset({"error", "abort"})


def _require_finished(finish_reason: object) -> None:
    """A stream that ends with no finish reason was cut off (a dropped connection, a gateway idle timeout). One that ends
    with the finish reason "error" or "abort" was stopped by a failure on the provider's side."""
    if finish_reason is None:
        raise ProviderRequestError(
            "The response stream ended before the model finished (no finish reason was sent); the answer is "
            "incomplete and was not used.",
            "incomplete_stream",
        )
    reason = normalize_finish_reason(finish_reason)
    if reason in _FAILED_FINISH_REASONS:
        raise ProviderRequestError(
            f"The response stream ended with the finish reason {reason!r}: the provider stopped the answer because of "
            "a failure; the answer is incomplete and was not used.",
            "incomplete_stream",
        )


def _collect_stream(stream, *, chat: bool, key: str | None = None) -> SimpleNamespace:
    """Read a chat or raw-completions stream to the end and return it shaped like a non-streaming response."""
    parts: list[str] = []
    finish_reason = None
    usage = None
    for chunk in _read_stream(stream, key):
        if (chunk_usage := getattr(chunk, "usage", None)) is not None:
            usage = chunk_usage
        for choice in getattr(chunk, "choices", None) or ():
            if getattr(choice, "index", 0) not in (0, None):
                continue
            text = getattr(getattr(choice, "delta", None), "content", None) if chat else getattr(choice, "text", None)
            if text is not None:
                parts.append(text)
            if getattr(choice, "finish_reason", None) is not None:
                finish_reason = choice.finish_reason
    _require_finished(finish_reason)
    if chat:
        message = SimpleNamespace(content="".join(parts) if parts else None)
        choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    else:
        choice = SimpleNamespace(text="".join(parts), finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage)


def _create(endpoint, kwargs: dict, *, chat: bool, key: str | None = None):
    """Call ``endpoint.create``. With ``stream``, ask for token usage in the last chunk and assemble the stream. When the
    provider rejects the request with HTTP 400 or 422 and names stream_options, send it again without that field; the
    answer then reports no usage. ``key``, the run's key, is removed from the provider's text before it is cut."""
    if not kwargs.get("stream"):
        return endpoint.create(**kwargs)
    try:
        stream = endpoint.create(**kwargs, stream_options={"include_usage": True})
    except APIStatusError as error:
        if error.status_code not in (400, 422) or "stream_options" not in provider_error_text(error).lower():
            raise
        stream = endpoint.create(**kwargs)
    return _collect_stream(stream, chat=chat, key=key)


class ModelInterface(ABC):
    # Why the last generate_response / generate_text_completion call on this instance stopped ("stop", "length", ...),
    # or None when unknown. The generator uses one instance per request. A subclass may leave it unset.
    last_finish_reason: str | None = None
    # Token usage of the last call as the provider returned it, and how many backoff retries it took. Recorded with each
    # answer by record_metadata; a subclass may leave them unset.
    last_usage: dict | None = None
    last_retries: int = 0

    @property
    @abstractmethod
    def api_key(self) -> str:
        pass

    @property
    @abstractmethod
    def base_url(self) -> str:
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        pass

    def _client(self, request_timeout: float, client_max_retries: int | None) -> OpenAI:
        # The OpenAI library retries a failed call by itself (twice by default: timeouts, connection errors, 429, 5xx)
        # before the backoff above sees the error. client_max_retries overrides that; None keeps the library default.
        options = {} if client_max_retries is None else {"max_retries": client_max_retries}
        return OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=request_timeout, **options)

    @retry_with_exponential_backoff
    def call_chat_completions_endpoint(
        self, request_timeout: float = DEFAULT_REQUEST_TIMEOUT, client_max_retries: int | None = None, **kwargs
    ):
        client = self._client(request_timeout, client_max_retries)
        return _create(client.chat.completions, kwargs, chat=True, key=getattr(client, "api_key", None))

    @retry_with_exponential_backoff
    def call_completions_endpoint(
        self, request_timeout: float = DEFAULT_REQUEST_TIMEOUT, client_max_retries: int | None = None, **kwargs
    ):
        client = self._client(request_timeout, client_max_retries)
        return _create(client.completions, kwargs, chat=False, key=getattr(client, "api_key", None))

    def _call_endpoint(self, endpoint, request: dict, request_options: dict):
        """Call a retried endpoint with this run's request settings (they are not sent to the provider). Sets
        last_retries to the backoff retries made, also when the request fails for good."""
        self.last_usage, self.last_retries = None, 0
        call_stats = {"retries": 0}
        settings: dict = {"call_stats": call_stats}
        with contextlib.suppress(Exception):  # without a key, the request itself fails as before
            settings["api_key"] = self.api_key  # removed from the provider's text before it is cut
        for name in ("request_timeout", "max_retries", "client_max_retries"):
            if (value := request_options.get(name)) is not None:
                settings[name] = value
        try:
            return endpoint(**request, **settings)
        finally:
            self.last_retries = call_stats["retries"]

    def _finish_call(self, response) -> None:
        self.last_usage = usage_dict(getattr(response, "usage", None))
        self.last_finish_reason = normalize_finish_reason(getattr(response.choices[0], "finish_reason", None))

    def request_settings(self, request_options: dict) -> dict:
        """How this model makes a request with ``request_options``, as recorded in generation_info. stream goes into the
        request; the other settings are client settings, never sent."""
        settings = {
            "stream": bool(request_options.get("stream")),
            "request_timeout": request_options.get("request_timeout"),
            "max_retries": request_options.get("max_retries"),
        }
        if request_options.get("client_max_retries") is not None:
            settings["client_max_retries"] = request_options["client_max_retries"]
        return settings

    @staticmethod
    def _add_sampling_parameters(request: dict, request_options: dict) -> None:
        for parameter in ("temperature", "top_p", "max_tokens"):
            if (value := request_options.get(parameter)) is not None:
                request[parameter] = value
        # An empty list of stop strings leaves the field out of the request: some providers reject it ("This model
        # doesn't support the stopSequences field").
        if stop := request_options.get("stop"):
            request["stop"] = stop

    def generate_response(self, system_prompt, prompt, request_options):
        messages = []
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        request = {"model": self.model_name, "messages": messages, "stream": bool(request_options.get("stream"))}
        if request_options.get("thinking", False):
            request["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True, "thinking": True}}
        if (reasoning := request_options.get("reasoning")) is not None:
            request["reasoning_effort"] = reasoning
        self._add_sampling_parameters(request, request_options)

        response = self._call_endpoint(self.call_chat_completions_endpoint, request, request_options)
        try:
            self._finish_call(response)
            return response.choices[0].message.content
        except Exception:
            raise ProviderRequestError("There was an error when accessing the completion", "bad_response") from None

    def generate_text_completion(self, prompt, request_options):
        request = {"model": self.model_name, "prompt": prompt, "stream": bool(request_options.get("stream"))}
        self._add_sampling_parameters(request, request_options)

        response = self._call_endpoint(self.call_completions_endpoint, request, request_options)
        try:
            self._finish_call(response)
            return response.choices[0].text
        except Exception:
            raise ProviderRequestError(
                "There was an error when accessing the text completion", "bad_response"
            ) from None
