"""
yt-dlp options and the proxy-aware extract/retry loop, shared by the audio downloader
(yt-dlp-aduio-processor-v1.py, run as a subprocess) and the in-process captions path
(captions.py). Both must reach YouTube the same way: same player clients, same proxy
pinning, same cookie fallback, same 403/429/bot-check retry.
"""
import contextlib
import logging
import os
import random
import re
import shutil
import sys
import threading
import time
import urllib.parse

import yt_dlp

from proxy_chain import (DEFAULT_CAPACITY_POLL_SECONDS, DEFAULT_CAPACITY_WAIT_SECONDS, ProxyCapacityError,
                         ProxyChain, redact)

_slot_logger = logging.getLogger('ytdlp_opts')


def parse_ytdlp_concurrency(value, default=2):
    """YTDLP_CONCURRENCY (TRANSCRIPTOR_MEMORY R3/R3a): yt-dlp runs at once in this process. Any yt-dlp extraction can
    solve the JS challenge with a deno process, so this bounds the solvers, whatever MAX_MESSAGES is."""
    try:
        n = int(str(value).strip())
    except (TypeError, ValueError):
        return default, f"YTDLP_CONCURRENCY={value!r} is not a whole number; using {default}"
    if n < 1:
        return default, f"YTDLP_CONCURRENCY={n} is below 1; using {default}"
    return n, None


YTDLP_CONCURRENCY, YTDLP_CONCURRENCY_WARNING = parse_ytdlp_concurrency(os.environ.get('YTDLP_CONCURRENCY', '2'))
YTDLP_SLOT_WAIT_LOG_SECONDS = 60
_ytdlp_slots = threading.BoundedSemaphore(YTDLP_CONCURRENCY)


@contextlib.contextmanager
def ytdlp_slot(stage, url):
    """Hold one of YTDLP_CONCURRENCY slots around one yt-dlp run (probe, captions or download); one INFO line when the
    wait passes YTDLP_SLOT_WAIT_LOG_SECONDS."""
    waited_from = time.monotonic()
    if not _ytdlp_slots.acquire(timeout=YTDLP_SLOT_WAIT_LOG_SECONDS):
        _slot_logger.info(f"ytdlp_slot_wait {stage} waiting over {YTDLP_SLOT_WAIT_LOG_SECONDS}s for one of "
                          f"{YTDLP_CONCURRENCY} yt-dlp slots: {url}")
        _ytdlp_slots.acquire()
        _slot_logger.info(f"yt-dlp slot free for {stage} after {time.monotonic() - waited_from:.0f}s: {url}")
    try:
        yield
    finally:
        _ytdlp_slots.release()

# Failures that depend on which proxy exit IP we got, so a different IP can succeed:
# YouTube's bot check, a media URL rejected for the requesting IP, and rate limiting.
RETRYABLE_MARKERS = (
    "confirm you’re not a bot",
    "HTTP Error 403",
    "HTTP Error 429",
    "Too Many Requests",
)


def proxy_for_attempt(proxy, attempt, pool_size=None):
    """
    Pin one exit IP for the whole attempt.

    Webshare's `<user>-rotate` username switches exit IP on every request, but YouTube's
    media URLs are bound to the IP that extracted them, so extraction and download land
    on different IPs and the download fails with 403. `<user>-<n>` pins proxy n of the
    plan's pool (pool_size, else YTDLP_PROXY_POOL_SIZE, 10 on the current plan), so each
    attempt uses one IP throughout and successive attempts walk the pool.
    """
    parsed = urllib.parse.urlparse(proxy)
    if not parsed.username or not parsed.username.endswith('-rotate'):
        return proxy
    pool_size = int(pool_size or os.environ.get('YTDLP_PROXY_POOL_SIZE', '10'))
    index = (PROXY_START + attempt - 1) % pool_size + 1
    user = parsed.username[:-len('rotate')] + str(index)
    netloc = f"{user}:{parsed.password}@{parsed.hostname}:{parsed.port}"
    return urllib.parse.urlunparse(parsed._replace(netloc=netloc))


PROXY_START = random.randrange(1000)


class _RedactingLogger:
    """
    yt-dlp's own output with proxy credentials removed (R10): an error can quote the proxy
    URL, and the processor logs the download child's stderr. Same streams and prefixes as
    yt-dlp without a logger, so the processor still finds the child's ERROR: lines.
    """

    def __init__(self, secrets):
        self.secrets = secrets

    def debug(self, message):
        print(redact(message, self.secrets))

    def info(self, message):
        print(redact(message, self.secrets))

    def warning(self, message):
        print(f"WARNING: {redact(message, self.secrets)}", file=sys.stderr)

    def error(self, message):
        print(redact(message, self.secrets), file=sys.stderr)


def extract_with_bot_check_retry(ydl_opts, url, proxied, download=True, attempts=None):
    """_extract_with_bot_check_retry under one yt-dlp slot (R3a): the probe and the captions fetch run in this process
    through here. The download runs in a child process and holds its slot in the parent (cloud-vm-processor)."""
    with ytdlp_slot('extract' if download else 'probe', url):
        return _extract_with_bot_check_retry(ydl_opts, url, proxied, download=download, attempts=attempts)


def _extract_with_bot_check_retry(ydl_opts, url, proxied, download=True, attempts=None):
    """
    Download with yt-dlp, retrying failures that depend on the proxy exit IP.

    Returns (info, prepared_filename). With download=False only the metadata is
    extracted (the duration probe).

    Proxied calls go through the proxy chain (proxy_chain.py): providers in order, skipping
    one that is cooling down or at its concurrency cap. Each attempt pins one URL from the
    provider (see proxy_for_attempt) and builds a NEW YoutubeDL so no pooled connection
    carries over. Measured in the pod 2026-10-04: per-request rotation failed downloads with
    403 (IP-bound media URLs) and some exit IPs hit the bot check, while others pass.

    A retryable failure spends the provider's own attempts; a provider that uses them all up
    goes on cooldown and the chain moves to the next one. A non-retryable failure raises at
    once. A cooldown only orders and skips providers (R8): when none is free, the first one
    with a free slot runs with its full attempts even while cooling down, so a single-provider
    chain keeps today's retry budget. The concurrency cap is never bypassed (R9): when every
    provider is at its cap, wait up to YTDLP_PROXY_CAPACITY_WAIT_SECONDS for a slot, then raise
    ProxyCapacityError (retryable). Without a proxy the IP never changes, so retrying is
    pointless and we fail fast.

    attempts, when given, caps the TOTAL attempts across the chain for this call (the
    captions path passes CAPTIONS_ATTEMPTS, default 1); ending on that cap cools nothing.
    Unproxied calls still make one attempt.

    Errors raised and everything printed, including yt-dlp's own output, have proxy
    credentials redacted (R10).
    """
    chain = ProxyChain.from_env(default_url=ydl_opts.get('proxy')) if proxied else ProxyChain([])
    if not len(chain):
        with yt_dlp.YoutubeDL(dict(ydl_opts)) as ydl:
            info = ydl.extract_info(url, download=download)
            return info, ydl.prepare_filename(info)

    secrets = chain.secrets()
    cap = max(1, attempts) if attempts is not None else None
    made = 0
    last_error = None

    def clean(error):
        """The error without proxy credentials: the same object when it carries none."""
        text = str(error)
        redacted = redact(text, secrets)
        if redacted == text:
            return error
        if isinstance(error, yt_dlp.utils.DownloadError):
            return yt_dlp.utils.DownloadError(redacted)
        return RuntimeError(redacted)

    def run(provider, per_provider, slot):
        nonlocal made, last_error
        try:
            for attempt in range(1, per_provider + 1):
                made += 1
                opts = dict(ydl_opts)
                opts['proxy'] = provider.url_for(attempt)
                opts['logger'] = _RedactingLogger(secrets)
                try:
                    with yt_dlp.YoutubeDL(opts) as ydl:
                        info = ydl.extract_info(url, download=download)
                        result = info, ydl.prepare_filename(info)
                except yt_dlp.utils.DownloadError as e:
                    error = clean(e)
                    message = str(error).replace("'", "’")
                    if not any(marker in message for marker in RETRYABLE_MARKERS):
                        provider.report('error')
                        raise error from None
                    provider.report('bot_check' if RETRYABLE_MARKERS[0] in message else 'throttled')
                    last_error = error
                    if cap is not None and made >= cap:
                        raise error from None
                    if attempt == per_provider:
                        chain.cool_down(provider)
                        return None
                    print(f"Proxy-dependent failure via {provider.name} on attempt {attempt}/{per_provider} "
                          f"({message[:80]}); retrying on another proxy")
                    time.sleep(min(2 * attempt, 10))
                except Exception as e:
                    error = clean(e)
                    if error is e:
                        raise
                    raise error from None
                else:
                    provider.report('ok')
                    chain.clear_cooldown(provider)
                    return result
        finally:
            chain.release(provider, slot)
        return None

    tried = False
    for provider in chain.providers:
        slot = chain.acquire(provider)
        if slot is None:
            print(f"Skipping proxy provider {provider.name} (cooling down or at its concurrency cap)")
            continue
        tried = True
        result = run(provider, provider.attempts, slot)
        if result is not None:
            return result
        if len(chain) > 1:
            print(f"Proxy provider {provider.name} exhausted; trying the next one")
    if tried:
        raise last_error

    # Last resort: none was free. Any provider with a free slot, cooling down or not (R8);
    # when every one is at its cap, wait for a slot, then give up retryably (R9).
    wait = float(os.environ.get('YTDLP_PROXY_CAPACITY_WAIT_SECONDS', DEFAULT_CAPACITY_WAIT_SECONDS))
    poll = float(os.environ.get('YTDLP_PROXY_CAPACITY_POLL_SECONDS', DEFAULT_CAPACITY_POLL_SECONDS))
    deadline = time.monotonic() + wait
    waiting = False
    while True:
        for ignore_cooldown in (False, True):
            for provider in chain.providers:
                slot = chain.acquire(provider, ignore_cooldown=ignore_cooldown)
                if slot is None:
                    continue
                print(f"No proxy provider was free; trying {provider.name}")
                result = run(provider, provider.attempts, slot)
                if result is not None:
                    return result
                raise last_error
        if time.monotonic() >= deadline:
            raise ProxyCapacityError(
                f"No proxy slot free within {wait:g}s: every provider is at its concurrency cap "
                f"({', '.join(p.name for p in chain.providers)})")
        if not waiting:
            print(f"Every proxy provider is at its concurrency cap; waiting up to {wait:g}s for a slot")
            waiting = True
        time.sleep(max(0.0, min(poll, deadline - time.monotonic())))


DEFAULT_MAX_ABR_KBPS = 64


def max_abr_kbps():
    """
    The audio bitrate cap in kbps, from YTDLP_MAX_ABR (issue #18). The proxy bills per GB of
    download, and Whisper resamples to 16 kHz mono, so a low-bitrate stream loses nothing it uses.
    Unset or empty -> 64; 0 -> no cap (the pre-#18 options); anything else that is not a
    non-negative integer -> 64 with a warning, so a typo never stops a worker.
    """
    raw = os.environ.get('YTDLP_MAX_ABR', '').strip()
    if not raw:
        return DEFAULT_MAX_ABR_KBPS
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if value < 0:
        print(f"WARNING: YTDLP_MAX_ABR={raw!r} is not a non-negative integer; "
              f"capping audio at {DEFAULT_MAX_ABR_KBPS} kbps")
        return DEFAULT_MAX_ABR_KBPS
    return value


def build_ydl_opts(download_path, *, audio, lang='en'):
    """
    yt-dlp options for one job.

    audio=True: download the best audio and convert it to mp3 (the Whisper path).
    audio=False: download nothing but the json3 caption track whose code is exactly
    `lang` — the code captions.pick_track already chose (e.g. 'en-US'). yt-dlp treats
    subtitleslangs entries as regexes, so the code is escaped: one track, one timedtext
    request, never the auto-translated variants a pattern like 'en-.*' would also match.
    """
    ydl_opts = {
        'paths': {'home': download_path},  # Set the base download path
        'outtmpl': {'default': os.path.join(download_path, '%(title)s.%(ext)s')},
        'quiet': False,  # Show progress
        'no_warnings': False,
        'extract_flat': False,
        'restrictfilenames': True,
        # YouTube's player challenge is solved by the EJS script from the yt-dlp-ejs package
        # (pinned through yt-dlp[default] in requirements-optimized.txt) run by deno, so no
        # remote_components fetch from GitHub is needed. `default` is yt-dlp's maintained client
        # set with its own fallbacks. `android` (used until 2026-12) now returns no formats, and
        # yt-dlp before the EJS releases failed with "The page needs to be reloaded"
        # (TRANSCRIPTOR_YTDLP R4, R5). The same list serves the audio, the probe and captions.
        'extractor_args': {'youtube': {'player_client': ['default']}},
        # Residential proxies are slower/flakier than a direct datacenter link, so
        # the default 20s read timeout trips mid-download of the googlevideo CDN
        # stream. Give it room and retry transient proxy drops.
        'socket_timeout': 60,
        'retries': 10,
        'fragment_retries': 10,
    }
    if audio:
        cap = max_abr_kbps()
        if cap:
            # The best audio-only stream at or under the cap; else the smallest audio-only one
            # (still the fewest bytes); then any audio; then muxed. Strict [abr<=N]: a stream with
            # an unknown bitrate cannot pass as under the cap, but the later alternatives still reach it.
            ydl_opts['format'] = f'bestaudio[abr<={cap}]/worstaudio/bestaudio/best'
            print(f"Audio bitrate cap: {cap} kbps")
        else:
            ydl_opts['format'] = 'bestaudio/best'  # YTDLP_MAX_ABR=0: no cap
            print("Audio bitrate cap: none")
        ydl_opts['postprocessors'] = [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            # The re-encode follows the cap, so the upload to GCS/Replicate shrinks too
            'preferredquality': str(cap) if cap else '192'
        }]
    else:
        ydl_opts.update({
            'skip_download': True,
            'writesubtitles': True,
            'writeautomaticsub': True,
            'subtitlesformat': 'json3',
            'subtitleslangs': [re.escape(lang)],
        })

    # Preferred anti-bot path: route through a residential proxy. YouTube blocks
    # datacenter IPs ("Sign in to confirm you're not a bot") regardless of player
    # client; a residential IP clears the challenge without any cookies. When a proxy
    # is configured we deliberately skip the cookie jar — stale/invalidated session
    # cookies can themselves re-trigger bot-detection.
    # With YTDLP_PROXY_CHAIN set, the first provider's URL marks the options as proxied;
    # extract_with_bot_check_retry pins the real URL per attempt from the chain.
    chain = ProxyChain.from_env()
    proxy = chain.providers[0].url if len(chain) else None
    if proxy:
        ydl_opts['proxy'] = proxy
        # Redact credentials in logs.
        if os.environ.get('YTDLP_PROXY_CHAIN', '').strip():
            print(f"Routing yt-dlp through proxy chain {', '.join(p.name for p in chain.providers)} "
                  f"(first {proxy.split('@')[-1]})")
        else:
            print(f"Routing yt-dlp through residential proxy {proxy.split('@')[-1]}")

    # Legacy cookie fallback (used only when no proxy is set — e.g. local/residential
    # runs). Mounted as a read-only secret, so copy it to a writable path first
    # (yt-dlp rewrites the cookie jar on exit).
    cookies_src = os.environ.get('YOUTUBE_COOKIES_FILE', '/var/secrets/youtube/cookies.txt')
    if not proxy and os.path.exists(cookies_src):
        cookies_rw = os.path.join(download_path, 'yt-cookies.txt')
        try:
            shutil.copyfile(cookies_src, cookies_rw)
            ydl_opts['cookiefile'] = cookies_rw
        except Exception as copy_err:
            print(f"WARNING: could not copy cookies to writable path ({copy_err}); using source")
            ydl_opts['cookiefile'] = cookies_src
        ydl_opts['user_agent'] = (
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
            '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        )
        print(f"Using YouTube cookies from {cookies_src}")
    elif not proxy:
        print(f"WARNING: no YTDLP_PROXY set and no cookies at {cookies_src}; "
              f"downloads will likely fail with bot-detection from datacenter IPs")

    return ydl_opts


def build_probe_opts(download_path):
    """Metadata-only extraction (duration, title, caption track listing); writes nothing."""
    opts = build_ydl_opts(download_path, audio=False)
    for key in ('writesubtitles', 'writeautomaticsub', 'subtitlesformat', 'subtitleslangs'):
        opts.pop(key, None)
    return opts
