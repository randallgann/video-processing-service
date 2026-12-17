import json
import os
import threading
import time
import logging
import py_compile

import pytest

from conftest import REPO_ROOT

URL = 'https://www.youtube.com/watch?v=abc123def45'
INFO = {'id': 'abc123def45', 'title': 'Real Title', 'channel': 'The Channel', 'duration': 754.6,
        'upload_date': '20261017'}
CAPTIONS = {'segments': [{'text': 'Spoken Words: hi', 'metadata': {}}], 'language': 'en', 'kind': 'auto',
            'duration_seconds': 755, 'title': 'Real Title', 'channel_title': 'The Channel',
            'upload_date': '10-17-2026'}


class FakeMessage:
    def __init__(self, payload, message_id='msg-1', delivery_attempt=None):
        self.message_id = message_id
        self.data = json.dumps(payload).encode('utf-8')
        self.delivery_attempt = delivery_attempt
        self.acks = 0
        self.nacks = 0

    def ack(self):
        self.acks += 1

    def nack(self):
        self.nacks += 1


@pytest.fixture(autouse=True)
def fresh_attempt_counter(processor):
    """The in-process failed-delivery counter is module state; the processor module is per session."""
    processor._failed_deliveries.clear()
    yield
    processor._failed_deliveries.clear()


def request(**overrides):
    payload = {'jobId': 'job-1', 'video': {'id': 'db-video-uuid', 'url': URL, 'title': 't', 'duration': 754},
               'correlation': {'video_id': 'db-video-uuid', 'job_id': 'job-1'}, 'model_type': 'openai'}
    payload.update(overrides)
    return payload


@pytest.fixture
def worker(processor, monkeypatch, tmp_path):
    """process_message with every external collaborator replaced; records what was called."""
    calls = {'completions': [], 'progress': [], 'fetch_captions': [], 'download': 0, 'transcribe': 0,
             'probe': 0, 'uploads': []}
    state = {'info': dict(INFO), 'captions': dict(CAPTIONS), 'download_error': None, 'audio_seconds': 754.2}

    def probe_video(url, work_dir):
        calls['probe'] += 1
        return state['info']

    def fetch_captions(url, lang='en', *, work_dir, info=None):
        calls['fetch_captions'].append(lang)
        calls['fetch_info'] = info
        return state['captions']

    def download_video(url, out_dir):
        calls['download'] += 1
        if state['download_error']:
            raise Exception(state['download_error'])
        audio = tmp_path / 'a.mp3'
        audio.write_bytes(b'')
        desc = tmp_path / 'a.txt'
        desc.write_text('Upload Date: 01-02-2020\nTitle: From Description\n\n', encoding='utf-8')
        return str(audio), str(desc)

    def transcribe(chunks, model_type=None, model_version=None):
        calls['transcribe'] += 1
        return [{'chunk_id': 0, 'start_time': 0, 'duration': 300, 'segments': [
            {'start': 0.0, 'end': 61.0, 'text': 'whisper words'}], 'transcript_text': 'whisper words'}]

    monkeypatch.setattr(processor, 'probe_video', probe_video)
    monkeypatch.setattr(processor, 'fetch_captions', fetch_captions)
    monkeypatch.setattr(processor, 'download_video', download_video)
    monkeypatch.setattr(processor, 'get_audio_duration', lambda path: state['audio_seconds'])
    monkeypatch.setattr(processor, 'split_audio', lambda *a, **k: [{'path': 'c0', 'start_time': 0, 'duration': 300,
                                                                   'id': 0}])
    monkeypatch.setattr(processor, 'upload_chunks', lambda chunks, bucket, mid: chunks)
    monkeypatch.setattr(processor, 'transcribe_chunks_parallel', transcribe)
    monkeypatch.setattr(processor, 'delete_gcs_chunks', lambda *a: 0)
    monkeypatch.setattr(processor, 'upload_results',
                        lambda path, bucket, mid: calls['uploads'].append(json.load(open(path))) or 'signed-url')
    monkeypatch.setattr(processor, 'publish_progress', lambda **kw: calls['progress'].append(kw))
    monkeypatch.setattr(processor, 'publish_completion_result', lambda **kw: calls['completions'].append(kw))

    def run(payload, **message_kwargs):
        message = FakeMessage(payload, **message_kwargs)
        processor.process_message(message)
        return message

    return run, calls, state


# 7a / 7e: standard (explicit or absent) with captions available
@pytest.mark.parametrize('payload', [request(quality='standard'), request()], ids=['standard', 'quality absent'])
def test_standard_with_captions_skips_download(worker, payload):
    run, calls, _ = worker
    message = run(payload)
    assert calls['download'] == 0 and calls['transcribe'] == 0
    assert calls['fetch_captions'] == ['en']
    assert calls['fetch_info'] == INFO, 'the probe info is reused: pick from it, download one track'
    assert message.acks == 1
    [completion] = calls['completions']
    assert completion['status'] == 'completed'
    assert completion['transcript_source'] == 'captions'
    assert completion['language'] == 'en'
    assert completion['duration_seconds'] == 755
    assert (completion['title'], completion['channel_title']) == ('Real Title', 'The Channel')
    assert completion['transcript_location'].endswith('/msg-1/results/transcript_abc123def45.json')
    assert completion['db_video_id'] == 'db-video-uuid'
    assert completion['correlation'] == {'video_id': 'db-video-uuid', 'job_id': 'job-1'}
    assert calls['uploads'] == [CAPTIONS['segments']]
    assert [p['current_stage'] for p in calls['progress'] if p['current_stage'] == 'captions'] == ['captions'] * 2
    assert {p['progress_percent'] for p in calls['progress'] if p['current_stage'] == 'captions'} == {50, 90}


def test_caption_track_language_wins_and_request_language_is_used_for_lookup(worker):
    run, calls, state = worker
    state['captions'] = dict(CAPTIONS, language='es')
    run(request(language='es'))
    assert calls['fetch_captions'] == ['es']
    assert calls['completions'][0]['language'] == 'es'


# 7b: no captions -> Whisper
def test_standard_without_captions_falls_back_to_whisper(worker):
    run, calls, state = worker
    state['captions'] = None
    message = run(request(quality='standard', language='de'))
    assert calls['fetch_captions'] == ['de']
    assert calls['download'] == 1 and calls['transcribe'] == 1
    assert message.acks == 1
    [completion] = calls['completions']
    assert completion['status'] == 'completed'
    assert completion['transcript_source'] == 'whisper'
    assert completion['language'] == 'de', 'request language when captions were not used'
    assert completion['duration_seconds'] == 755, 'probe duration, rounded'
    assert (completion['title'], completion['channel_title']) == ('Real Title', 'The Channel')
    [uploaded] = calls['uploads']
    assert uploaded[0]['metadata']['title'] == 'Real Title'
    assert uploaded[0]['metadata']['upload_date'] == '10-17-2026'


# 7c: whisper never tries captions
def test_whisper_quality_never_fetches_captions(worker):
    run, calls, _ = worker
    run(request(quality='whisper'))
    assert calls['fetch_captions'] == []
    assert calls['download'] == 1 and calls['transcribe'] == 1
    assert calls['completions'][0]['transcript_source'] == 'whisper'
    assert calls['completions'][0]['language'] == 'en'


def test_unknown_quality_is_standard(worker, caplog):
    run, calls, _ = worker
    with caplog.at_level(logging.WARNING):
        run(request(quality='premium'))
    assert calls['fetch_captions'] == ['en']
    assert "Unknown quality 'premium'" in caplog.text


# 7d: over the cap -> failed, acked, nothing downloaded
def test_over_duration_cap_fails_and_acks(worker, processor, monkeypatch):
    run, calls, state = worker
    monkeypatch.setattr(processor, 'MAX_VIDEO_DURATION_SECONDS', 600)
    message = run(request(quality='standard'))
    assert calls['download'] == 0 and calls['fetch_captions'] == [] and calls['transcribe'] == 0
    assert message.nacks == 0
    assert calls['progress'][-1]['final'] is True
    assert message.acks == 1
    [completion] = calls['completions']
    assert completion['status'] == 'failed'
    assert completion['error'] == 'Video is 755s, over the 600s limit'
    assert 'transcript_source' not in completion


@pytest.mark.parametrize('quality', ['whisper', 'standard'])
def test_probe_without_duration_caps_on_audio_before_spend(worker, processor, monkeypatch, quality):
    """Review finding 1: a probe that knows the video but not its duration must not bypass the cap."""
    run, calls, state = worker
    state['info'] = dict(INFO, duration=None)
    state['captions'] = None
    state['audio_seconds'] = 15000.0
    message = run(request(quality=quality))
    assert calls['download'] == 1
    assert calls['transcribe'] == 0, 'no Replicate spend for an over-cap video'
    assert calls['uploads'] == []
    assert message.acks == 1
    [completion] = calls['completions']
    assert completion['status'] == 'failed'
    assert completion['error'] == 'Video is 15000s, over the 14400s limit'


def test_probe_without_duration_caps_caption_duration(worker):
    run, calls, state = worker
    state['info'] = dict(INFO, duration=None)
    state['captions'] = dict(CAPTIONS, duration_seconds=15000)
    message = run(request(quality='standard'))
    assert calls['uploads'] == [] and calls['download'] == 0
    assert message.acks == 1
    [completion] = calls['completions']
    assert completion['status'] == 'failed'
    assert completion['error'] == 'Video is 15000s, over the 14400s limit'


def test_probe_without_duration_under_cap_keeps_metadata(worker):
    run, calls, state = worker
    state['info'] = dict(INFO, duration=None)
    state['captions'] = None
    state['audio_seconds'] = 700.9
    run(request(quality='standard'))
    completion = calls['completions'][0]
    assert completion['status'] == 'completed'
    assert completion['duration_seconds'] == 700
    assert (completion['title'], completion['channel_title']) == ('Real Title', 'The Channel')
    assert calls['uploads'][0][0]['metadata']['upload_date'] == '10-17-2026'

    calls['completions'].clear()
    state['captions'] = dict(CAPTIONS, duration_seconds=755)
    run(request(quality='standard'))
    assert calls['completions'][0]['transcript_source'] == 'captions'
    assert calls['completions'][0]['duration_seconds'] == 755


def test_default_cap_is_four_hours(processor):
    assert processor.MAX_VIDEO_DURATION_SECONDS == 14400


def test_probe_failure_goes_to_whisper_and_caps_on_audio(worker, processor, monkeypatch):
    run, calls, state = worker
    state['info'] = None
    state['audio_seconds'] = 700.9
    run(request(quality='standard'))
    assert calls['fetch_captions'] == [] and calls['download'] == 1
    completion = calls['completions'][0]
    assert completion['transcript_source'] == 'whisper'
    assert completion['duration_seconds'] == 700
    assert completion['title'] == 'From Description' and completion['channel_title'] is None
    assert calls['uploads'][0][0]['metadata']['upload_date'] == '01-02-2020'

    calls['completions'].clear()
    monkeypatch.setattr(processor, 'MAX_VIDEO_DURATION_SECONDS', 600)
    message = run(request(quality='whisper'))
    assert calls['transcribe'] == 1, 'Replicate is never called for the over-cap video'
    assert message.acks == 1
    assert calls['completions'][0]['error'] == 'Video is 701s, over the 600s limit'


def test_bot_check_download_failure_is_acked(worker):
    run, calls, state = worker
    state['captions'] = None
    state['download_error'] = "Failed to download video: ERROR: Sign in to confirm you're not a bot"
    message = run(request())
    assert message.acks == 1 and message.nacks == 0
    assert calls['completions'][0]['status'] == 'failed'
    assert calls['progress'][-1]['final'] is True


TRANSIENT = 'Failed to download video: ERROR: timed out'


def transient_failure(worker):
    run, calls, state = worker
    state['captions'] = None
    state['download_error'] = TRANSIENT
    return run, calls


# Issue #17: a retryable failure with attempts left is nacked (the slot frees), with no completion result
def test_transient_download_failure_is_nacked_for_redelivery(worker, processor):
    run, calls = transient_failure(worker)
    message = run(request())
    assert (message.acks, message.nacks) == (0, 1)
    assert calls['completions'] == [], 'no completion result for an interim failure'
    failed = calls['progress'][-1]
    assert failed['status'] == 'failed' and failed['error'] == TRANSIENT
    assert (failed['final'], failed['attempt'], failed['attempt_limit']) == (False, 1, 5)
    assert failed['current_stage'] == 'retrying'
    assert processor._failed_deliveries == {'msg-1': 1}


def test_fifth_transient_failure_of_a_message_is_final(worker, processor):
    run, calls = transient_failure(worker)
    messages = [run(request()) for _ in range(5)]
    assert [(m.acks, m.nacks) for m in messages] == [(0, 1)] * 4 + [(1, 0)]
    assert [p['attempt'] for p in calls['progress'] if p['status'] == 'failed'] == [1, 2, 3, 4, 5]
    assert [p['final'] for p in calls['progress'] if p['status'] == 'failed'] == [False] * 4 + [True]
    [completion] = calls['completions']
    assert completion['status'] == 'failed' and completion['error'] == TRANSIENT
    assert calls['progress'][-1]['current_stage'] == 'error'
    assert processor._failed_deliveries == {}, 'the counter entry is cleared on ack'


def test_attempts_are_counted_per_message_id(worker, processor):
    run, calls = transient_failure(worker)
    for _ in range(4):
        run(request(), message_id='msg-a')
    message = run(request(), message_id='msg-b')
    assert message.nacks == 1 and calls['progress'][-1]['attempt'] == 1
    assert processor._failed_deliveries == {'msg-a': 4, 'msg-b': 1}


def test_pubsub_delivery_attempt_wins_over_the_counter(worker, processor):
    run, calls = transient_failure(worker)
    message = run(request(), delivery_attempt=2)
    assert (message.acks, message.nacks) == (0, 1)
    assert (calls['progress'][-1]['final'], calls['progress'][-1]['attempt']) == (False, 2)
    assert processor._failed_deliveries == {}, 'the counter is not used when Pub/Sub counts'

    message = run(request(), delivery_attempt=5)
    assert (message.acks, message.nacks) == (1, 0)
    assert (calls['progress'][-1]['final'], calls['progress'][-1]['attempt']) == (True, 5)
    [completion] = calls['completions']
    assert completion['status'] == 'failed'


def test_max_delivery_attempts_comes_from_the_env(worker, monkeypatch):
    run, calls = transient_failure(worker)
    monkeypatch.setenv('YTDLP_MAX_DELIVERY_ATTEMPTS', '2')
    first, second = run(request()), run(request())
    assert (first.nacks, second.acks) == (1, 1)
    assert calls['progress'][-1]['attempt_limit'] == 2


@pytest.mark.parametrize('value, expected', [('', 5), ('  ', 5), ('3', 3), ('1', 1), ('0', 5), ('-2', 5), ('five', 5)])
def test_max_delivery_attempts_parse(processor, monkeypatch, caplog, value, expected):
    monkeypatch.setenv('YTDLP_MAX_DELIVERY_ATTEMPTS', value)
    with caplog.at_level(logging.WARNING):
        assert processor.max_delivery_attempts() == expected
    warned = 'YTDLP_MAX_DELIVERY_ATTEMPTS' in caplog.text
    assert warned == (value.strip() not in ('', '3', '1'))


def test_failure_decision_is_logged(worker, caplog):
    run, _ = transient_failure(worker)
    with caplog.at_level(logging.INFO):
        run(request())
    assert 'attempt 1/5, final=False, action=nack' in caplog.text


def test_failure_after_transcription_is_final_and_acked(worker, processor, monkeypatch):
    run, calls, state = worker
    state['captions'] = None

    def failing_upload(path, bucket, mid):
        raise Exception('GCS upload failed')

    monkeypatch.setattr(processor, 'upload_results', failing_upload)
    message = run(request(), delivery_attempt=1)
    assert calls['transcribe'] == 1
    assert (message.acks, message.nacks) == (1, 0)
    assert calls['progress'][-1]['final'] is True
    assert calls['completions'][-1]['status'] == 'failed'


def test_success_after_a_retry_clears_the_counter(worker, processor):
    run, calls, state = worker
    state['captions'] = None
    state['download_error'] = TRANSIENT
    run(request())
    assert processor._failed_deliveries == {'msg-1': 1}
    state['download_error'] = None
    message = run(request())
    assert (message.acks, message.nacks) == (1, 0)
    assert calls['completions'][-1]['status'] == 'completed'
    assert processor._failed_deliveries == {}


def test_counter_is_bounded(processor, monkeypatch):
    monkeypatch.setattr(processor, '_FAILED_DELIVERIES_MAX_ENTRIES', 3)
    for i in range(5):
        processor.delivery_attempt_for(FakeMessage({}, message_id=f'm{i}'))
    assert list(processor._failed_deliveries) == ['m2', 'm3', 'm4']


def test_progress_message_carries_final_and_attempt_only_when_given(processor, monkeypatch):
    published = []

    class FakeFuture:
        def result(self):
            return 'id'

    class FakePublisher:
        def topic_path(self, project, topic):
            return f'projects/{project}/topics/{topic}'

        def publish(self, topic, data):
            published.append(json.loads(data))
            return FakeFuture()

    monkeypatch.setattr(processor, 'PROGRESS_TOPIC_ID', 'progress')
    monkeypatch.setattr(processor.pubsub_v1, 'PublisherClient', FakePublisher)
    common = dict(message_id='m', video_url=URL, progress_percent=0, current_stage='error',
                  stage_progress_percent=0, start_time=0)
    processor.publish_progress(status='processing', **common)
    processor.publish_progress(status='failed', error='x', final=False, attempt=2, attempt_limit=5, **common)
    plain, interim = published
    assert plain['final'] is True and 'attempt' not in plain and 'max_attempts' not in plain
    assert (interim['final'], interim['attempt'], interim['max_attempts']) == (False, 2, 5)


# Completion message shape: T2 fields only when not None
def test_completion_message_adds_t2_fields_only_when_set(processor, monkeypatch):
    published = []

    class FakeFuture:
        def result(self):
            return 'id'

    class FakePublisher:
        def topic_path(self, project, topic):
            return f'projects/{project}/topics/{topic}'

        def publish(self, topic, data):
            published.append(json.loads(data))
            return FakeFuture()

    monkeypatch.setattr(processor, 'RESULTS_TOPIC_ID', 'results')
    monkeypatch.setattr(processor.pubsub_v1, 'PublisherClient', FakePublisher)
    processor.publish_completion_result(message_id='m', video_url=URL, status='failed', error='x')
    processor.publish_completion_result(message_id='m', video_url=URL, status='completed', transcript_location='gs://b/p',
                                        transcript_source='captions', language='en', duration_seconds=0,
                                        title='T', channel_title=None)
    legacy, rich = published
    assert set(legacy) == {'message_id', 'video_id', 'video_url', 'status', 'timestamp', 'error', 'final'}
    assert legacy['final'] is True and rich['final'] is True
    assert {k: rich[k] for k in ('transcript_source', 'language', 'duration_seconds', 'title')} == {
        'transcript_source': 'captions', 'language': 'en', 'duration_seconds': 0, 'title': 'T'}
    assert 'channel_title' not in rich


# Throttle visibility
def test_throttle_is_counted_and_logged(processor, monkeypatch, caplog):
    attempts = iter([Exception('Request was throttled. Your rate limit resets in ~1s'), 'ok'])

    def run(*args, **kwargs):
        value = next(attempts)
        if isinstance(value, Exception):
            raise value
        return {'transcription': '1\n00:00:00,000 --> 00:00:01,000\nhi\n'}

    monkeypatch.setattr(processor.replicate, 'run', run, raising=False)
    monkeypatch.setattr(processor.time, 'sleep', lambda s: None)
    monkeypatch.setattr(processor, 'OPENAI_WHISPER', 'openai/whisper:v1')
    before = processor.replicate_throttled_total
    with caplog.at_level(logging.WARNING):
        result = processor.transcribe_chunk_replicate({'id': 0, 'gcs_url': 'u', 'start_time': 0, 'duration': 1})
    assert result['segments'] == [{'start': 0.0, 'end': 1.0, 'text': 'hi'}]
    assert processor.replicate_throttled_total == before + 1
    assert f'replicate_throttled_total={before + 1}' in caplog.text
    assert 'below $5 credit' in caplog.text


# 8. SIGTERM
def test_sigterm_handler_cancels_once_and_flips_readiness(processor, monkeypatch):
    class FakeFuture:
        cancels = 0

        def cancel(self):
            self.cancels += 1
            return True

    future = FakeFuture()
    monkeypatch.setattr(processor, 'service_ready', True)
    handler = processor.make_sigterm_handler(future)
    handler(15, None)
    assert future.cancels == 1
    assert processor.service_ready is False
    monkeypatch.setattr(processor, 'service_ready', True)
    handler(15, None)
    assert future.cancels == 1, 'second SIGTERM is a no-op'
    assert processor.service_ready is True


def test_main_subscribes_with_callback_draining_and_registers_sigterm(processor, monkeypatch):
    seen = {}

    class FakeFuture:
        def result(self):
            seen['handler'](15, None)  # SIGTERM arrives while main waits
            return True

        def cancel(self):
            seen['cancelled'] = True
            return True

    class FakeSubscriber:
        def subscription_path(self, project, sub):
            return 'sub-path'

        def subscribe(self, path, **kwargs):
            seen['kwargs'] = kwargs
            return FakeFuture()

    monkeypatch.setattr(processor, 'check_environment', lambda: True)
    monkeypatch.setattr(processor, 'start_health_server', lambda: None)
    monkeypatch.setattr(processor.pubsub_v1, 'SubscriberClient', FakeSubscriber)
    monkeypatch.setattr(processor.signal, 'signal', lambda sig, handler: seen.update(sig=sig, handler=handler))
    with pytest.raises(SystemExit) as exit_info:
        processor.main()
    assert exit_info.value.code == 0
    assert seen['kwargs']['await_callbacks_on_shutdown'] is True
    assert seen['sig'] == processor.signal.SIGTERM
    assert seen['cancelled'] is True


# 9. Everything the image runs compiles
@pytest.mark.parametrize('name', ['cloud-vm-processor.py', 'yt-dlp-aduio-processor-v1.py', 'ytdlp_opts.py',
                                  'captions.py'])
def test_compiles(name, tmp_path):
    py_compile.compile(f'{REPO_ROOT}/{name}', doraise=True, cfile=str(tmp_path / 'out.pyc'))


def test_dockerfile_copies_new_modules():
    with open(f'{REPO_ROOT}/Dockerfile.optimized', encoding='utf-8') as f:
        dockerfile = f.read()
    for name in ('ytdlp_opts.py', 'captions.py', 'cloud-vm-processor.py', 'yt-dlp-aduio-processor-v1.py'):
        assert f'COPY {name} /app/' in dockerfile


# Live-check rework 2: permanent yt-dlp failures are failed + acked, never redelivered.
@pytest.mark.parametrize('message, expected', [
    ("ERROR: [youtube] Tq92D6wQ1mg: Sign in to confirm your age. This video may be inappropriate for some users.", 'permanent'),
    ("ERROR: [youtube] abc: Private video. Sign in if you've been granted access to this video", 'permanent'),
    ("ERROR: [youtube] abc: Video unavailable", 'permanent'),
    ("ERROR: [youtube] abc: Video unavailable. This video has been removed by the uploader", 'permanent'),
    ("ERROR: [youtube] abc: This video has been removed for violating YouTube's Terms of Service", 'permanent'),
    ("ERROR: [youtube] abc: Video unavailable. This video is no longer available because the YouTube account "
     "associated with this video has been terminated.", 'permanent'),
    ("ERROR: [youtube] abc: Join this channel to get access to members-only content like this video, and other exclusive perks.", 'permanent'),
    ("ERROR: [youtube] abc: This video is available to this channel's members on level: Tier 1", 'permanent'),
    ("ERROR: [youtube] abc: The uploader has not made this video available in your country", 'permanent'),
    ("ERROR: [youtube] abc: This video is not available from your location due to geo restriction", 'permanent'),
    # YouTube throttling this IP/session, despite the "unavailable" wording: keep retrying
    ("ERROR: [youtube] abc: Video unavailable. This content isn’t available.", 'retry'),
    ("ERROR: [youtube] abc: Video unavailable. This content isn't available, try again later.", 'retry'),
    # the bot check stays its own class (retryable across proxies; terminal only after the budget)
    ("ERROR: [youtube] abc: Sign in to confirm you’re not a bot. Use --cookies-from-browser", 'bot_check'),
    ("ERROR: [youtube] abc: Sign in to confirm you're not a bot", 'bot_check'),
    # everything else: unchanged (redelivery)
    ("ERROR: [youtube] abc: HTTP Error 429: Too Many Requests", 'retry'),
    ("ERROR: unable to download video data: <urlopen error timed out>", 'retry'),
    ("", 'retry'),
    (None, 'retry'),
])
def test_classify_failure(processor, message, expected):
    assert processor.classify_failure(message) == expected


def test_age_gated_download_failure_is_failed_and_acked(worker):
    run, calls, state = worker
    state['info'] = None
    state['captions'] = None
    state['download_error'] = ("Failed to download video: ERROR: [youtube] Tq92D6wQ1mg: Sign in to confirm your age. "
                               "This video may be inappropriate for some users.")
    message = run(request())
    assert message.acks == 1 and message.nacks == 0
    assert calls['progress'][-1]['final'] is True
    [completion] = calls['completions']
    assert completion['status'] == 'failed'
    assert 'confirm your age' in completion['error']
    assert calls['transcribe'] == 0


def test_permanent_probe_failure_fails_and_acks_without_downloading(worker, processor, monkeypatch):
    run, calls, _ = worker

    def gated_probe(url, work_dir):
        raise processor.NonRetryableError('ERROR: [youtube] Tq92D6wQ1mg: Sign in to confirm your age')

    monkeypatch.setattr(processor, 'probe_video', gated_probe)
    message = run(request())
    assert message.acks == 1 and message.nacks == 0
    assert calls['progress'][-1]['final'] is True
    assert calls['download'] == 0 and calls['fetch_captions'] == []
    assert calls['completions'][0]['status'] == 'failed'


def test_probe_video_raises_non_retryable_only_for_permanent_errors(processor, monkeypatch, tmp_path):
    def raising(message):
        def extract(*args, **kwargs):
            raise processor_download_error(message)
        return extract

    processor_download_error = Exception
    monkeypatch.setattr(processor, 'extract_with_bot_check_retry', raising('ERROR: [youtube] x: Private video'))
    with pytest.raises(processor.NonRetryableError):
        processor.probe_video(URL, str(tmp_path))
    monkeypatch.setattr(processor, 'extract_with_bot_check_retry', raising('ERROR: [youtube] x: HTTP Error 429'))
    assert processor.probe_video(URL, str(tmp_path)) is None
    monkeypatch.setattr(processor, 'extract_with_bot_check_retry', raising("Sign in to confirm you're not a bot"))
    assert processor.probe_video(URL, str(tmp_path)) is None, 'bot check after the probe budget: still try the download path'


# Captions fail-fast hotfix: CAPTIONS_ENABLED kill switch
@pytest.mark.parametrize('value', ['false', 'OFF', '0', 'no'])
def test_captions_disabled_goes_straight_to_whisper(worker, monkeypatch, caplog, value):
    monkeypatch.setenv('CAPTIONS_ENABLED', value)
    run, calls, _ = worker
    with caplog.at_level(logging.INFO):
        message = run(request(quality='standard'))
    assert calls['fetch_captions'] == []
    assert calls['probe'] == 1, 'the probe still runs (duration cap)'
    assert calls['download'] == 1 and calls['transcribe'] == 1
    assert message.acks == 1
    [completion] = calls['completions']
    assert completion['status'] == 'completed' and completion['transcript_source'] == 'whisper'
    assert caplog.text.count('Captions disabled (CAPTIONS_ENABLED=false); using Whisper') == 1
    assert 'Metadata probe failed' not in caplog.text


def test_captions_enabled_explicitly_still_uses_captions(worker, monkeypatch):
    monkeypatch.setenv('CAPTIONS_ENABLED', 'true')
    run, calls, _ = worker
    run(request(quality='standard'))
    assert calls['fetch_captions'] == ['en'] and calls['download'] == 0


def test_whisper_quality_unaffected_by_the_kill_switch(worker, monkeypatch, caplog):
    monkeypatch.setenv('CAPTIONS_ENABLED', 'false')
    run, calls, _ = worker
    with caplog.at_level(logging.INFO):
        run(request(quality='whisper'))
    assert calls['fetch_captions'] == [] and calls['download'] == 1
    assert calls['completions'][0]['transcript_source'] == 'whisper'
    assert 'Captions disabled' not in caplog.text



# TRANSCRIPTOR_MEMORY R3/R3a: every yt-dlp run (probe, captions, download) holds one of YTDLP_CONCURRENCY slots;
# chunking, uploads and transcription do not
def test_ytdlp_runs_never_overlap_at_one_slot_while_transcription_does(worker, processor, monkeypatch):
    import ytdlp_opts
    run, calls, state = worker
    state['captions'] = None
    monkeypatch.setattr(ytdlp_opts, '_ytdlp_slots', threading.BoundedSemaphore(1))
    lock = threading.Lock()
    active = {'now': 0, 'max': 0, 'runs': []}
    ytdlp_running = threading.Event()
    overlapped = []

    def ytdlp_run(kind):
        with lock:
            active['now'] += 1
            active['max'] = max(active['max'], active['now'])
            active['runs'].append(kind)
            ytdlp_running.set()
        time.sleep(0.03)
        with lock:
            active['now'] -= 1
            if active['now'] == 0:
                ytdlp_running.clear()

    def fake_extract(opts, url, proxied, download=True, attempts=None):
        ytdlp_run('probe' if not download else 'captions')
        return dict(state['info']), 'x'
    monkeypatch.setattr(ytdlp_opts, '_extract_with_bot_check_retry', fake_extract)

    # probe and captions through the real slotted entry point, as probe_video and captions.py call it
    def probe_video(url, work_dir):
        info, _ = processor.extract_with_bot_check_retry({}, url, proxied=False, download=False)
        return info

    def fetch_captions(url, lang='en', *, work_dir, info=None):
        ytdlp_opts.extract_with_bot_check_retry({}, url, proxied=False)
        return None

    plain_download = processor.download_video

    def download_video(url, out_dir):
        ytdlp_run('download')
        return plain_download(url, out_dir)

    plain_transcribe = processor.transcribe_chunks_parallel

    def transcribe(chunks, **kw):
        # Another message's yt-dlp run happens while this one transcribes: transcription is outside the slot.
        overlapped.append(ytdlp_running.wait(timeout=1))
        return plain_transcribe(chunks, **kw)

    monkeypatch.setattr(processor, 'probe_video', probe_video)
    monkeypatch.setattr(processor, 'fetch_captions', fetch_captions)
    monkeypatch.setattr(processor, 'download_video', download_video)
    monkeypatch.setattr(processor, 'transcribe_chunks_parallel', transcribe)
    messages = []
    threads = [threading.Thread(target=lambda: messages.append(run(request(quality='standard')))) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(15)
    assert sorted(active['runs']) == ['captions'] * 3 + ['download'] * 3 + ['probe'] * 3
    assert active['max'] == 1, 'two yt-dlp runs overlapped at YTDLP_CONCURRENCY=1'
    assert any(overlapped), 'no transcription ran alongside a yt-dlp run'
    assert [m.acks for m in messages] == [1, 1, 1]
    assert [c['status'] for c in calls['completions']] == ['completed'] * 3


def test_slot_wait_over_the_threshold_is_logged_once(monkeypatch, caplog):
    import ytdlp_opts
    monkeypatch.setattr(ytdlp_opts, '_ytdlp_slots', threading.BoundedSemaphore(1))
    monkeypatch.setattr(ytdlp_opts, 'YTDLP_SLOT_WAIT_LOG_SECONDS', 0.05)
    ytdlp_opts._ytdlp_slots.acquire()
    done = threading.Event()

    def holder():
        with ytdlp_opts.ytdlp_slot('download', URL):
            done.set()
    with caplog.at_level(logging.INFO):
        t = threading.Thread(target=holder)
        t.start()
        time.sleep(0.2)
        ytdlp_opts._ytdlp_slots.release()
        t.join(5)
    assert done.is_set()
    waits = [r.getMessage() for r in caplog.records if r.getMessage().startswith('ytdlp_slot_wait')]
    assert len(waits) == 1 and waits[0].startswith('ytdlp_slot_wait download waiting over')
    assert ytdlp_opts._ytdlp_slots.acquire(blocking=False), 'the slot is released'


def test_no_wait_line_when_a_slot_is_free(monkeypatch, caplog):
    import ytdlp_opts
    monkeypatch.setattr(ytdlp_opts, '_ytdlp_slots', threading.BoundedSemaphore(2))
    with caplog.at_level(logging.INFO):
        with ytdlp_opts.ytdlp_slot('probe', URL):
            pass
    assert not [r for r in caplog.records if 'ytdlp_slot_wait' in r.getMessage()]


@pytest.mark.parametrize('where', ['download', 'extract'])
def test_slot_is_released_when_yt_dlp_fails(processor, monkeypatch, where):
    import ytdlp_opts
    monkeypatch.setattr(ytdlp_opts, '_ytdlp_slots', threading.BoundedSemaphore(1))

    def boom(*a, **k):
        raise RuntimeError('page needs to be reloaded')
    if where == 'download':
        monkeypatch.setattr(processor, 'download_video', boom)
        call = lambda: processor.download_with_slot(URL, '/tmp')
    else:
        monkeypatch.setattr(ytdlp_opts, '_extract_with_bot_check_retry', boom)
        call = lambda: ytdlp_opts.extract_with_bot_check_retry({}, URL, proxied=False)
    with pytest.raises(RuntimeError):
        call()
    assert ytdlp_opts._ytdlp_slots.acquire(blocking=False)


def test_the_processor_and_captions_share_one_slot_pool(processor):
    import ytdlp_opts
    assert processor.extract_with_bot_check_retry is ytdlp_opts.extract_with_bot_check_retry
    assert processor.ytdlp_slot is ytdlp_opts.ytdlp_slot


@pytest.mark.parametrize('value, expected, warns', [
    ('2', 2, False), ('1', 1, False), (' 4 ', 4, False), ('0', 2, True), ('-3', 2, True), ('', 2, True),
    ('two', 2, True), (None, 2, True)])
def test_ytdlp_concurrency_parse(value, expected, warns):
    import ytdlp_opts
    n, warning = ytdlp_opts.parse_ytdlp_concurrency(value)
    assert n == expected and bool(warning) == warns
