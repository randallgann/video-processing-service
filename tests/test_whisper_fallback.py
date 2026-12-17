"""WHISPER_PIN R3: a disabled Replicate version is permanent for that model, the chunk goes once to the other
model, each model gets its own inputs, and a startup check names a dead pin."""
import logging

import pytest

FAST = 'vaibhavs10/incredibly-fast-whisper:c6433aab18b7318bbae316495f1a097fc067deef7d59dc2f33e45077ae5956c7'
OPENAI = 'openai/whisper:8099696689d249cf8b122d833c36ac3f75505c666a395ca40ef26f68e7d3d16e'
CHUNK = {'id': 0, 'gcs_url': 'gs-url', 'start_time': 10, 'duration': 300}
SRT = {'transcription': '1\n00:00:00,000 --> 00:00:02,000\nfrom openai\n'}
FAST_OUT = {'text': ' from fast', 'chunks': [{'text': ' from fast', 'timestamp': [0.0, 2.0]}]}


class FakeReplicateError(Exception):
    """The shape of replicate.exceptions.ReplicateError (1.0.x): .status, and str() lists the problem fields."""

    def __init__(self, title, status, detail=None):
        self.title, self.status, self.detail = title, status, detail
        fields = {'title': title, 'status': status, 'detail': detail}
        super().__init__('ReplicateError Details:\n' + '\n'.join(f'{k}: {v}' for k, v in fields.items() if v is not None))


DISABLED = FakeReplicateError('Version disabled', 422)


class Calls(list):
    """The replicate.run calls made, in order; `script` maps a model id to the results/exceptions it returns in turn."""
    script: dict


@pytest.fixture
def calls(processor, monkeypatch):
    made = Calls()
    made.script = script = {}

    def run(ref, input):
        made.append((ref, input))
        value = script[ref.split(':')[0]].pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(processor.replicate, 'run', run, raising=False)
    monkeypatch.setattr(processor.time, 'sleep', lambda s: None)
    monkeypatch.setattr(processor, 'FAST_WHISPER', FAST)
    monkeypatch.setattr(processor, 'OPENAI_WHISPER', OPENAI)
    monkeypatch.setattr(processor, '_version_unavailable_logged', set())
    return made


def models(made):
    return [ref.split(':')[0] for ref, _ in made]


def test_disabled_fast_pin_goes_once_to_openai_with_its_inputs_and_parser(processor, calls, caplog):
    calls.script.update({'vaibhavs10/incredibly-fast-whisper': [DISABLED], 'openai/whisper': [SRT]})
    with caplog.at_level(logging.INFO):
        result = processor.transcribe_chunk_replicate(CHUNK, model_type='fast')
    assert models(calls) == ['vaibhavs10/incredibly-fast-whisper', 'openai/whisper']   # no retry on the dead pin
    assert calls[1] == (OPENAI, {'audio': 'gs-url', 'language': 'auto', 'translate': False, 'temperature': 0,
                                 'transcription': 'srt'})
    assert result['segments'] == [{'start': 10.0, 'end': 12.0, 'text': 'from openai'}]    # parsed by the SRT branch
    assert 'failed' not in result
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert errors == ['whisper_version_disabled model=vaibhavs10/incredibly-fast-whisper version=c6433aab18b7']


def test_the_error_line_is_once_per_process(processor, calls, caplog):
    calls.script.update({'vaibhavs10/incredibly-fast-whisper': [DISABLED, DISABLED], 'openai/whisper': [SRT, SRT]})
    with caplog.at_level(logging.ERROR):
        processor.transcribe_chunk_replicate(CHUNK, model_type='fast')
        second = processor.transcribe_chunk_replicate(dict(CHUNK, id=1), model_type='fast')
    assert second['segments'] and len(calls) == 4
    assert caplog.text.count('whisper_version_disabled') == 1


def test_disabled_openai_pin_goes_once_to_fast_with_its_inputs_and_parser(processor, calls):
    calls.script.update({'openai/whisper': [FakeReplicateError('Version does not exist', 422)],
                         'vaibhavs10/incredibly-fast-whisper': [FAST_OUT]})
    result = processor.transcribe_chunk_replicate(CHUNK, model_type='openai')
    assert models(calls) == ['openai/whisper', 'vaibhavs10/incredibly-fast-whisper']
    assert calls[1][1] == {'audio': 'gs-url', 'language': 'english', 'task': 'transcribe', 'timestamp': 'chunk'}
    assert result['segments'] == [{'start': 10.0, 'end': 12.0, 'text': 'from fast'}]    # the direct-format branch


def test_a_transient_error_keeps_three_attempts_and_never_switches(processor, calls):
    boom = FakeReplicateError('Internal Server Error', 500)
    calls.script.update({'vaibhavs10/incredibly-fast-whisper': [boom, boom, boom]})
    result = processor.transcribe_chunk_replicate(CHUNK, model_type='fast')
    assert models(calls) == ['vaibhavs10/incredibly-fast-whisper'] * 3
    assert result['failed'] is True


def test_a_422_that_is_not_about_the_version_is_retried_as_before(processor, calls):
    invalid = FakeReplicateError('Input validation failed', 422, detail='temperature: Additional property is not allowed')
    calls.script.update({'vaibhavs10/incredibly-fast-whisper': [invalid, invalid, FAST_OUT]})
    result = processor.transcribe_chunk_replicate(CHUNK, model_type='fast')
    assert models(calls) == ['vaibhavs10/incredibly-fast-whisper'] * 3
    assert result['segments']


def test_both_pins_dead_fails_after_one_call_each_and_names_both(processor, calls, caplog):
    calls.script.update({'vaibhavs10/incredibly-fast-whisper': [DISABLED, DISABLED], 'openai/whisper': [DISABLED, DISABLED]})
    with caplog.at_level(logging.ERROR):
        result = processor.transcribe_chunk_replicate(CHUNK, model_type='fast')
        again = processor.transcribe_chunk_replicate(dict(CHUNK, id=1), model_type='fast')
    assert models(calls) == ['vaibhavs10/incredibly-fast-whisper', 'openai/whisper'] * 2   # still one switch per chunk
    assert result['failed'] is True and 'Version disabled' in result['error'] and again['failed'] is True
    named = [r.getMessage() for r in caplog.records if r.getMessage().startswith('whisper_version_disabled')]
    assert named == ['whisper_version_disabled model=vaibhavs10/incredibly-fast-whisper version=c6433aab18b7',
                     'whisper_version_disabled model=openai/whisper version=8099696689d2']   # each pin once per process


def test_no_other_model_configured_fails_without_retrying_the_dead_pin(processor, calls, monkeypatch):
    monkeypatch.setattr(processor, 'OPENAI_WHISPER', '')
    calls.script.update({'vaibhavs10/incredibly-fast-whisper': [DISABLED]})
    result = processor.transcribe_chunk_replicate(CHUNK, model_type='fast')
    assert len(calls) == 1 and result['failed'] is True


def test_throttling_after_the_switch_still_waits_on_the_throttle_budget(processor, calls):
    throttled = FakeReplicateError('Request was throttled. Your rate limit resets in ~1s', 429)
    calls.script.update({'vaibhavs10/incredibly-fast-whisper': [DISABLED], 'openai/whisper': [throttled, SRT]})
    result = processor.transcribe_chunk_replicate(CHUNK, model_type='fast')
    assert models(calls) == ['vaibhavs10/incredibly-fast-whisper', 'openai/whisper', 'openai/whisper']
    assert result['segments']


@pytest.mark.parametrize('error', [DISABLED, FakeReplicateError('Version does not exist', 422),
                                   FakeReplicateError('Not Found', 422), Exception('status 422: Version disabled')])
def test_version_unavailable_is_recognised(processor, error):
    assert processor.is_version_unavailable(error)


@pytest.mark.parametrize('error', [FakeReplicateError('Version disabled', 500), FakeReplicateError('Not Found', 404),
                                   FakeReplicateError('Input validation failed', 422), Exception('timed out')])
def test_other_errors_are_not_version_unavailable(processor, error):
    assert not processor.is_version_unavailable(error)


# Startup self-check
class FakeModels:
    def __init__(self, behaviour):
        self.behaviour = behaviour

    def get(self, model_id):
        outcome = self.behaviour[model_id]
        versions = type('Versions', (), {})()

        def get_version(version_id):
            if isinstance(outcome, Exception):
                raise outcome
            return object()

        versions.get = get_version
        return type('Model', (), {'versions': versions})()


def pin_check(processor, monkeypatch, caplog, behaviour):
    monkeypatch.setattr(processor, 'FAST_WHISPER', FAST)
    monkeypatch.setattr(processor, 'OPENAI_WHISPER', OPENAI)
    monkeypatch.setattr(processor, '_version_unavailable_logged', set())
    monkeypatch.setattr(processor.replicate, 'models', FakeModels(behaviour), raising=False)
    with caplog.at_level(logging.INFO):
        processor.check_whisper_pins()
    return {lvl: [r.getMessage() for r in caplog.records if r.levelno == lvl] for lvl in (logging.INFO, logging.WARNING, logging.ERROR)}


def test_startup_check_names_a_missing_version(processor, monkeypatch, caplog):
    logs = pin_check(processor, monkeypatch, caplog, {
        'vaibhavs10/incredibly-fast-whisper': FakeReplicateError('Not found', 404),
        'openai/whisper': None})
    assert logs[logging.ERROR] == ['whisper_version_disabled model=vaibhavs10/incredibly-fast-whisper version=c6433aab18b7']
    assert logs[logging.INFO] == ['whisper pin check: OPENAI_WHISPER openai/whisper:8099696689d2 is available']


def test_startup_check_warns_and_continues_when_it_cannot_check(processor, monkeypatch, caplog):
    logs = pin_check(processor, monkeypatch, caplog, {
        'vaibhavs10/incredibly-fast-whisper': ConnectionError('Name or service not known'),
        'openai/whisper': FakeReplicateError('Unauthenticated', 401)})
    assert logs[logging.ERROR] == []
    assert len([m for m in logs[logging.WARNING] if m.startswith('whisper pin check: could not check')]) == 2


def test_startup_check_passes_quietly_on_live_pins(processor, monkeypatch, caplog):
    logs = pin_check(processor, monkeypatch, caplog, {'vaibhavs10/incredibly-fast-whisper': None, 'openai/whisper': None})
    assert logs[logging.ERROR] == [] and logs[logging.WARNING] == []
    assert len([m for m in logs[logging.INFO] if m.endswith('is available')]) == 2


def test_main_starts_the_pin_check_in_a_thread(processor):
    import inspect
    source = inspect.getsource(processor.main)
    assert 'target=check_whisper_pins' in source and 'daemon=True' in source
