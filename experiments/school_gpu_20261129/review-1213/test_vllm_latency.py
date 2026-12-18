import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vllm_latency as vl


def flat(prefill, per_token):
    """A curve with constant prefill and decode time, so every price is a closed form."""
    return [{'context': c, 'prefill_seconds': prefill, 'decode_context': c + 0.5,
             'decode_seconds_per_token': per_token} for c in (16, 1024, 40000)]


CURVES = {'qwen3_4b': flat(0.1, 0.01), 'qwen3_8b': flat(0.2, 0.02)}


def row(direction, prefix=100, received=50, alone=300, provider_alone=400):
    return {'dataset': 'aime2025', 'direction': direction, 'prefix_tokens': prefix, 'donor_seconds': 4.0,
            'receiver': {'tokens': received, 'seconds': 2.0},
            'alone': {'tokens': alone, 'seconds': 12.0}, 'provider_alone': {'tokens': provider_alone, 'seconds': 16.0}}


def test_priced_8b_to_4b():
    p = vl.priced(row('qwen3_8b->qwen3_4b'), CURVES, {'aime2025': 150})
    assert abs(p['provider'] - (0.2 + 99 * 0.02)) < 1e-9
    assert abs(p['receiver'] - (0.1 + 49 * 0.01)) < 1e-9
    assert abs(p['receiver_alone'] - (0.1 + 299 * 0.01)) < 1e-9
    assert abs(p['provider_alone'] - (0.2 + 399 * 0.02)) < 1e-9
    assert p['hf_handoff'] == 6.0


def test_missing_count_is_skipped():
    r = row('qwen3_4b->qwen3_8b')
    r['alone'] = None
    assert vl.priced(r, CURVES, {'aime2025': 150}) is None
    out = vl.summarize([r, row('qwen3_4b->qwen3_8b'), {'left_out': {}}], CURVES, {'aime2025': 150})
    assert out[0]['runs'] == 1 and out[0]['skipped'] == 1


def test_ratio_uses_the_8b_alone_of_each_direction():
    out = vl.summarize([row('qwen3_8b->qwen3_4b'), row('qwen3_4b->qwen3_8b')], CURVES, {'aime2025': 150})
    by = {g['direction']: g for g in out}
    down, up = by['qwen3_8b->qwen3_4b'], by['qwen3_4b->qwen3_8b']
    assert abs(down['vllm_handoff_over_8b_alone'] - down['mean_seconds']['handoff'] / (0.2 + 399 * 0.02)) < 1e-9
    assert abs(up['vllm_handoff_over_8b_alone'] - up['mean_seconds']['handoff'] / (0.2 + 299 * 0.02)) < 1e-9
    assert down['hf_handoff_over_8b_alone'] == 6.0 / 16.0 and up['hf_handoff_over_8b_alone'] == 6.0 / 12.0


def test_main_writes_groups(tmp_path, monkeypatch):
    for k, c in CURVES.items():
        meta = {'vllm': 'x', 'torch': 'y', 'gpu': 'g', 'load_seconds': 1.0, 'max_model_len': 40960,
                'gpu_memory_utilization': 0.9, 'validation': None, 'curve': c}
        (tmp_path / (k + '.json')).write_text(json.dumps(meta))
    (tmp_path / 'audit.json').write_text(json.dumps(row('qwen3_8b->qwen3_4b')) + '\n')
    out = tmp_path / 'out.json'
    monkeypatch.setattr(sys, 'argv', ['x', '--speed', f'qwen3_4b={tmp_path}/qwen3_4b.json',
                                      f'qwen3_8b={tmp_path}/qwen3_8b.json', '--audit', str(tmp_path / 'audit.json'),
                                      '--question', 'aime2025=150', '--out', str(out)])
    vl.main()
    result = json.loads(out.read_text())
    assert result['groups'][0]['runs'] == 1
    assert result['speeds']['qwen3_4b'][0]['decode_tokens_per_second'] == 100.0
