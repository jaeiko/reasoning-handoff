"""Carry the 14 review_v3 canary rows over to the fixed code without rerunning them.

The canary ran with plan() returning tuples, so the saved protocol.json (lists) never compared equal
and every later start stopped with 'review protocol changed'. The fix normalizes the plan through JSON;
only the code hash in plan['files'] changes. This script checks exactly that, checks each canary record
against its own digest and the old fingerprint, registers them in admitted.json (read by study.Files),
and keeps the old manifest as protocol-canary.json.
"""
import gzip
import json

import review_continue as rc
import study


def main():
    _, _, _, original = rc.base.setup()
    new, signature = rc.plan(original)
    old = study.read_json(rc.ROOT/'protocol.json')
    rc.require({k: v for k, v in old['plan'].items() if k != 'files'} ==
               {k: v for k, v in new.items() if k != 'files'}, 'canary plan differs beyond the code hash')
    rc.require(old['fingerprint'] == study.digest(old['plan']) != signature, 'unexpected canary fingerprint')
    records = {}
    for path in sorted((rc.ROOT/'results').glob('*.json.gz')):
        with gzip.open(path, 'rt', encoding='utf8') as f:
            row = json.load(f)
        sig = row.pop('record_digest')
        rc.require(row['protocol'] == old['fingerprint'] and study.digest(row) == sig
                   and row['arm'] == rc.ARM and row['item'] in rc.CANARY, 'unexpected canary record '+path.name)
        records['results/'+path.name] = dict(protocol=row['protocol'], digest=sig)
    rc.require(len(records) == len(rc.CANARY) * rc.PER_ITEM, 'canary incomplete')
    study.atomic_json(rc.ROOT/'admitted.json', dict(
        records=records, prior_protocol=old['fingerprint'], protocol=signature, at=study.now(),
        reason='plan() now normalizes tuples through JSON; receiver code and inputs unchanged'))
    (rc.ROOT/'protocol.json').rename(rc.ROOT/'protocol-canary.json')
    print(json.dumps(dict(admitted=len(records), prior=old['fingerprint'][:12], new=signature[:12])))


if __name__ == '__main__':
    main()
