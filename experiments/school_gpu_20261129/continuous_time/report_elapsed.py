"""Select an observed end-to-end clock only for an identical archived online request."""
from functools import lru_cache
from math import isfinite


def same_stage(old, current):
    return all(old[k] == current[k] for k in ("model","prompt","seed","sampling","budget","thinking_budget")) and (
        old["generation"]["ids"] == current["generation"]["ids"])


def clock_for_match(archived, donor, receiver):
    old = archived["stages"]
    if len(old) != 2 or len(donor) != 1 or len(receiver) != 1:
        return None
    if not same_stage(old[0],donor[0]) or not same_stage(old[1],receiver[0]):
        return None
    elapsed = archived["observed_wall_seconds"]
    if not isfinite(elapsed) or elapsed < max(s["request_seconds"] for s in old):
        raise ValueError("invalid archived end-to-end clock")
    return elapsed


@lru_cache(maxsize=512)
def archival_elapsed(key, expected):
    import runtime_audit as a
    path = a.leaf("verified_historical_requests",key)
    if not path.exists():
        return None
    proof = a.past.raw_file(path)
    a.require(proof["key"] == list(key) and proof["result"] == expected, "wrong historical clock receipt")
    _, _, ident, seed, provider, receiver, level, arm, ref = key
    store = a.study.Files(a.N,a.base.read_json(a.N/"protocol.json")["fingerprint"])
    orig = store.read("results",key)
    source = store.read("sources",a.study.source_key("online",{"id":ident},provider,level))
    from records_report import archive_item
    item = archive_item("mmlupro",ident)
    cond = a.ctl.case(item,seed,"online",receiver,0,provider,donor_budget=level)
    cond["answer_transition"] = "stop_instruction"
    raw = a.past.raw_file(a.base.ARCHIVE/"mmlupro"/"records"/(a.digest(cond)+".json"))
    a.require(arm=="off_B" and raw["condition"] == cond and raw["record_digest"] == proof["archived"]
              and orig["record_digest"] == expected and source["record_digest"] == ref
              and proof["original_end_to_end_seconds"] == raw["observed_wall_seconds"],
              "original clock identity mismatch")
    if raw["transferred_text"] != orig["prefix_text"]:
        return None
    return clock_for_match(raw,source["stages"],orig["receiver_raw"]["stages"])


def annotate(row, key, pair):
    basis = "measured_donor_and_receiver_segments"
    row["original_model_seconds"] = row["original_seconds"]
    row["original_time_basis"] = basis
    if key[0] == "mmlupro_online_off" and key[7] == "off_B" and pair["original_delivered"]:
        elapsed = archival_elapsed(tuple(key), pair["original_record"])
        if elapsed is not None:
            row["original_seconds"] = elapsed
            basis = row["original_time_basis"] = "observed_original_end_to_end"
    if pair["action"] == "keep" and pair["corrected_delivered"]:
        row["cut_seconds"] = row["original_seconds"]
        row["cut_time_basis"] = basis


def summary_time(rows, role):
    basis = {r.get(role+"_time_basis") if role in ("original","cut") else "receiver_execution" for r in rows}
    if len(basis) != 1 or None in basis:
        return "mixed_or_missing" if rows else "no_items", None
    times = [r[role+"_seconds"] for r in rows]
    if any(t is None for t in times):
        return "missing_time", None
    return basis.pop(), sum(times)/len(times)
