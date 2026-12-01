"""Use the original token IDs at each offline ratio. All consumers read the same stored cuts."""


def install(a):
    previous_cut = a.study.cut_trace
    previous_source = a.study.Study.source

    def cut(ids, tokenizer, ratio, boundary="sentence_budget"):
        rule = "token" if boundary == "sentence_budget" else boundary
        return previous_cut(ids, tokenizer, ratio, rule)

    def source(instance, item, provider, method, level):
        row = previous_source(instance,item,provider,method,level)
        if method != "offline":
            return row
        loc = a.leaf("offline_token_ratios",row["record_digest"])
        if loc.is_file():
            saved = a.past.raw_file(loc)
            a.require(saved["source"] == row["record_digest"], "offline ratio receipt belongs to another trace")
            return row
        trace_length = row["trace_tokens"]
        tokenizer = instance.models[provider].tokenizer
        metadata = {}
        if row["cuts"]:
            ids = row["stages"][0]["generation"]["ids"][:trace_length]
            for pct in a.study.RATIOS:
                target = trace_length*pct//100
                actual = row["cuts"][str(pct)]
                try:
                    expected = previous_cut(ids,tokenizer,pct/100,"token")
                except a.study.NoUsablePrefixError as e:
                    a.require(actual.get("error") == str(e), "unexpected missing percentage cut")
                    metadata[str(pct)] = dict(target=target, delivered=None, reason=str(e))
                    continue
                n = expected["tokens"]
                a.require(n == actual["n"] and expected["text"] == actual["text"] and
                          0 < n <= target and actual["cost"]["output"] == n and
                          actual["cost"]["seconds"] == row["token_us"][n-1]/1e6,
                          "percentage or cost differs from the registered token boundary")
                metadata[str(pct)] = dict(target=target, delivered=n, actual_percent=100*n/trace_length,
                                          timestamp_us=row["token_us"][n-1], unicode_adjustment=target-n)
        receipt = dict(source=row["record_digest"], source_key=row["key"], full_trace_tokens=trace_length,
                       stop=row["stop"], rule="original_token_ids_floor", ratios=metadata)
        a.past.write(loc,dict(receipt,record_digest=a.digest(receipt)))
        return row

    a.study.cut_trace = cut
    a.study.Study.source = source
