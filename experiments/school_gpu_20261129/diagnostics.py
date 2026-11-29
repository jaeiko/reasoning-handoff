"""Record observable failure modes without changing the model inputs or grading decisions."""
import ast
import csv
import json
import operator
import re
from collections import Counter
from pathlib import Path

from handoff.core import atomic_json, digest, read_json, score

FOCUS = 'supergpqa/train/a77dfae501b3430399b2ac6fc26e7885'
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
             ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}
LITERAL = re.compile(r'(?<![\w.])\d+(?:,\d{3})*(?!\w|\.\d|,\d)')


def arithmetic(node):
    if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) < 10**18:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = arithmetic(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        value = OPERATORS[type(node.op)](arithmetic(node.left), arithmetic(node.right))
        if abs(value) < 10**24:
            return value
    raise ValueError('unsupported expression')


def remainder_evidence(expression, work):
    if not expression or not work or len(expression) > 240:
        return None
    try:
        root = ast.parse(expression.strip(), mode='eval').body
        if not isinstance(root, ast.BinOp) or not isinstance(root.op, ast.Mod):
            return None
        subtotal, modulus, result = arithmetic(root.left), arithmetic(root.right), arithmetic(root)
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError):
        return None
    if not (modulus > 0 and subtotal > modulus and result != subtotal):
        return None
    numbers = {int(x.group().replace(',', '')) for x in LITERAL.finditer(work)}
    if subtotal in numbers and result not in numbers and not re.search(r'\b(?:mod(?:ulo)?|remainder)\b|%', work, re.I):
        return dict(subtotal_written=subtotal, divisor=modulus, remainder_absent_from_visible_work=result)
    return None


def csv_write(path, rows):
    if not rows:
        return
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def diagnose_live(main, output):
    """Only read immutable cross records. Keep the current judge process untouched."""
    target = output / 'judge-observations'
    target.mkdir(parents=True, exist_ok=True)
    seen_file = target / 'index.json'
    seen = read_json(seen_file) if seen_file.exists() else {}
    items = {i['id']: i for f in (main / 'inputs').glob('*.jsonl')
             for i in map(json.loads, filter(str.strip, f.read_text().splitlines()))}
    findings = []
    for f in sorted((main / 'records').glob('*.json')):
        if f.stem in seen:
            continue
        r = read_json(f)
        c = r['condition']
        if c['kind'] != 'cross':
            seen[f.stem] = None
            continue
        s = r.get('source_reference')
        if not s:
            continue
        source_file = main / 'records' / (digest(s['condition']) + '.json')
        source = read_json(source_file)
        if source['record_digest'] != s['record_digest']:
            raise ValueError('cross raw source reference changed')
        item = items[c['item_id']]
        cert = source.get('certificate') or {}
        sent = bool(r.get('transferred_text'))
        ev = r.get('evaluation') or {}
        stage = next((x for x in r['stages'] if x.get('name') == 'receiver_visible'), {})
        g = stage.get('generation', {})
        work = g.get('visible_work', '')
        if sent and not stage:
            if r['status']=='completed':
                raise ValueError('completed cross missing receiver stage')
        surface = remainder_evidence(cert.get('expression'), work) if sent else None
        if not sent:
            label = 'no_handoff_' + str(source.get('stage_disposition') or r.get('stage_disposition'))
        elif not ev.get('output_contract_valid'):
            label = 'invalid_or_unfinished_receiver_output'
        elif ev.get('correct'):
            label = 'receiver_correct'
        elif cert.get('derived') is not None and not score(str(cert['derived']), item['answer'], item['kind']):
            label = 'donor_candidate_does_not_match_key'
        elif surface:
            label = 'subtotal_written_remainder_not_written'
        else:
            label = 'receiver_wrong_given_candidate_matching_key' if cert.get('derived') is not None else 'undetermined'
        evidence = dict(case=c, raw_cross=f.name, raw_source=source_file.name, sent=sent, disposition=source.get('stage_disposition'),
                        expression=cert.get('expression'), candidate=cert.get('derived'), question=item['question'], key=item['answer'],
                        transferred_text=r.get('transferred_text',''), receiver_work=work, raw_answer=g.get('answer_raw_text'),
                        receiver_answer=ev.get('answer'), correct=ev.get('correct'), output_valid=ev.get('output_contract_valid'),
                        work_limit_forced=g.get('forced_work_end'), observed=label, arithmetic_evidence=surface,
                        written_equality_disagreements=arithmetic_disagreements(work), internal_cause=None, internal_cause_status='not_identifiable_from_output',
                        raw_cross_digest=r['record_digest'], raw_source_digest=source['record_digest'])
        atomic_json(target / (f.stem + '.json'), evidence)
        seen[f.stem]=label
        findings.append(f.stem)
    if findings or not seen_file.exists() or len(seen)!=len(read_json(seen_file)):
        atomic_json(seen_file, seen)
        summary=Counter(v for v in seen.values() if v is not None)
        atomic_json(target/'summary.json', dict(checked_cross=sum(summary.values()), observations=dict(summary)))
    return sum(v is not None for v in seen.values())

# Restricted to complete, standalone integer equalities to avoid claiming errors for subexpressions.
EQUALITY = re.compile(r'^\s*[\x24]?\s*([0-9+*/%(), \t−–×÷-]{1,150})\s*=\s*(−?-?\d[\d,]*)\s*[\x24.]?\s*$')
def arithmetic_disagreements(text):
    errors=[]
    for line in (text or '').splitlines():
        match=EQUALITY.fullmatch(line)
        if not match:continue
        expr=match[1].strip().replace('−','-').replace('–','-').replace('×','*').replace(',','')
        # Plain / and division requiring rounding are intentionally outside this exact integer check.
        if not re.search(r'[+*%/-]',expr):continue
        try:
            node=ast.parse(expr,mode='eval').body
            if not isinstance(node,ast.BinOp):continue
            value=arithmetic(node)
            written=int(match[2].replace('−','-').replace(',',''))
        except (SyntaxError,ValueError,ZeroDivisionError,RecursionError):
            continue
        if written!=value:
            errors.append(dict(printed=line.strip(),calculated=value,written=written))
    return errors

