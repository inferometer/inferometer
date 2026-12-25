#!/usr/bin/env python3
"""Builds data/prose.txt.gz and ../passages/passages.txt from the source texts named in SOURCES.md.

    python3 mix.py <folder with books/<id>.txt and crs/<number>.txt> [--candidates out.json]

The result depends only on the source files. Changing it changes every prompt and needs a suite MAJOR bump (BENCHMARK_SPEC §12).
"""
import gzip, hashlib, json, os, re, sys, unicodedata

NOVELS = ['42812', '38075', '34777', '35608']
REPORTS = ['R43327', 'R44028', 'R44080', 'R44544', 'R44808', 'R45039', 'R45810', 'R46108', 'R46312', 'R47121', 'R48089', 'R48538', 'R48565', 'R48759']
# (source, paragraph the passage starts with)
CHOSEN = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'passages.json'))) if '--candidates' not in sys.argv else []
PASSAGE = 2150          # bytes
SKIP = re.compile(r'nigg|negro|savage|heathen|\bjew|\bgyps|\bcoolie|half-breed|darkey|chinam|kaffir|\bcoon|\bsquaw|\bdago|pickaninn', re.I)
ASCII = str.maketrans({'“': '"', '”': '"', '‘': "'", '’': "'", '—': ' - ', '–': '-', '…': '...', '\u00a0': ' ', '£': 'GBP ', '½': '1/2', '¼': '1/4', '¾': '3/4', '×': 'x', '•': '-'})


def plain(s):
    """One line of plain ASCII, so that the text can be cut at any byte."""
    s = unicodedata.normalize('NFKD', s.translate(ASCII)).encode('ascii', 'ignore').decode()
    return re.sub(r'\s+', ' ', s).strip()


def novel(path):
    s = open(path, encoding='utf-8-sig').read().replace('\r', '')
    s = s[re.search(r'\*\*\* ?START OF.*?\*\*\*', s).end():re.search(r'\*\*\* ?END OF', s).start()]
    ps = [plain(p.replace('_', '')) for p in re.split(r'\n\s*\n', s)]
    bad = r'transcriber|gutenberg|illustration|copyright|^chapter|contents'
    return [p for p in ps if len(p) > 60 and not re.search(bad, p, re.I)][15:-5]


def report(path):
    ps = [plain(p) for p in open(path).read().split('\n\n')]
    return [p for p in ps[8:] if len(p) > 200 and not re.search(r'congress(ional)? research|this report', p, re.I)]


def passage(ps, i):
    """The passage that starts with paragraph i, and the number of paragraphs it touches. It ends inside a sentence."""
    t, n = ps[i], 1
    while len(t) < PASSAGE + 50:
        t += '\n\n' + ps[i + n]
        n += 1
    e = t.rfind(' ', 0, PASSAGE)
    while not re.match(r'[a-z,]{2,}$', t[t.rfind(' ', 0, e) + 1:e]) or t[e - 1] == ',':
        e = t.rfind(' ', 0, e)
    return t[:e], n


def main():
    root = sys.argv[1]
    src = {b: novel(f'{root}/books/{b}.txt') for b in NOVELS} | {r: report(f'{root}/crs/{r}.txt') for r in REPORTS}
    if '--candidates' in sys.argv:
        out = []
        for name, ps in src.items():
            k = 5 if name in NOVELS else 1
            for j in range(k):
                i = (j + 1) * len(ps) // (k + 1)
                while SKIP.search(passage(ps, i)[0]) or len(ps[i]) < 150:
                    i += 1
                out.append({'src': name, 'par': i, 'text': passage(ps, i)[0]})
        json.dump(out, open(sys.argv[sys.argv.index('--candidates') + 1], 'w'))
        print(len(out), 'candidates')
        return

    texts, cut = [], {name: set() for name in src}
    for name, i in CHOSEN:
        t, n = passage(src[name], i)
        texts.append(t)
        # The text around a passage must not be in the corpus: with its continuation in the context, a model would copy it.
        a, b, k = i, i + n, 0
        while k < 6000 and b < len(src[name]):
            k += len(src[name][b])
            b += 1
        cut[name] |= set(range(max(0, a - 3), b))
    left = {name: [p for i, p in enumerate(ps) if i not in cut[name] and not SKIP.search(p)] for name, ps in src.items()}
    seen, out = set(), []

    def take(name, size):
        got = 0
        while left[name] and got < size:
            p = left[name].pop(0)
            if p[:80] in seen:
                continue
            seen.add(p[:80])
            out.append(p)
            got += len(p) + 2

    turn = 0
    while any(left[r] for r in REPORTS):  # about 6,000 bytes of a novel, then 4,000 of a report
        take(NOVELS[turn % len(NOVELS)], 6000)
        with_text = [r for r in REPORTS if left[r]]
        take(with_text[turn % len(with_text)], 4000)
        turn += 1
    text = '\n\n'.join(out) + '\n\n'
    assert text.isascii()
    for t in texts:
        assert not any(t[k:k + 60] in text for k in range(0, len(t) - 60, 30)), 'a passage is in the corpus'
    here = os.path.dirname(os.path.abspath(__file__))
    with open(f'{here}/../data/prose.txt.gz', 'wb') as f:
        f.write(gzip.compress(text.encode(), 9, mtime=0))
    with open(f'{here}/../../passages/passages.txt', 'w') as f:
        f.write('\n=====\n'.join(texts) + '\n')
    words = re.findall(r"[a-z']+", text.lower())
    print(f'{len(text)} bytes, {len(set(words))} different words, sha256 {hashlib.sha256(text.encode()).hexdigest()}')


if __name__ == "__main__":
    main()
