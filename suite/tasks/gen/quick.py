#!/usr/bin/env python3
"""Writes ../quick.tsv: the 300 quick questions of suite 2 with their answers (BENCHMARK_SPEC §8.1).

    python3 quick.py > ../quick.tsv

600 questions are generated: 12 kinds x 5 levels x 10. The first 5 of each kind and level are used. The file is part of the
suite: changing it needs a suite MAJOR bump, and quick_test.go pins its prompts. Standard library only."""
import random, re

NAMES = 'Ada Ben Cleo Dan Eva Finn Gita Hugo Iris Jon'.split()
THINGS = 'lamp rope coin drum fork kite nail sock'.split()
DAYS = 'Monday Tuesday Wednesday Thursday Friday Saturday Sunday'.split()


def join(xs):
    return ', '.join(map(str, xs))


# One function per kind: r is the random generator, d the level from 0 to 4. The order of the calls to r is part of the result.

def pick(r, d):
    xs = r.sample(range(10, 99), 4 + d)
    k = r.randint(2, 3 + d // 2)
    return f'Numbers: {join(xs)}. Which one is number {k} when they are sorted from small to large?', sorted(xs)[k - 1]


def arith(r, d):
    # Every level draws its numbers, also the ones that are not used.
    a, b, c = [(r.randint(3, 9), r.randint(11, 29), r.randint(2, 30)),
               (r.randint(6, 9), r.randint(23, 79), r.randint(11, 60)),
               (r.randint(12, 19), r.randint(12, 39), r.randint(11, 90)),
               (r.randint(13, 29), r.randint(23, 69), r.randint(101, 400)),
               (r.randint(31, 79), r.randint(31, 89), r.randint(101, 900))][d]
    return f'What is {a} x {b} + {c}?', a * b + c


def mod(r, d):
    a = r.randint(*[(20, 60), (60, 200), (200, 900), (1000, 5000), (5000, 30000)][d])
    b = r.randint(*[(3, 7), (6, 9), (7, 12), (11, 17), (13, 29)][d])
    return f'What is the remainder of {a} divided by {b}?', a % b


def order(r, d):
    n = 3 + d
    people = r.sample(NAMES, n)
    clues = [f'{a} is older than {b}.' for a, b in zip(people, people[1:])]
    r.shuffle(clues)
    k = r.randrange(n)
    return ' '.join(clues) + f' Who is number {k + 1}, counted from the oldest?', people[k]


def moves(r, d):
    row = r.sample(THINGS, 4 + d // 2)
    s = 'A row holds, from left to right: ' + ', '.join(row) + '. '
    for _ in range(1 + d):
        a, b = r.sample(row, 2)
        if r.random() < .6:
            i, j = row.index(a), row.index(b)
            row[i], row[j] = b, a
            s += f'Swap the {a} and the {b}. '
        else:
            row.remove(a)
            row.append(a)
            s += f'Move the {a} to the right end. '
    i = r.randrange(len(row))
    return s + f'What is in place {i + 1} from the left now?', row[i]


def weekday(r, d):
    w = r.randrange(7)
    n = r.randint(*[(2, 6), (8, 20), (15, 45), (46, 120), (121, 400)][d])
    ahead = r.random() < .5
    return (f'Today is {DAYS[w]}. Which day of the week {"will it be in" if ahead else "was it"} {n} days{"" if ahead else " ago"}?',
            DAYS[(w + (n if ahead else -n)) % 7])


def boolean(r, d):
    v = {x: r.random() < .5 for x in 'ABCDE'}

    def expr(k):
        if k == 0:
            x = r.choice('ABCDE')
            return x, v[x]
        t = r.random()
        a, x = expr(k - 1)
        if t < .25:
            return f'not ({a})', not x
        b, y = expr(r.randint(0, k - 1))
        return (f'({a}) and ({b})', x and y) if t < .6 else (f'({a}) or ({b})', x or y)

    s, x = expr(2 + d // 2 + d % 2)
    s = re.sub(r'\(([A-E])\)', r'\1', s)
    true, false = [k for k in v if v[k]], [k for k in v if not v[k]]
    return f'True: {join(true) or "none"}. False: {join(false) or "none"}. Is this true or false: {s}?', str(x).lower()


def seq(r, d):
    a, k, m, c = r.randint(1, 20), r.randint(2, 9), r.randint(2, 3), r.randint(1, 9)
    xs = [a]
    for i in range(6):
        last = xs[-1]
        xs.append([last + k,
                   last + k + i * c,
                   last * m + (-c if m == 3 else c),
                   last + (k if i % 2 else -c) + i,
                   last + xs[-2] + c if i else a + k][d])
    return f'Which number comes next: {join(xs[:-1])}?', xs[-1]


def clock(r, d):
    h, m = r.randint(0, 23), r.randint(0, 59)
    x = r.randint(*[(10, 59), (61, 180), (181, 700), (701, 1500), (1501, 4000)][d])
    t = (h * 60 + m + x) % 1440
    return f'It is {h:02}:{m:02}. What time is it {x} minutes later? Answer as HH:MM.', f'{t // 60:02}:{t % 60:02}'


def code(r, d):
    l = [r.randint(1, 9) for _ in range(5 + d)]
    a, b = r.randint(0, 2), r.randint(1, 3)
    text, value = [(f'l[{a}]+l[-{b}]', l[a] + l[-b]),
                   (f'sum(l[{a}:{a + 3}])', sum(l[a:a + 3])),
                   (f'sum(x for x in l if x%{b + 1}==0)', sum(x for x in l if x % (b + 1) == 0)),
                   ('sum(l[::2])-sum(l[1::2])', sum(l[::2]) - sum(l[1::2])),
                   ('sum(i*x for i, x in enumerate(l))', sum(i * x for i, x in enumerate(l)))][d]
    return f'Python: l = {l}. What is {text}?', value


def sets(r, d):
    pool = r.sample(range(1, 60), 30)
    a = sorted(pool[:5 + 2 * d])
    b = sorted(r.sample(a, r.randint(1, 4 + d)) + pool[-(3 + d):])
    return f'List A: {join(a)}. List B: {join(b)}. How many numbers are in both lists?', len(set(a) & set(b))


def money(r, d):
    price = r.randint(*[(2, 9), (11, 29), (12, 48), (21, 79), (31, 99)][d])
    n = r.randint(2, 4 + d)
    off = r.choice([10, 20, 25, 50]) if d > 1 else 0
    fee = r.randint(1, 9)
    t = price * n * 100
    t = t - t * off // 100 + fee * 100
    return (f'One ticket costs {price} euros. {n} tickets are bought' + (f' with {off} percent off' if off else '') +
            f', plus {fee} euros for delivery. How many euros is that in total?', f'{t // 100}' if t % 100 == 0 else f'{t / 100:g}')


KINDS = [pick, arith, mod, order, moves, weekday, boolean, seq, clock, code, sets, money]


def main():
    r = random.Random(20270101)
    seen = set()
    groups = {}
    for i in range(50):
        for kind in KINDS:
            while True:
                question, answer = kind(r, i // 10)
                if question not in seen:
                    break
            seen.add(question)
            groups.setdefault((i // 10, kind.__name__), []).append((question, answer))
    for (level, kind), questions in groups.items():
        for question, answer in questions[:5]:
            print(kind, level + 1, answer, question, sep='\t')


main()
