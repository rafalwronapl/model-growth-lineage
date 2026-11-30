"""LINEAGE v5 E3 (PREREG_E3_Yi.md §3): lista kandydatów = dwuklasowe zadania baterii v3 + warianty utrudnione, bez przykładów w
prompcie. Blok (trwały identyfikator grupy leksykalnej) jest wspólny dla klas, szablonów i modeli; zbiór = LC.block_set(blok).
Warianty utrudnione (nowe, 22.11; typ = kategoria zadania bazowego):
  sva_long         (syntax)  długi atraktor: dwa wtrącenia z rzeczownikami o liczbie przeciwnej; blok = rzeczownik podmiotu
  pronoun_distract (gender)  rozpraszające imię przeciwnej płci między podmiotem a zaimkiem; blok = imię podmiotu
  truefalse_neg    (logic)   negacja w stwierdzeniu; blok = przedmiot
  num_close        (sequence) porównanie liczb sąsiednich (różnica 1-2); blok = dziesiątka mniejszej liczby
  (fakty rzadsze: brak zinwentaryzowanej listy rzadkich faktów w labie — wariant pominięty, adnotacja w PREREG §3)
Kolejność listy (§3, rozstrzyga remisy i „po jednym na typ”): warianty utrudnione, potem zadania v3 alfabetycznie.
build_rows = LC.build_rows z generatorem jako parametrem (LC jest zamrożony w E0 — tu kopia logiki z tymi samymi funkcjami
block_set/_order/check_disjoint) + wymóg >= 18 grup na klasę."""
import itertools
from atlas import lineage_v5_common as LC

HARD = ['sva_long', 'pronoun_distract', 'truefalse_neg', 'num_close']


def generate_hard():
    from atlas import tasks as T
    o = []; E = lambda *a: dict(T._ex(*a), battery='e3hard')
    N3 = T.NOUNS + T.NOUNS_V3; P3 = T.PLACES + T.PLACES_V3; M3 = T.MALE + T.MALE_V3; F3 = T.FEMALE + T.FEMALE_V3; O3 = T.OBJ + T.OBJ_V3
    for (s, p), (a, ap), (b, bp) in itertools.product(N3, P3[:8], P3[8:16]):
        o += [E('sva_long', 'syntax', s, f'The {s} beside the {ap} and behind the old {bp} near the river probably', ' is', ' are', 'sg'),
              E('sva_long', 'syntax', s, f'The {p} beside the {a} and behind the old {b} near the river probably', ' are', ' is', 'pl')]
    for i, n in enumerate(M3):
        for d in F3[i % 7::7][:4]:
            o.append(E('pronoun_distract', 'gender', n, f'{n} waited for {d} at the station for an hour, and then {n} said that', ' he', ' she', 'male'))
    for i, n in enumerate(F3):
        for d in M3[i % 7::7][:4]:
            o.append(E('pronoun_distract', 'gender', n, f'{n} waited for {d} at the station for an hour, and then {n} said that', ' she', ' he', 'female'))
    for o_, (x, y) in itertools.product(O3, T.PAIRS):
        o += [E('truefalse_neg', 'logic', o_, f'The {o_} is not {x}. True or false: the {o_} is {x}. Answer:', ' False', ' True', 'false'),
              E('truefalse_neg', 'logic', o_, f'The {o_} is not {x}. True or false: the {o_} is not {x}. Answer:', ' True', ' False', 'true')]
    for a in range(11, 98):
        for k in (1, 2):
            b = a + k
            if b > 99: continue
            blk = f'n{a}'
            o += [E('num_close', 'sequence', blk, f'Question: Is {b} larger than {a}?\nAnswer:', ' Yes', ' No', 'yes'),
                  E('num_close', 'sequence', blk, f'Question: Is {a} larger than {b}?\nAnswer:', ' No', ' Yes', 'no')]
    return o


def generate_all():
    from atlas.tasks import generate_v3
    return generate_hard() + list(generate_v3())


def task_order(info):
    """Kolejność listy: HARD (w tej kolejności), potem pozostałe alfabetycznie."""
    return [t for t in HARD if t in info] + sorted(t for t in info if t not in HARD)


def build_rows(sh, cap=48, min_class=72, min_set=24, min_groups=6, min_groups_class=18, gen=None):
    gen = generate_all() if gen is None else gen; by = {}
    for e in gen:
        p = sh.token_id(e['pos']); n = sh.token_id(e['neg'])
        if p is None or n is None or p == n: continue
        by.setdefault(e['task'], []).append(dict(e, pos_id=p, neg_id=n, set=LC.block_set(e['block'])))
    rows = []; info = {}
    for t in sorted(by):
        v = by[t]; cls = sorted({r['cls'] for r in v})
        cnt = {c: dict(all=sum(r['cls'] == c for r in v), groups=len({r['block'] for r in v if r['cls'] == c}),
                       **{s: sum(r['cls'] == c and r['set'] == s for r in v) for s in LC.SETS},
                       **{'groups_' + s: len({r['block'] for r in v if r['cls'] == c and r['set'] == s}) for s in LC.SETS}) for c in cls}
        keep = [c for c in cls if cnt[c]['all'] >= min_class and cnt[c]['groups'] >= min_groups_class
                and all(cnt[c][s] >= min_set and cnt[c]['groups_' + s] >= min_groups for s in LC.SETS)]
        ok = len(cls) == 2 and len(keep) == 2
        info[t] = dict(classes=cls, counts=cnt, candidate=ok, cat=v[0]['cat'], hard=t in HARD,
                       reason=None if ok else ('nie dwuklasowe' if len(cls) != 2 else 'za mało wierszy/grup w klasie/zbiorze'))
        if not ok: continue
        for c, s in itertools.product(cls, LC.SETS):
            bl = {}
            for r in v:
                if r['cls'] == c and r['set'] == s: bl.setdefault(r['block'], []).append(r)
            order = sorted(bl, key=lambda b: LC._order(t, b)); pick = []
            for i in range(max(len(x) for x in bl.values())):
                pick += [bl[b][i] for b in order if i < len(bl[b])]
            rows += pick[:cap]
    for r in rows: r['ids'] = sh.ids([r['text']])[0]
    LC.check_disjoint(rows)
    return rows, info
